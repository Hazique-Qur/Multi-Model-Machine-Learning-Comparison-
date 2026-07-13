import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, roc_curve, classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# Try to import XGBoost, fallback to Gradient Boosting Classifier if not available
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# Try to import SMOTE from imbalanced-learn, fallback if not available
try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

# Feature groupings
NUMERICAL_COLS = ['tenure', 'MonthlyCharges', 'TotalCharges']
DISCRETE_COLS = ['SeniorCitizen']
ORDINAL_COLS = ['Contract']
ORDINAL_CATEGORIES = [['Month-to-month', 'One year', 'Two year']]

NOMINAL_COLS = [
    'gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
    'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
    'TechSupport', 'StreamingTV', 'StreamingMovies', 'PaperlessBilling',
    'PaymentMethod'
]

def load_and_clean_data(file_path):
    """Loads and cleans the Telco Customer Churn dataset."""
    df = pd.read_csv(file_path)
    
    # Coerce TotalCharges to numeric, replace spaces with NaN
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].replace(' ', np.nan), errors='coerce')
    
    # Fill TotalCharges missing values with the median of the column
    total_charges_median = df['TotalCharges'].median()
    df['TotalCharges'] = df['TotalCharges'].fillna(total_charges_median)
    
    # Encode Target: Churn -> 1, No -> 0
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    
    return df

def get_preprocessor():
    """Returns the scikit-learn preprocessor pipeline."""
    # Preprocessor for numerical features (scaling)
    num_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])
    
    # Preprocessor for nominal features (one-hot encoding)
    nom_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore'))
    ])
    
    # Preprocessor for ordinal features (ordinal encoding)
    ord_transformer = Pipeline(steps=[
        ('ordinal', OrdinalEncoder(categories=ORDINAL_CATEGORIES))
    ])
    
    # Combined preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_transformer, NUMERICAL_COLS),
            ('nom', nom_transformer, NOMINAL_COLS),
            ('ord', ord_transformer, ORDINAL_COLS)
        ],
        remainder='passthrough' # SeniorCitizen and others will pass through unchanged
    )
    
    return preprocessor

def preprocess_and_split(df, test_size=0.2, random_state=42, use_smote=False):
    """Preprocesses features and splits into train and test sets, applying SMOTE to train set if requested."""
    X = df.drop(columns=['customerID', 'Churn'])
    y = df['Churn']
    
    # Train-test split with stratification
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Fit and transform the features
    preprocessor = get_preprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    
    # Get feature names after preprocessing
    feature_names = get_feature_names(preprocessor, X_train_raw)
    
    # Apply SMOTE only to the training set if requested and available
    if use_smote:
        if HAS_SMOTE:
            smote = SMOTE(random_state=random_state)
            X_train, y_train = smote.fit_resample(X_train, y_train)
            print("SMOTE applied to training set.")
        else:
            print("imblearn package not found. Skipping SMOTE oversampling.")
            
    return X_train, X_test, y_train, y_test, preprocessor, feature_names

def get_feature_names(column_transformer, df):
    """Extracts feature names from ColumnTransformer."""
    feature_names = []
    
    # Numerical
    feature_names.extend(NUMERICAL_COLS)
    
    # Nominal (One-Hot Encoded)
    nom_trans = column_transformer.named_transformers_['nom']
    onehot_features = nom_trans.named_steps['onehot'].get_feature_names_out(NOMINAL_COLS)
    feature_names.extend(list(onehot_features))
    
    # Ordinal
    feature_names.extend(ORDINAL_COLS)
    
    # Passthrough (SeniorCitizen)
    # The remainder columns
    passthrough_cols = [col for col in df.columns if col not in NUMERICAL_COLS + NOMINAL_COLS + ORDINAL_COLS]
    # Check if senior citizen is one of them
    feature_names.extend(passthrough_cols)
    
    return feature_names

def get_models(random_state=42):
    """Defines and returns dictionaries for the 6 classifiers."""
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=random_state),
        'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=random_state),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=8, random_state=random_state),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'SVM': SVC(probability=True, random_state=random_state)
    }
    
    if HAS_XGB:
        models['XGBoost'] = xgb.XGBClassifier(
            use_label_encoder=False, eval_metric='logloss', random_state=random_state
        )
    else:
        print("XGBoost library not found. Falling back to Scikit-Learn Gradient Boosting.")
        models['XGBoost'] = GradientBoostingClassifier(random_state=random_state)
        
    return models

def train_and_evaluate_all(X_train, X_test, y_train, y_test, models):
    """Trains all models and collects their evaluation metrics."""
    results = {}
    trained_models = {}
    
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        # Predictions
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)
        
        results[name] = {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1 Score': f1,
            'ROC-AUC': auc
        }
        
    return trained_models, pd.DataFrame(results).T

def tune_models(X_train, y_train, X_test, y_test, random_state=42):
    """Tunes Random Forest and XGBoost/Gradient Boosting models using Grid Search."""
    tuned_models = {}
    tuning_results = {}
    
    # 1. Tune Random Forest
    print("Tuning Random Forest...")
    rf_param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [6, 8, 12],
        'min_samples_split': [2, 5, 10]
    }
    rf = RandomForestClassifier(random_state=random_state)
    rf_grid = GridSearchCV(rf, rf_param_grid, cv=3, scoring='f1', n_jobs=-1)
    rf_grid.fit(X_train, y_train)
    best_rf = rf_grid.best_estimator_
    tuned_models['Random Forest (Tuned)'] = best_rf
    
    # 2. Tune XGBoost / Gradient Boosting
    print("Tuning Gradient Boosting/XGBoost...")
    if HAS_XGB:
        xgb_clf = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=random_state)
        xgb_param_grid = {
            'n_estimators': [50, 100, 150],
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 4, 6]
        }
        xgb_grid = GridSearchCV(xgb_clf, xgb_param_grid, cv=3, scoring='f1', n_jobs=-1)
        xgb_grid.fit(X_train, y_train)
        best_gb = xgb_grid.best_estimator_
    else:
        gb = GradientBoostingClassifier(random_state=random_state)
        gb_param_grid = {
            'n_estimators': [50, 100, 150],
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 4, 5]
        }
        gb_grid = GridSearchCV(gb, gb_param_grid, cv=3, scoring='f1', n_jobs=-1)
        gb_grid.fit(X_train, y_train)
        best_gb = gb_grid.best_estimator_
        
    tuned_models['XGBoost (Tuned)'] = best_gb
    
    # Evaluate tuned models
    for name, model in tuned_models.items():
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]
        
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)
        
        tuning_results[name] = {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1 Score': f1,
            'ROC-AUC': auc
        }
        
    return tuned_models, pd.DataFrame(tuning_results).T

def save_all_visuals(models_dict, X_test, y_test, df_data, visuals_dir):
    """Generates and saves all project plots to the visuals folder."""
    os.makedirs(visuals_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    
    # 1. Correlation Heatmap for Numerical Features
    plt.figure(figsize=(8, 6))
    num_df = df_data[NUMERICAL_COLS + ['Churn']]
    sns.heatmap(num_df.corr(), annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
    plt.title('Correlation Heatmap for Numerical Features', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(visuals_dir, 'correlation_heatmap.png'), dpi=150)
    plt.close()
    
    # 2. Overlapping ROC Curves
    plt.figure(figsize=(10, 8))
    for name, model in models_dict.items():
        probs = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_score = roc_auc_score(y_test, probs)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {auc_score:.3f})')
        
    plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Overlapping ROC Curves Comparison', fontsize=15)
    plt.legend(loc='lower right', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(visuals_dir, 'roc_curves_comparison.png'), dpi=150)
    plt.close()
    
    # 3. Confusion Matrix Grid (for baseline models)
    fig, axes = plt.subplots(3, 2, figsize=(12, 15))
    axes_flat = axes.flatten()
    
    # Take first 6 keys
    keys = list(models_dict.keys())[:6]
    for idx, name in enumerate(keys):
        model = models_dict[name]
        preds = model.predict(X_test)
        cm = confusion_matrix(y_test, preds)
        
        ax = axes_flat[idx]
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                    annot_kws={'size': 14})
        ax.set_title(f'Confusion Matrix: {name}', fontsize=13)
        ax.set_xlabel('Predicted Label', fontsize=11)
        ax.set_ylabel('True Label', fontsize=11)
        ax.set_xticklabels(['Retained (0)', 'Churned (1)'])
        ax.set_yticklabels(['Retained (0)', 'Churned (1)'])
        
    plt.tight_layout()
    plt.savefig(os.path.join(visuals_dir, 'confusion_matrices.png'), dpi=150)
    plt.close()

def save_model(model, filepath):
    """Saves a model object to disk."""
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)

def load_model(filepath):
    """Loads a model object from disk."""
    with open(filepath, 'rb') as f:
        return pickle.load(f)
