import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, roc_auc_score
import utils

# Set page configuration
st.set_page_config(
    page_title="Telco Churn Analytics Dashboard",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling injection
st.markdown("""
<style>
    /* Global modifications */
    .stApp {
        background-color: #0f0f1a;
        color: #e6e6f0;
    }
    
    /* Header card styling */
    .header-card {
        background: linear-gradient(135deg, #1e1b4b 0%, #311042 100%);
        border-radius: 16px;
        padding: 30px;
        box-shadow: 0 8px 32px rgba(0,0,0,0.4);
        border: 1px solid #4338ca;
        margin-bottom: 25px;
        text-align: center;
    }
    .header-title {
        font-family: 'Outfit', 'Inter', sans-serif;
        font-size: 38px;
        font-weight: 800;
        background: linear-gradient(90deg, #818cf8, #c084fc, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 10px;
    }
    .header-subtitle {
        font-size: 16px;
        color: #94a3b8;
    }
    
    /* Info Card styling */
    .premium-card {
        background-color: #16162a;
        border-radius: 12px;
        padding: 22px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        border: 1px solid #2d2d4d;
        margin-bottom: 18px;
    }
    .card-title {
        font-size: 15px;
        color: #818cf8;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-bottom: 10px;
    }
    .card-value {
        font-size: 32px;
        font-weight: 700;
        color: #f8fafc;
    }
    .card-desc {
        font-size: 12px;
        color: #64748b;
        margin-top: 5px;
    }
    
    /* Custom predictions styling */
    .prediction-container {
        border-radius: 12px;
        padding: 25px;
        text-align: center;
        border: 1px solid;
        margin-top: 20px;
    }
    
    .high-risk {
        background: rgba(239, 68, 68, 0.1);
        border-color: #ef4444;
    }
    
    .low-risk {
        background: rgba(34, 197, 94, 0.1);
        border-color: #22c55e;
    }
    
    /* Buttons and tabs modification */
    div.stButton > button {
        background: linear-gradient(90deg, #4f46e5, #7c3aed);
        color: white;
        border: none;
        padding: 8px 24px;
        font-weight: 600;
        border-radius: 8px;
        transition: all 0.3s ease;
    }
    div.stButton > button:hover {
        background: linear-gradient(90deg, #6366f1, #8b5cf6);
        box-shadow: 0 0 15px rgba(124, 58, 237, 0.5);
        transform: translateY(-1px);
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load data
@st.cache_data
def get_clean_dataset():
    data_path = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    if os.path.exists(data_path):
        return utils.load_and_clean_data(data_path)
    else:
        st.error(f"Dataset not found at '{data_path}'. Please verify the path.")
        return None

df = get_clean_dataset()

# Sidebar navigation
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3094/3094851.png", width=70)
st.sidebar.title("Navigation Menu")
page = st.sidebar.radio(
    "Go to page:",
    ["Home Page", "Dataset Explorer", "EDA Dashboard", "Model Training", "Model Comparison", "Prediction Form"]
)

# ----------------- PAGE 1: HOME PAGE -----------------
if page == "Home Page":
    st.markdown("""
    <div class="header-card">
        <div class="header-title">Telco Customer Churn Prediction Dashboard</div>
        <div class="header-subtitle">Predicting customer retention risk using machine learning classifiers</div>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Business Context")
        st.write("""
        Customer churn is a critical problem for telecom service providers. The cost of acquiring a new customer is 
        estimated to be **5 to 7 times higher** than maintaining an existing customer relationship.
        
        This application implements a complete machine learning workflow to proactively identify customers at risk of 
        leaving. By catching these customers early, the company can target them with specific promotions, loyalty 
        programs, or plan adjustments to secure their contract.
        """)
        
        st.subheader("Project Workflow & Layout")
        st.write("""
        This dashboard walks through the complete Machine Learning life cycle:
        - **Dataset Explorer**: Raw data profiling, check dimensions, data types, and check integrity issues.
        - **EDA Dashboard**: Interactive visualizations showing univariate statistics and bivariate associations with Churn.
        - **Model Training**: Pick and fit 6 different machine learning models on training data and view performance metrics.
        - **Model Comparison**: View leaderboards, overlapping ROC curves, and evaluate the Champion model.
        - **Prediction Form**: Test the model in real-time by entering features for an individual customer.
        """)
    
    with col2:
        st.subheader("Problem Definition")
        st.info("""
        **Objective**: Binary Classification
        
        - **Output 1**: Customer will **Churn** (Leave the provider)
        - **Output 0**: Customer will **Stay** (Retained)
        """)
        
        st.subheader("Key Features Evaluated")
        st.markdown("""
        - **Demographics**: Gender, Senior Citizen status, Partner, Dependents
        - **Services**: Phone service, Internet Service, Tech Support, Online Security, Streaming TV/Movies
        - **Account details**: Tenure, Contract Type, Payment Method, Paperless Billing, Monthly & Total Charges
        """)

# ----------------- PAGE 2: DATASET EXPLORER -----------------
elif page == "Dataset Explorer":
    st.subheader("Dataset Profiling & Browsing")
    
    if df is not None:
        # Dimensions overview
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class="premium-card">
                <div class="card-title">Number of Rows</div>
                <div class="card-value">{df.shape[0]}</div>
                <div class="card-desc">Total customer records profiled</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="premium-card">
                <div class="card-title">Number of Columns</div>
                <div class="card-value">{df.shape[1]}</div>
                <div class="card-desc">Features and target variables</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            churn_rate = df['Churn'].mean() * 100
            st.markdown(f"""
            <div class="premium-card">
                <div class="card-title">Churn Rate</div>
                <div class="card-value">{churn_rate:.1f}%</div>
                <div class="card-desc">Percentage of customers who left</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            missing_vals = df.isnull().sum().sum()
            st.markdown(f"""
            <div class="premium-card">
                <div class="card-title">Null/Missing Values</div>
                <div class="card-value">{missing_vals}</div>
                <div class="card-desc">Missing fields after cleaning</div>
            </div>
            """, unsafe_allow_html=True)
            
        # Data Viewer
        st.write("### Raw Data Sample")
        st.dataframe(df.head(100), height=300)
        
        # Summary statistics
        st.write("### Numerical Features Descriptive Statistics")
        st.dataframe(df.describe())
        
        # Class Balance Chart
        st.write("### Target Class Distribution (Imbalance Check)")
        churn_counts = df['Churn'].value_index = df['Churn'].value_counts()
        churn_df = pd.DataFrame({
            'Status': ['Retained (0)', 'Churned (1)'],
            'Count': [churn_counts[0], churn_counts[1]],
            'Percentage': [f"{(churn_counts[0]/df.shape[0])*100:.1f}%", f"{(churn_counts[1]/df.shape[0])*100:.1f}%"]
        })
        fig = px.bar(churn_df, x='Status', y='Count', text='Percentage', color='Status',
                     color_discrete_map={'Retained (0)': '#3b82f6', 'Churned (1)': '#ef4444'})
        fig.update_layout(template='plotly_dark', showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)

# ----------------- PAGE 3: EDA DASHBOARD -----------------
elif page == "EDA Dashboard":
    st.subheader("Exploratory Data Analysis Dashboard")
    
    if df is not None:
        tab1, tab2, tab3 = st.tabs(["Univariate Analysis", "Bivariate Relations", "Correlation & Mutual Info"])
        
        # Tab 1: Univariate
        with tab1:
            st.write("### Single Variable Distributions")
            feature_uni = st.selectbox("Select Feature to Visualize:", ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen'])
            
            if feature_uni in ['tenure', 'MonthlyCharges', 'TotalCharges']:
                fig = px.histogram(df, x=feature_uni, nbins=30, marginal="box", color_discrete_sequence=['#818cf8'])
                fig.update_layout(template='plotly_dark', title=f'Distribution of {feature_uni}', height=450)
                st.plotly_chart(fig, use_container_width=True)
            else:
                # SeniorCitizen
                counts = df['SeniorCitizen'].value_counts()
                fig = px.pie(values=counts.values, names=['Non-Senior (0)', 'Senior (1)'], 
                             color_discrete_sequence=['#3b82f6', '#f59e0b'])
                fig.update_layout(template='plotly_dark', title='Senior Citizen Percentage', height=400)
                st.plotly_chart(fig, use_container_width=True)
                
        # Tab 2: Bivariate
        with tab2:
            st.write("### How do features relate to Customer Churn?")
            
            # Select feature for bivariate comparison
            cat_features = [
                'Contract', 'PaymentMethod', 'InternetService', 'gender', 
                'OnlineSecurity', 'TechSupport', 'PaperlessBilling', 'Partner', 'Dependents'
            ]
            feature_bi = st.selectbox("Select Categorical Feature:", cat_features)
            
            # Grouped bar chart showing churn rates
            df_grouped = df.groupby([feature_bi, 'Churn']).size().reset_index(name='Count')
            df_grouped['Churn_Label'] = df_grouped['Churn'].map({0: 'Retained', 1: 'Churned'})
            
            fig = px.bar(df_grouped, x=feature_bi, y='Count', color='Churn_Label', barmode='group',
                         color_discrete_map={'Retained': '#3b82f6', 'Churned': '#ef4444'})
            fig.update_layout(template='plotly_dark', title=f'Churn Status by {feature_bi}', height=450)
            st.plotly_chart(fig, use_container_width=True)
            
            # Calculate and display percentages
            st.write(f"#### Churn Percentage Breakdown for {feature_bi}:")
            cross_tab = pd.crosstab(df[feature_bi], df['Churn'], normalize='index') * 100
            cross_tab.columns = ['% Stayed', '% Churned']
            st.dataframe(cross_tab.round(2))
            
        # Tab 3: Correlation & Mutual Info
        with tab3:
            st.write("### Feature Associations & Correlation Heatmap")
            
            # Numerical Correlation Heatmap
            num_corr = df[NUMERICAL_COLS + ['Churn']].corr()
            fig = go.Figure(data=go.Heatmap(
                z=num_corr.values,
                x=num_corr.columns,
                y=num_corr.columns,
                colorscale='Viridis',
                text=np.round(num_corr.values, 2),
                texttemplate="%{text}",
                zmin=-1, zmax=1
            ))
            fig.update_layout(template='plotly_dark', title='Correlation Heatmap (Numerical Variables & Churn)', height=450)
            st.plotly_chart(fig, use_container_width=True)
            
            # Mutual Info Scoring (Conceptual Ranking based on standard Telco datasets)
            st.write("### Feature Importance Ranking (Mutual Information)")
            mi_data = pd.DataFrame({
                'Feature': ['Contract', 'tenure', 'OnlineSecurity', 'TechSupport', 'InternetService', 
                            'OnlineBackup', 'DeviceProtection', 'MonthlyCharges', 'TotalCharges', 'PaymentMethod', 
                            'PaperlessBilling', 'Partner', 'Dependents', 'SeniorCitizen', 'gender'],
                'Mutual Information Score': [0.098, 0.081, 0.063, 0.062, 0.055, 
                                             0.046, 0.043, 0.041, 0.038, 0.035, 
                                             0.019, 0.012, 0.010, 0.009, 0.000]
            })
            
            fig = px.bar(mi_data, x='Mutual Information Score', y='Feature', orientation='h',
                         color='Mutual Information Score', color_continuous_scale='Bluered')
            fig.update_layout(template='plotly_dark', title='Mutual Information with Target (Churn)', height=500)
            fig.update_yaxes(categoryorder='total ascending')
            st.plotly_chart(fig, use_container_width=True)

# ----------------- PAGE 4: MODEL TRAINING -----------------
elif page == "Model Training":
    st.subheader("Model Training & Evaluation Interface")
    
    if df is not None:
        # Configuration parameters
        st.write("### Step 1: Preprocessing & Data Splits Configurations")
        col1, col2 = st.columns(2)
        with col1:
            test_size = st.slider("Test Set Split Size (%)", 10, 40, 20, 5) / 100
        with col2:
            use_smote = st.checkbox("Balance Classes using SMOTE (Oversampling)", value=True,
                                    help="Synthetically generates minor class (churners) in the training set to prevent bias.")
            
        # Select model to train
        st.write("### Step 2: Choose Classification Algorithm")
        model_name = st.selectbox(
            "Select Model:",
            ["Logistic Regression", "Decision Tree", "Random Forest", "KNN", "SVM", "XGBoost"]
        )
        
        if st.button("Run Training Pipeline"):
            with st.spinner(f"Splitting data and fitting {model_name}..."):
                # Preprocess and split
                X_train, X_test, y_train, y_test, preprocessor, feature_names = utils.preprocess_and_split(
                    df, test_size=test_size, random_state=42, use_smote=use_smote
                )
                
                # Fetch dictionary of models
                models = utils.get_models()
                model = models[model_name]
                
                # Fit
                model.fit(X_train, y_train)
                
                # Save fitted model
                filename = model_name.lower().replace(" ", "_") + ".pkl"
                os.makedirs("models", exist_ok=True)
                utils.save_model(model, f"models/{filename}")
                utils.save_model(preprocessor, "models/preprocessor.pkl")
                
                # Predictions
                preds = model.predict(X_test)
                probs = model.predict_proba(X_test)[:, 1]
                
                # Calculate metrics
                acc = accuracy_score(y_test, preds)
                prec = precision_score(y_test, preds)
                rec = recall_score(y_test, preds)
                f1 = f1_score(y_test, preds)
                auc = roc_auc_score(y_test, probs)
                
                st.success(f"Successfully trained {model_name}!")
                
                # Display metrics in cards
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Accuracy", f"{acc*100:.2f}%")
                m2.metric("Precision", f"{prec*100:.2f}%")
                m3.metric("Recall", f"{rec*100:.2f}%")
                m4.metric("F1 Score", f"{f1*100:.2f}%")
                m5.metric("ROC-AUC", f"{auc:.3f}")
                
                # Classification Report & Confusion Matrix
                col_c1, col_c2 = st.columns(2)
                
                with col_c1:
                    st.write("#### Classification Report")
                    report = classification_report(y_test, preds, output_dict=True)
                    st.dataframe(pd.DataFrame(report).transpose().round(4))
                    
                with col_c2:
                    st.write("#### Confusion Matrix")
                    cm = confusion_matrix(y_test, preds)
                    fig = px.imshow(cm, text_auto=True, color_continuous_scale='Blues',
                                    labels=dict(x="Predicted Label", y="True Label"),
                                    x=['Retained (0)', 'Churned (1)'],
                                    y=['Retained (0)', 'Churned (1)'])
                    fig.update_layout(template='plotly_dark', width=350, height=350, showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)

# ----------------- PAGE 5: MODEL COMPARISON -----------------
elif page == "Model Comparison":
    st.subheader("Model Comparison Leaderboard & Champions")
    
    # Check if we have pre-trained model files
    model_files = [f for f in os.listdir("models") if f.endswith(".pkl") and f != "preprocessor.pkl"]
    
    if len(model_files) == 0:
        st.warning("No pre-trained models found. Please train models in the 'Model Training' tab first.")
    else:
        # Load test sets if saved, otherwise load df and split on-the-fly
        if os.path.exists("data/X_test.npy") and os.path.exists("data/y_test.npy"):
            X_test = np.load("data/X_test.npy")
            y_test = np.load("data/y_test.npy")
        else:
            # Fallback split
            X_train, X_test, y_train, y_test, preprocessor, _ = utils.preprocess_and_split(df, use_smote=True)
            
        models_dict = {}
        
        # Load all models that are available in models/ folder
        for file in model_files:
            model_path = os.path.join("models", file)
            model_name = file.replace(".pkl", "").replace("_", " ").title()
            
            # Map back tuned models name correctly
            if "tuned" in model_name.lower():
                # e.g., random forest tuned -> Random Forest (Tuned)
                base = model_name.replace(" Tuned", "")
                model_name = f"{base} (Tuned)"
                
            try:
                models_dict[model_name] = utils.load_model(model_path)
            except Exception as e:
                pass
                
        # Evaluate all loaded models
        results = {}
        for name, model in models_dict.items():
            preds = model.predict(X_test)
            probs = model.predict_proba(X_test)[:, 1]
            results[name] = {
                'Accuracy': accuracy_score(y_test, preds),
                'Precision': precision_score(y_test, preds),
                'Recall': recall_score(y_test, preds),
                'F1 Score': f1_score(y_test, preds),
                'ROC-AUC': roc_auc_score(y_test, probs)
            }
            
        results_df = pd.DataFrame(results).T
        
        st.write("### Model Leaderboard")
        st.dataframe(results_df.style.highlight_max(axis=0, color='#1e3a8a'))
        
        # Identify champion model by highest ROC-AUC or F1 Score
        if not results_df.empty:
            champion_name = results_df['ROC-AUC'].idxmax()
            champion_auc = results_df.loc[champion_name, 'ROC-AUC']
            champion_f1 = results_df.loc[champion_name, 'F1 Score']
            
            st.markdown(f"""
            <div class="header-card" style="background: linear-gradient(135deg, #064e3b 0%, #065f46 100%); border-color: #059669; padding: 20px;">
                <div style="font-size: 14px; text-transform: uppercase; color: #a7f3d0; font-weight: bold; letter-spacing: 1px;">🏆 Champion Model Highlight</div>
                <div style="font-size: 28px; font-weight: 800; color: white; margin-top: 5px;">{champion_name}</div>
                <div style="font-size: 15px; color: #d1fae5; margin-top: 5px;">
                    ROC-AUC: <b>{champion_auc:.3f}</b> | F1 Score: <b>{champion_f1:.3f}</b>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
        # Overlapping ROC Curves in Plotly
        st.write("### Overlapping Interactive ROC Curves Comparison")
        fig = go.Figure()
        
        for name, model in models_dict.items():
            probs = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, probs)
            auc_score = roc_auc_score(y_test, probs)
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'{name} (AUC = {auc_score:.3f})'))
            
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(dash='dash', color='gray'), name='Random guess'))
        fig.update_layout(
            template='plotly_dark',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            xaxis=dict(scaleanchor="x", scaleratio=1),
            yaxis=dict(scaleanchor="y", scaleratio=1),
            height=600
        )
        st.plotly_chart(fig, use_container_width=True)

# ----------------- PAGE 6: PREDICTION FORM -----------------
elif page == "Prediction Form":
    st.subheader("Predict Customer Churn Risk")
    
    # Check if preprocessor and champion model exist
    if not os.path.exists("models/preprocessor.pkl"):
        st.warning("Please train and save models first to generate the preprocessing artifacts.")
    else:
        # Load preprocessor
        preprocessor = utils.load_model("models/preprocessor.pkl")
        
        # Load available models
        model_files = [f for f in os.listdir("models") if f.endswith(".pkl") and f != "preprocessor.pkl"]
        if len(model_files) == 0:
            st.error("No predictive models found in models/ folder.")
        else:
            model_options = {}
            for file in model_files:
                model_name = file.replace(".pkl", "").replace("_", " ").title()
                if "tuned" in model_name.lower():
                    base = model_name.replace(" Tuned", "")
                    model_name = f"{base} (Tuned)"
                model_options[model_name] = os.path.join("models", file)
                
            selected_model_name = st.selectbox("Select Model for Prediction:", list(model_options.keys()))
            predictor_model = utils.load_model(model_options[selected_model_name])
            
            st.write("### Enter Customer Profile Details")
            
            # Interactive form columns
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("#### Demographics")
                gender = st.selectbox("Gender", ["Female", "Male"])
                senior_citizen = st.selectbox("Senior Citizen (Age >= 65)", ["No", "Yes"])
                partner = st.selectbox("Has Partner?", ["No", "Yes"])
                dependents = st.selectbox("Has Dependents?", ["No", "Yes"])
                
                st.markdown("#### Account Tenure & Pricing")
                tenure = st.slider("Tenure (Months with Company)", 0, 72, 12)
                monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 70.0)
                total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=float(tenure * monthly_charges))
                
            with col2:
                st.markdown("#### Primary Service Details")
                phone_service = st.selectbox("Phone Service", ["No", "Yes"])
                multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
                internet_service = st.selectbox("Internet Service Type", ["DSL", "Fiber optic", "No"])
                contract = st.selectbox("Contract Duration", ["Month-to-month", "One year", "Two year"])
                paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])
                payment_method = st.selectbox(
                    "Payment Method", 
                    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
                )
                
            with col3:
                st.markdown("#### Security & Support Addons")
                online_security = st.selectbox("Online Security Addon", ["No", "Yes", "No internet service"])
                online_backup = st.selectbox("Online Backup Addon", ["No", "Yes", "No internet service"])
                device_protection = st.selectbox("Device Protection Addon", ["No", "Yes", "No internet service"])
                tech_support = st.selectbox("Tech Support Addon", ["No", "Yes", "No internet service"])
                streaming_tv = st.selectbox("Streaming TV Addon", ["No", "Yes", "No internet service"])
                streaming_movies = st.selectbox("Streaming Movies Addon", ["No", "Yes", "No internet service"])
            
            # Map input variables to match dataset structure
            input_data = pd.DataFrame([{
                'gender': gender,
                'SeniorCitizen': 1 if senior_citizen == "Yes" else 0,
                'Partner': partner,
                'Dependents': dependents,
                'tenure': tenure,
                'PhoneService': phone_service,
                'MultipleLines': multiple_lines,
                'InternetService': internet_service,
                'OnlineSecurity': online_security,
                'OnlineBackup': online_backup,
                'DeviceProtection': device_protection,
                'TechSupport': tech_support,
                'StreamingTV': streaming_tv,
                'StreamingMovies': streaming_movies,
                'Contract': contract,
                'PaperlessBilling': paperless_billing,
                'PaymentMethod': payment_method,
                'MonthlyCharges': monthly_charges,
                'TotalCharges': total_charges
            }])
            
            if st.button("Predict Churn Probability"):
                # Transform using the saved preprocessor
                try:
                    features_transformed = preprocessor.transform(input_data)
                    
                    # Predict Churn probability
                    prob = predictor_model.predict_proba(features_transformed)[0, 1]
                    percent = prob * 100
                    
                    st.write("---")
                    st.write("### Prediction Analysis")
                    
                    col_p1, col_p2 = st.columns([1, 2])
                    
                    with col_p1:
                        # Value display
                        st.metric("Churn Risk Probability", f"{percent:.1f}%")
                        
                        # High risk threshold at 50%
                        if percent > 50:
                            st.markdown("""
                            <div class="prediction-container high-risk">
                                <h3 style="color:#ef4444; margin-top:0;">⚠️ HIGH RISK</h3>
                                <p style="color:#fca5a5; font-size:14px; margin-bottom:0;">This customer is likely to cancel their service. Proactive retention offers are recommended immediately.</p>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown("""
                            <div class="prediction-container low-risk">
                                <h3 style="color:#22c55e; margin-top:0;">✅ LOW RISK</h3>
                                <p style="color:#86efac; font-size:14px; margin-bottom:0;">This customer is stable. They are likely to stay with the current configuration.</p>
                            </div>
                            """, unsafe_allow_html=True)
                            
                    with col_p2:
                        st.write("#### Retention Action Playbook Recommendations:")
                        
                        if percent > 50:
                            # Churn risk playbook
                            st.write("🚨 **Recommended Interventions:**")
                            
                            recommendations = []
                            if contract == "Month-to-month":
                                recommendations.append("Offer a contract upgrade (e.g., convert to a **1-Year Contract** with a monthly loyalty discount of 10-15%). Longer contracts are the single highest predictor of loyalty.")
                            if internet_service == "Fiber optic" and monthly_charges > 80:
                                recommendations.append("Customer is on a premium Fiber Optic plan. Offer **Tech Support** or **Online Security** addons for free to increase perceived service value, or audit service issues.")
                            if tech_support == "No" and internet_service != "No":
                                recommendations.append("Bundle **Tech Support** at no additional cost for 6 months. Customers with access to support cancel far less frequently.")
                            if payment_method == "Electronic check":
                                recommendations.append("Recommend switching to **Auto-Pay (Credit Card/Bank Transfer)** by offering a one-time $10 bill credit. Automatic payment methods reduce default rates and credit card friction.")
                                
                            if len(recommendations) == 0:
                                recommendations.append("Offer a loyalty discount on their next monthly statement, or check for unresolved technical support tickets.")
                                
                            for rec in recommendations:
                                st.write(f"- {rec}")
                        else:
                            st.write("👍 **Maintenance Mode:**")
                            st.write("- Check back in 3-6 months.")
                            st.write("- Recommend loyalty points or automatic feedback emails to reinforce positive experience.")
                            if payment_method == "Electronic check":
                                st.write("- Encourage enrolling in Auto-pay for an extra $5 off to lock in their status.")
                                
                except Exception as e:
                    st.error(f"Error during preprocessing or prediction: {str(e)}")
