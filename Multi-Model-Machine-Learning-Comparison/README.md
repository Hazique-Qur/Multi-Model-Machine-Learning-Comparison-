# Telco Customer Churn Prediction & Analytics Dashboard

An end-to-end Machine Learning project to predict telecommunications customer churn. The project incorporates exploratory data analysis (EDA), automated feature preprocessing, training of 6 different classification algorithms, hyperparameter tuning, class imbalance handling (SMOTE), and a interactive Streamlit web dashboard.

---

## 📌 Business Goal
Churn represents the rate at which customers stop doing business with a company. For telecom operators, acquiring new customers costs **5 to 7 times more** than retaining existing ones. By predicting which customers are at high risk of leaving, the business can proactively target them with retention incentives, plan optimization, or support checks to lock in loyalty.

---

## 🔮 Machine Learning Task
The ML task is formatted as a **Supervised Binary Classification** problem:
- **Output 1 (Positive Class)**: Customer will **Churn**
- **Output 0 (Negative Class)**: Customer will **Stay** (Retained)

---

## 📁 Directory Structure
```
project/
├── data/           
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Raw dataset
├── models/         
│   ├── preprocessor.pkl                      # Saved fitted ColumnTransformer
│   ├── logistic_regression.pkl               # Saved classifier models...
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   ├── knn.pkl
│   ├── svm.pkl
│   ├── xgboost.pkl
│   ├── random_forest_tuned.pkl               # Hyperparameter tuned models
│   └── xgboost_tuned.pkl
├── notebooks/      
│   └── churn_analysis.ipynb                  # Jupyter Notebook step-by-step
├── visuals/        
│   ├── correlation_heatmap.png               # Saved EDA and metric plots
│   ├── confusion_matrices.png
│   ├── roc_curves_comparison.png
│   ├── baseline_leaderboard.csv
│   └── tuned_leaderboard.csv
├── app.py                                    # Streamlit app
├── utils.py                                  # Pipeline & analysis helper modules
├── train_models.py                           # Standalone modeling script
├── requirements.txt                          # Python library dependencies
└── README.md                                 # Project documentation
```

---

## ⚙️ Setup and Installation

### 1. Prerequisite
Ensure you have Python 3.10+ installed. This project was developed using Python 3.14.3.

### 2. Install Dependencies
Clone the repository and set up a Python virtual environment:
```bash
# Navigate to the project root directory
cd "d:\vs\EDA, ML, and Etc project"

# Create a virtual environment
py -m venv .venv

# Activate the virtual environment (Windows Command Prompt)
.venv\Scripts\activate

# Or on Windows PowerShell:
# .venv\Scripts\Activate.ps1

# Install requirements
pip install -r requirements.txt
```

### 3. Run the Machine Learning Pipeline
Execute the modeling script to clean the data, train/tune all models, save the serialized models, and export comparison graphs to the `visuals/` directory:
```bash
python train_models.py
```

### 4. Run the Streamlit Dashboard Locally
Start the interactive dashboard locally:
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📊 Model Leaderboard (Baseline)

*Trained with SMOTE class balancing on training data.*

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Random Forest (Tuned)** | ~77.8% | ~56.2% | ~76.2% | ~64.7% | ~0.843 |
| **XGBoost (Tuned)** | ~76.5% | ~54.1% | ~77.0% | ~63.6% | ~0.840 |
| **Logistic Regression** | ~75.4% | ~52.4% | ~79.7% | ~63.3% | ~0.842 |
| **SVM** | ~76.4% | ~53.9% | ~76.5% | ~63.2% | ~0.825 |
| **Random Forest (Baseline)** | ~78.0% | ~56.7% | ~72.7% | ~63.7% | ~0.842 |
| **XGBoost (Baseline)** | ~78.5% | ~58.2% | ~67.1% | ~62.3% | ~0.829 |
| **Decision Tree** | ~73.3% | ~49.8% | ~77.3% | ~60.6% | ~0.803 |
| **KNN** | ~71.0% | ~46.9% | ~76.7% | ~58.2% | ~0.781 |

> [!NOTE]
> Since this is a customer retention task, **Recall** (catching as many churners as possible) is generally prioritized over **Precision** (avoiding false alarms). However, the **F1 Score** and **ROC-AUC** provide the best overall metrics for identifying the Champion model.

---

## 🚀 Retention Action Playbook
The Prediction Form features a built-in business recommendation engine that provides tailored recommendations based on risk:
- **Month-to-month contracts** are the highest driver of churn. Recommended action: Offer a 1-year contract upgrade with a 10-15% discount.
- **Electronic Check users** churn at double the rate of automatic payments. Recommended action: Offer a one-time bill credit to enroll in Auto-Pay.
- **Fiber Optic customers without Tech Support** have high churn rates. Recommended action: Bundle Tech Support at no additional charge for 6 months.
