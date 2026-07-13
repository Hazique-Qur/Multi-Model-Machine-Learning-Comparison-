import os
import pandas as pd
import numpy as np
import utils

def main():
    print("Loading data...")
    df = utils.load_and_clean_data("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    
    print("Preprocessing and splitting...")
    # Preprocess and split with SMOTE enabled (optional, let's set use_smote=True to balance 73/27 split)
    X_train, X_test, y_train, y_test, preprocessor, feature_names = utils.preprocess_and_split(df, use_smote=True)
    
    # Save the preprocessor to models/ for future app deployments
    os.makedirs("models", exist_ok=True)
    utils.save_model(preprocessor, "models/preprocessor.pkl")
    print("Saved preprocessor to models/preprocessor.pkl")
    
    # Also save train/test splits for reproducibility
    os.makedirs("data", exist_ok=True)
    np.save("data/X_train.npy", X_train)
    np.save("data/X_test.npy", X_test)
    np.save("data/y_train.npy", y_train)
    np.save("data/y_test.npy", y_test)
    
    print("Getting baseline models...")
    models = utils.get_models()
    
    print("Training baseline models...")
    trained_models, results_df = utils.train_and_evaluate_all(X_train, X_test, y_train, y_test, models)
    print("\n--- Baseline Model Leaderboard ---")
    print(results_df)
    results_df.to_csv("visuals/baseline_leaderboard.csv")
    
    # Save baseline models
    for name, model in trained_models.items():
        filename = name.lower().replace(" ", "_") + ".pkl"
        utils.save_model(model, f"models/{filename}")
        print(f"Saved baseline model to models/{filename}")
        
    print("\nTuning models (Random Forest and XGBoost)...")
    tuned_models, tuning_results_df = utils.tune_models(X_train, y_train, X_test, y_test)
    print("\n--- Tuned Model Leaderboard ---")
    print(tuning_results_df)
    tuning_results_df.to_csv("visuals/tuned_leaderboard.csv")
    
    # Save tuned models
    for name, model in tuned_models.items():
        filename = name.lower().replace(" ", "_").replace("(", "").replace(")", "") + ".pkl"
        utils.save_model(model, f"models/{filename}")
        print(f"Saved tuned model to models/{filename}")
        
    # Combine baseline and tuned models for visualizations
    all_models = {**trained_models, **tuned_models}
    
    print("\nGenerating and saving visualizations...")
    utils.save_all_visuals(all_models, X_test, y_test, df, "visuals")
    print("Saved all visualizations to visuals/")
    
    print("Done!")

if __name__ == "__main__":
    main()
