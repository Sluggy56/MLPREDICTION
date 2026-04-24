import os
import pandas as pd
import numpy as np
import urllib.request
import urllib.error
import ssl
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from xgboost import XGBClassifier
import joblib
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score, confusion_matrix
import warnings

warnings.filterwarnings('ignore')

URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
DATA_PATH = "Telco-Customer-Churn.csv"

def download_data():
    if not os.path.exists(DATA_PATH):
        print(f"Downloading data from {URL}...")
        try:
            # Create unverified context if needed (to avoid remote SSL errors)
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            with urllib.request.urlopen(URL, context=ctx) as response, open(DATA_PATH, 'wb') as out_file:
                data = response.read()
                out_file.write(data)
            print("Download complete.")
        except Exception as e:
            print(f"Failed to download data: {e}")
            raise

def load_and_preprocess_data():
    download_data()
    df = pd.read_csv(DATA_PATH)
    
    # Basic cleaning
    # drop customerID as it is not predictive
    df.drop('customerID', axis=1, inplace=True)
    
    # TotalCharges is object initially because of empty strings ' ', replace with 0 and convert
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].replace(' ', '0'))
    
    # simplifying 'No internet service' or 'No phone service' categories into generic 'No'
    replace_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
    for col in replace_cols:
         df[col] = df[col].replace('No internet service', 'No')
    df['MultipleLines'] = df['MultipleLines'].replace('No phone service', 'No')
    
    # Target variable conversion to binary
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    
    # Define features and target
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    return X, y

def build_model(X, y):
    # Identifying column types
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X.select_dtypes(exclude=['object']).columns.tolist()

    # Preprocessing pipelines for both numeric and categorical data
    numerical_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(drop='first', handle_unknown='ignore') 

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ])

    # We use ImbPipeline because we apply SMOTE for handling imbalanced target variables.
    # SMOTE applies oversampling to the minority class *only during training*.
    model_pipeline = ImbPipeline(steps=[
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=42)),
        ('classifier', XGBClassifier(eval_metric='logloss', random_state=42))
    ])

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Training XGBoost Classifier using randomized hyperparameter search. This may take a moment...")
    
    # Advanced Model: XGBoost Hyperparameter tuning
    param_grid = {
        'classifier__n_estimators': [100, 200, 300],
        'classifier__max_depth': [3, 4, 6],
        'classifier__learning_rate': [0.01, 0.05, 0.1],
        'classifier__subsample': [0.8, 1.0],
        'classifier__colsample_bytree': [0.8, 1.0]
    }
    
    search = RandomizedSearchCV(model_pipeline, param_distributions=param_grid, n_iter=10, cv=3, scoring='roc_auc', random_state=42, n_jobs=-1)
    search.fit(X_train, y_train)
    
    best_model = search.best_estimator_
    print(f"Best Parameters Found: {search.best_params_}")
    
    # Evaluation
    print("\n--- Evaluation on Test Set ---")
    y_pred = best_model.predict(X_test)
    y_pred_proba = best_model.predict_proba(X_test)[:, 1]
    
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_pred_proba):.4f}")
    print(f"PR-AUC Score (Average Precision): {average_precision_score(y_test, y_pred_proba):.4f}")
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Save the full pipeline
    joblib.dump(best_model, 'xgboost_churn_pipeline.joblib')
    print("\n--- Pipeline successfully saved to 'xgboost_churn_pipeline.joblib' ---")
    
    # Pre-fit the preprocessor to export feature names for the SHAP interpretability dashboard
    preprocessor.fit(X)
    cat_features = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_cols).tolist()
    all_features = numerical_cols + cat_features
    joblib.dump(all_features, 'feature_names.joblib')

if __name__ == "__main__":
    Xframe, yframe = load_and_preprocess_data()
    build_model(Xframe, yframe)
