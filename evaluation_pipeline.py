"""
Module 5 Week A — Integration: ML Evaluation Pipeline

Builds a structured evaluation pipeline that compares 5 model
configurations using cross-validation with ColumnTransformer + Pipeline.
Includes Challenge Extensions: Per-class analysis, Feature Engineering, and Custom CV.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_validate, StratifiedKFold, train_test_split, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# --- Constants ---
NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges", "num_support_calls", 
                    "senior_citizen", "has_partner", "has_dependents"]
CATEGORICAL_FEATURES = ["gender", "contract_type", "internet_service", "payment_method"]

# --- Task 1: Load and Prepare Data ---
def load_and_prepare(filepath="data/telecom_churn.csv"):
    """Loads data, drops identifiers, and splits features from target."""
    df = pd.read_csv(filepath)
    if 'customer_id' in df.columns:
        df = df.drop(columns=['customer_id'])
    
    y = df['churned']
    X = df.drop(columns=['churned'])
    return X, y

# --- Task 2 & Challenge Level 2: Pipeline Factory ---
def build_preprocessor():
    """Builds the base ColumnTransformer for numeric and categorical scaling/encoding."""
    return ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), NUMERIC_FEATURES),
            ('cat', OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL_FEATURES)
        ]
    )

def build_pipeline(model, include_poly=False):
    """
    Challenge Level 2: Factory function to build pipelines.
    Optionally adds interaction features using PolynomialFeatures.
    """
    preprocessor = build_preprocessor()
    steps = [('preprocessor', preprocessor)]
    
    if include_poly:
        # Adds interaction terms for numeric features (e.g., tenure * monthly_charges)
        steps.append(('poly', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)))
    
    steps.append(('clf', model))
    return Pipeline(steps)

# --- Task 3: Define Model Configurations ---
def define_models():
    """Defines the 5 model configurations required by the project."""
    # Using class_weight='balanced' to handle the imbalanced nature of churn data
    return {
        "LogReg_default": build_pipeline(LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)),
        "LogReg_L1": build_pipeline(LogisticRegression(C=0.1, penalty='l1', solver='saga', 
                                                       class_weight="balanced", random_state=42, max_iter=1000)),
        "RidgeClassifier": build_pipeline(RidgeClassifier(class_weight="balanced", random_state=42)),
        "Dummy_most_frequent": build_pipeline(DummyClassifier(strategy='most_frequent')),
        "Dummy_stratified": build_pipeline(DummyClassifier(strategy='stratified', random_state=42))
    }

# --- Challenge Level 3: Custom CV Engine ---
def custom_cross_val_score(model, X, y, k=5):
    """Manually implements cross-validation using NumPy/Pandas logic."""
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    scores = []
    
    for train_index, val_index in skf.split(X, y):
        # Manual Split
        X_train_fold, X_val_fold = X.iloc[train_index], X.iloc[val_index]
        y_train_fold, y_val_fold = y.iloc[train_index], y.iloc[val_index]
        
        # Fit and Predict
        model.fit(X_train_fold, y_train_fold)
        y_pred = model.predict(X_val_fold)
        scores.append(f1_score(y_val_fold, y_pred))
        
    return np.mean(scores)

# --- Task 4: Cross-Validation Evaluation ---
def evaluate_models(models, X, y):
    """Performs 5-fold cross-validation and collects performance metrics."""
    results_list = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ['accuracy', 'precision', 'recall', 'f1']

    for name, pipeline in models.items():
        cv_res = cross_validate(pipeline, X, y, cv=skf, scoring=scoring)
        results_list.append({
            'model': name,
            'accuracy_mean': cv_res['test_accuracy'].mean(),
            'precision_mean': cv_res['test_precision'].mean(),
            'recall_mean': cv_res['test_recall'].mean(),
            'f1_mean': cv_res['test_f1'].mean()
        })
    return pd.DataFrame(results_list)

# --- Task 5: Final Evaluation ---
def final_evaluation(pipeline, X_train, X_test, y_train, y_test):
    """Trains the best model on full train set and evaluates on held-out test set."""
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    
    return {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred)
    }

# --- Execution ---
if __name__ == "__main__":
    # Task 1: Data Preparation
    X, y = load_and_prepare()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Dataset Split: Train={len(X_train)}, Test={len(X_test)}")

    # Task 4: Compare Models
    models = define_models()
    results = evaluate_models(models, X_train, y_train)
    print("\n=== Task 4: Model Comparison Table (CV results) ===")
    print(results.to_string(index=False))

    # Challenge Level 1: Per-Class Analysis
    print("\n=== Challenge Level 1: Detailed Per-Class Analysis ===")
    # Selecting best non-dummy model based on F1
    best_model_name = results.loc[results[~results['model'].str.contains('Dummy')]['f1_mean'].idxmax(), 'model']
    best_pipe = models[best_model_name]
    
    y_train_pred = cross_val_predict(best_pipe, X_train, y_train, cv=5)
    print(f"Classification Report for {best_model_name}:")
    print(classification_report(y_train, y_train_pred))

    # Challenge Level 2: Feature Engineering
    print("\n=== Challenge Level 2: Feature Engineering Impact ===")
    poly_pipe = build_pipeline(LogisticRegression(class_weight="balanced", random_state=42), include_poly=True)
    poly_f1 = custom_cross_val_score(poly_pipe, X_train, y_train)
    print(f"F1-Score with Polynomial Interactions: {poly_f1:.4f}")

    # Task 5: Final Evaluation
    print("\n=== Task 5: Final Evaluation on Test Set ===")
    test_metrics = final_evaluation(best_pipe, X_train, X_test, y_train, y_test)
    for metric, value in test_metrics.items():
        print(f"Final Test {metric.capitalize()}: {value:.4f}")