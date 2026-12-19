import os
import sys
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

def load_data(filepath='poor_and_rich_data.csv'):
    """Loads the dataset and validates its existence."""
    if not os.path.exists(filepath):
        print(f"Error: '{filepath}' not found. Run 'poor_and_rich.py' first to generate the dataset.")
        sys.exit(1)

    df = pd.read_csv(filepath)
    print(f"Loaded '{filepath}' with {df.shape[0]} rows and {df.shape[1]} columns.")
    return df

def preprocess_data(df):
    """Separates features and target labels, encoding target categories."""
    feature_cols = [
        'Age', 'Education_Years', 'Dependents',
        'Annual_Income', 'Monthly_Expenses',
        'Savings', 'Assets_Value', 'Debt',
        'Net_Worth', 'Savings_Ratio'
    ]
    X = df[feature_cols]
    y = df['Category']

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.25, random_state=42, stratify=y_encoded
    )
    return X_train, X_test, y_train, y_test, feature_cols, label_encoder

def train_and_tune_model(X_train, y_train):
    """Trains a Random Forest Classifier using GridSearchCV for optimal parameters."""
    print("\nTraining Random Forest with Hyperparameter Tuning...")
    base_rf = RandomForestClassifier(random_state=42)

    param_grid = {
        'n_estimators':,
        'max_depth': [None, 5, 10],
        'min_samples_split':,
        'min_samples_leaf': [1, 2]
    }

    grid_search = GridSearchCV(
        estimator=base_rf,
        param_grid=param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1
    )
    grid_search.fit(X_train, y_train)

    print(f"Best Parameters Found: {grid_search.best_params_}")
    return grid_search.best_estimator_

def evaluate_model(model, X_train, y_train, X_test, y_test, feature_cols, label_encoder):
    """Evaluates model performance, cross-validation score, and feature importance."""
    cv_scores = cross_val_score(model, X_train, y_train, cv=5)
    print(f"\n5-Fold Cross-Validation Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    y_pred = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    print(f"Test Set Accuracy: {test_accuracy:.4f}")

    print("\n--- Confusion Matrix ---")
    print(confusion_matrix(y_test, y_pred))

    print("\n--- Classification Report ---")
    target_names = label_encoder.classes_
    print(classification_report(y_test, y_pred, target_names=target_names))

    # Feature Importance
    importances = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': model.feature_importances_
    }).sort_values(by='Importance', ascending=False)

    print("--- Top Feature Importances ---")
    print(importances.to_string(index=False))

def predict_new_profiles(model, feature_cols, label_encoder):
    """Tests the trained model on unseen sample profiles."""
    new_samples = pd.DataFrame([
        {
            'Age': 26, 'Education_Years': 12, 'Dependents': 2,
            'Annual_Income': 32000, 'Monthly_Expenses': 2400,
            'Savings': 1500, 'Assets_Value': 3000, 'Debt': 12000,
            'Net_Worth': -7500, 'Savings_Ratio': 0.0469
        },
        {
            'Age': 45, 'Education_Years': 18, 'Dependents': 1,
            'Annual_Income': 165000, 'Monthly_Expenses': 5500,
            'Savings': 95000, 'Assets_Value': 240000, 'Debt': 15000,
            'Net_Worth': 320000, 'Savings_Ratio': 0.5758
        }
    ])[feature_cols]

    preds = model.predict(new_samples)
    probs = model.predict_proba(new_samples)
    decoded_preds = label_encoder.inverse_transform(preds)

    print("\n--- Predictions on New Profiles ---")
    for idx, label in enumerate(decoded_preds):
        confidence = np.max(probs[idx]) * 100
        print(f"Profile {idx + 1} (Income: ${new_samples.iloc[idx]['Annual_Income']:,.0f}, "
              f"Net Worth: ${new_samples.iloc[idx]['Net_Worth']:,.0f}) -> Predicted: {label} ({confidence:.1f}% confidence)")

if __name__ == "__main__":
    data = load_data('poor_and_rich_data.csv')
    X_train, X_test, y_train, y_test, features, encoder = preprocess_data(data)

    best_rf_model = train_and_tune_model(X_train, y_train)
    evaluate_model(best_rf_model, X_train, y_train, X_test, y_test, features, encoder)
    predict_new_profiles(best_rf_model, features, encoder)

    # Save the trained model to disk
    joblib.dump(best_rf_model, 'random_forest_poor_rich.pkl')
    print("\nTrained model saved as 'random_forest_poor_rich.pkl'")
