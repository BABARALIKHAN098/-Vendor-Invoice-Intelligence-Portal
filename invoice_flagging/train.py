from modeling_evaluation import train_random_forest, evaluate_classifier
from data_preprocessing import load_invoice_data, apply_labels, split_data, scale_features
import joblib
import os
import pandas as pd

FEATURES = [
    'total_invoice_quantity',
    'total_invoice_dollars',
    'total_freight',
    'total_item_quantity',
    'total_item_dollars'
]
TARGET = 'flag_invoice'

def main():
    # Load data
    print("Loading data...")
    df = load_invoice_data()
    
    # Apply labels
    print("Applying labels...")
    df = apply_labels(df)

    # Note: drop nans since the SQL query output may have NaNs for some columns
    df = df.dropna(subset=FEATURES + [TARGET])

    # Prepare data
    print("Preparing data...")
    X_train, X_test, y_train, y_test = split_data(df, FEATURES, TARGET)
    X_train_scaled, X_test_scaled = scale_features(
        X_train, X_test, 'models/scaler.pkl'
    )

    # Train model
    print("Training Random Forest Classifier...")
    grid_search = train_random_forest(X_train_scaled, y_train)

    # Evaluate model
    print("Evaluating model...")
    evaluate_classifier(
        grid_search.best_estimator_,
        X_test_scaled,
        y_test,
        'Random Forest Classifier'
    )

    # Save best model
    print("Saving model...")
    os.makedirs('models', exist_ok=True)
    joblib.dump(grid_search.best_estimator_, 'models/predict_flag_invoice.pkl')
    print("Pipeline completed successfully.")

if __name__ == "__main__":
    main()