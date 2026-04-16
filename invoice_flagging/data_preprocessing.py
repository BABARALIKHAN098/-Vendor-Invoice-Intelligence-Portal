import sqlite3
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os


def load_invoice_data():
    db_path = r'E:/100 days MachineLearning/Project of Machine Learning/Auto_invoice_generator/inventory.db'
    conn = sqlite3.connect(db_path)

    query = """
    WITH purchase_agg AS (
        SELECT 
            PONumber,
            COUNT(DISTINCT Brand) AS total_brands,
            SUM(Quantity) AS total_item_quantity,
            SUM(Dollars) AS total_item_dollars,
            AVG(julianday(ReceivingDate) - julianday(PODate)) AS avg_receiving_delay
        FROM purchases
        GROUP BY PONumber
    ),
    invoice_agg AS (
        SELECT 
            PONumber,
            SUM(Quantity) AS total_invoice_quantity,
            SUM(Dollars) AS total_invoice_dollars,
            SUM(Freight) AS total_freight,
            AVG(julianday(InvoiceDate) - julianday(PODate)) AS avg_po_to_invoice_days,
            AVG(julianday(PayDate) - julianday(InvoiceDate)) AS avg_days_to_pay
        FROM vendor_invoice
        GROUP BY PONumber
    )

    SELECT 
        p.PONumber,
        p.total_brands,
        p.total_item_quantity,
        p.total_item_dollars,
        p.avg_receiving_delay,
        vi.total_invoice_quantity,
        vi.total_invoice_dollars,
        vi.total_freight,
        vi.avg_po_to_invoice_days,
        vi.avg_days_to_pay
    FROM purchase_agg p
    LEFT JOIN invoice_agg vi
    ON p.PONumber = vi.PONumber
    """

    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


def create_invoice_risk_label(row):
    # handle NULL
    if pd.isna(row['total_invoice_dollars']):
        return 1

    # invoice mismatch
    if abs(row['total_invoice_dollars'] - row['total_item_dollars']) > 5:
        return 1
    
    # abnormal delay
    if row['avg_receiving_delay'] > 10:
        return 1
    
    return 0


def apply_labels(df):
    df['flag_invoice'] = df.apply(create_invoice_risk_label, axis=1)
    return df


def split_data(df, features, target):
    X = df[features]
    y = df[target]

    return train_test_split(
        X, y, test_size=0.2, random_state=42
    )


def scale_features(X_train, X_test, scaler_path):
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ensure folder exists
    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)

    joblib.dump(scaler, scaler_path)

    return X_train_scaled, X_test_scaled