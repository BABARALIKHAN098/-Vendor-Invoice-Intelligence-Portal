# 📦 Vendor Invoice Intelligence Portal

## Table of Contents
- [Overview](#overview)
- [Business Impact](#business-impact)
- [Key Features](#key-features)
  - [Freight Cost Prediction](#1-freight-cost-prediction)
  - [Invoice Manual Approval Flag](#2-invoice-manual-approval-flag)
- [Screenshots](#screenshots)
- [Getting Started](#getting-started)
- [Directory Structure](#directory-structure)
- [Technologies Used](#technologies-used)

---

## Overview
The **Vendor Invoice Intelligence Portal** is an AI-driven internal analytics portal designed to drastically improve finance operations. By leveraging advanced machine learning models, the portal automatically forecasts freight costs and detects risky or abnormal vendor invoices. This reduces financial leakage and significantly lowers the manual workload for finance approval teams.

## Business Impact
- **Improved Cost Forecast:** Get highly accurate expectations of freight expenses.
- **Reduced Invoice Fraud & Anomalies:** Instantly flag suspicious invoices for closer inspection.
- **Faster Finance Operations:** Automatically approve safe invoices, allowing the team to focus only on flagged issues.

---

## Key Features

### 1. Freight Cost Prediction
Accurately predicts expected freight costs for vendor invoices to support budgeting, forecasting, and vendor negotiations.
- **Inputs:** 📦 Quantity, 💲 Invoice Dollars
- **Output:** Estimated Freight Cost (Formatted in currency)

### 2. Invoice Manual Approval Flag
Applies an anomaly detection framework to predict whether a vendor invoice requires manual approval based on historical patterns of abnormal costs and deliveries.
- **Inputs:** Invoice Quantity, Freight Cost, Invoice Dollars, Total Item Quantity, Total Item Dollars
- **Outputs:** Safe for Auto-Approval / Manual Approval needed

---

## Screenshots

Here is a visual overview of the portal and its capabilities:

<div align="center">
  <img src="images/Screenshot%202026-04-15%20170252.png" width="48%" alt="Screenshot 1"/>
  <img src="images/Screenshot%202026-04-15%20170353.png" width="48%" alt="Screenshot 2"/>
</div>
<br>
<div align="center">
  <img src="images/Screenshot%202026-04-15%20170412.png" width="48%" alt="Screenshot 3"/>
  <img src="images/Screenshot%202026-04-15%20170430.png" width="48%" alt="Screenshot 4"/>
</div>
<br>
<div align="center">
  <img src="images/Screenshot%202026-04-15%20170615.png" width="48%" alt="Screenshot 5"/>
  <img src="images/Screenshot%202026-04-15%20231703.png" width="48%" alt="Screenshot 6"/>
</div>

---

## Getting Started

### Prerequisites
Make sure you have python installed along with the dependencies defined in the requirements file.

### Installation & Execution
1. Clone the repository natively.
2. Install the necessary dependencies specified in `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

---

## Directory Structure
- `app.py`: Main entry point for the Streamlit GUI.
- `inventory.db`: Local database containing invoice records.
- `notebook/`: Exploratory Data Analysis and experimentation notebooks.
- `freight_data_preprocessing/`: Data loading and cleaning pipelines.
- `invoice_flagging/`: Data generation and logic for flagging anomalies.
- `inference/`: Model inferencing functions to compute real-time UI predictions.
- `models/`: Subdirectory containing saved, serialized machine learning models.
- `images/`: Local visual assets and screenshots to populate this Readme.

---

## Technologies Used
- **Language:** Python
- **Framework:** Streamlit
- **Data Engineering:** Pandas & NumPy
- **Visualization:** Plotly Express
