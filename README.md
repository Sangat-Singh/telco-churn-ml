# Telco Customer Churn Prediction

## Project Overview

This project focuses on predicting customer churn for a
telecommunications company using machine learning techniques. Customer
churn prediction helps businesses identify customers who are likely to
leave, enabling proactive retention strategies.

The goal of this project is to build a classification model that
predicts whether a customer will churn based on demographic and
service-related features.

------------------------------------------------------------------------

## Dataset Information

The dataset used is the Telco Customer Churn Dataset from Kaggle.

-   Total records: 7,043
-   Features: 20 input features
-   Target variable: `Churn` (Yes/No)
-   After cleaning: 7,032 usable records

### Key Features:

-   Gender
-   SeniorCitizen
-   Partner
-   Dependents
-   Tenure
-   Contract type
-   Internet services
-   Payment method
-   Monthly charges
-   Total charges

------------------------------------------------------------------------

## Data Preprocessing

The following preprocessing steps were performed:

1.  Converted `TotalCharges` from string to numeric
2.  Removed rows with missing values (11 rows)
3.  Dropped `customerID` column (not useful for prediction)
4.  Encoded target variable:
    -   Yes → 1
    -   No → 0
5.  Applied One-Hot Encoding to categorical variables
6.  Split dataset into:
    -   80% Training data
    -   20% Testing data

------------------------------------------------------------------------

## Model Used

### Logistic Regression

Logistic Regression was chosen as the baseline model due to: - Strong
performance on tabular datasets - Interpretability - Computational
efficiency

------------------------------------------------------------------------

## Model Performance

### Accuracy:

78.82%

### Confusion Matrix:

\[\[916 117\] \[181 193\]\]

------------------------------------------------------------------------

## How to Run

### Install Dependencies

pip install pandas scikit-learn

### Run the Model

python churn_model.py

------------------------------------------------------------------------

## Project Structure

telco_churn_ml/ │ ├── data/ │ └── WA_Fn-UseC\_-Telco-Customer-Churn.csv
│ ├── notebooks/ │ └── churn_model.py │ ├── src/ │ └── README.md

------------------------------------------------------------------------

## Author

Sangat Singh\
B.Tech Computer Science\
SRM University
