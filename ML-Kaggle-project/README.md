# Bank Customer Churn

This project is about bank customers. We want to know if a customer will leave the bank or stay.

## Data

The file is Churn_Modelling.csv. It has 10000 customers.

## Models

- Logistic Regression
- Neural Network

## Requirements

- Python 3
- pandas
- matplotlib
- seaborn
- scikit-learn

## How to run

Install the libraries:

    pip install pandas matplotlib seaborn scikit-learn

Run the project:

    python project.py

## Steps

1. Read the data.
2. Delete the columns we do not need.
3. Change text to numbers.
4. Split the data: 70% for training and 30% for testing.
5. Scale the data.
6. Find the best settings with 10-fold cross validation.
7. Test the two models.

## Results

| Metric | Logistic Regression | Neural Network |
|---|---|---|
| Accuracy | 0.811 | 0.867 |
| Precision | 0.542 | 0.762 |
| Recall | 0.199 | 0.461 |
| F1 | 0.291 | 0.574 |
| ROC AUC | 0.773 | 0.857 |

The Neural Network is better than Logistic Regression.
