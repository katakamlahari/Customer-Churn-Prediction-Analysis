# Customer Churn Prediction Web App

This is a Streamlit-based web application for predicting customer churn using machine learning. The application provides an interactive interface for data analysis, model training, and making predictions.

## Features

- **Data Upload & EDA**: Upload your customer data and view exploratory data analysis including statistical summaries and visualizations
- **Model Training**: Train a Random Forest model on your data with automatic feature engineering
- **Prediction**: Make real-time predictions for customer churn using the trained model

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd ChurnPrediction
```

2. Install the required packages:
```bash
pip install -r requirements.txt
```

## Usage

1. Run the Streamlit app:
```bash
streamlit run app.py
```

2. Open your web browser and navigate to the URL shown in the terminal (typically http://localhost:8501)

3. Use the sample data provided (`sample_data.csv`) or upload your own CSV file with similar columns

## Data Format

Your input data should be a CSV file with the following columns:
- CustomerID: Unique identifier for each customer
- Age: Customer's age
- Tenure: Number of months the customer has been with the company
- MonthlyCharges: Monthly charges for the customer
- TotalCharges: Total charges accumulated
- Gender: Customer's gender
- InternetService: Type of internet service
- Contract: Type of contract
- PaymentMethod: Payment method used
- Churn: Target variable (0 for no churn, 1 for churn)

## Model Details

The application uses a Random Forest Classifier with the following features:
- Automatic handling of categorical variables
- Feature scaling
- Feature importance visualization
- Model performance metrics

## Contributing

Feel free to submit issues, fork the repository, and create pull requests for any improvements.