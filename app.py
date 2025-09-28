import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import io

try:
    # Set page configuration
    st.set_page_config(page_title='Customer Churn Prediction', layout='wide')

    # Add custom CSS
    st.markdown("""
    <style>
    .main {
        padding: 20px;
    }
    .stButton>button {
        width: 100%;
    }
    </style>
    """, unsafe_allow_html=True)

    # Title and description
    st.title('Customer Churn Prediction Dashboard')
    st.markdown('''
    This application helps predict customer churn using machine learning. 
    Upload your customer data and get predictions instantly!
    ''')

    # Sidebar
    st.sidebar.title('Navigation')
    page = st.sidebar.radio('Go to', ['Data Upload & EDA', 'Model Training', 'Prediction'])

    # Initialize session state
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'model' not in st.session_state:
        st.session_state.model = None
    if 'scaler' not in st.session_state:
        st.session_state.scaler = None
    if 'feature_names' not in st.session_state:
        st.session_state.feature_names = None

    # Data Upload & EDA page
    if page == 'Data Upload & EDA':
        st.header('Data Upload and Exploratory Data Analysis')
        
        uploaded_file = st.file_uploader('Upload your CSV file', type=['csv'])
        
        if uploaded_file is not None:
            try:
                data = pd.read_csv(uploaded_file)
                st.session_state.data = data
                
                st.subheader('Data Preview')
                st.write(data.head())
                
                st.subheader('Data Info')
                buffer = io.StringIO()
                data.info(buf=buffer)
                st.text(buffer.getvalue())
                
                st.subheader('Statistical Summary')
                numeric_cols = data.select_dtypes(include=['int64', 'float64']).columns
                st.write(data[numeric_cols].describe())
                
                st.subheader('Correlation Heatmap (Numeric Features)')
                fig, ax = plt.subplots(figsize=(10, 8))
                sns.heatmap(data[numeric_cols].corr(), annot=True, cmap='coolwarm', ax=ax)
                st.pyplot(fig)
                
                if 'Churn' in data.columns:
                    st.subheader('Churn Distribution')
                    fig, ax = plt.subplots()
                    data['Churn'].value_counts().plot(kind='pie', autopct='%1.1f%%')
                    st.pyplot(fig)
                    
                    # Categorical Features Analysis
                    st.subheader('Categorical Features Analysis')
                    categorical_cols = data.select_dtypes(include=['object']).columns
                    for col in categorical_cols:
                        if col != 'CustomerID':
                            st.write(f'\n{col} Distribution by Churn')
                            fig, ax = plt.subplots(figsize=(10, 6))
                            pd.crosstab(data[col], data['Churn']).plot(kind='bar', ax=ax)
                            plt.title(f'{col} vs Churn')
                            plt.xlabel(col)
                            plt.ylabel('Count')
                            st.pyplot(fig)
                else:
                    st.error('The uploaded data must contain a "Churn" column')
            except Exception as e:
                st.error(f'Error processing the file: {str(e)}')

    # Model Training page
    if page == 'Model Training':
        st.header('Model Training')
        
        if st.session_state.data is not None:
            data = st.session_state.data
            
            if 'Churn' in data.columns:
                try:
                    # Prepare data for training
                    X = data.drop(['Churn', 'CustomerID'], axis=1, errors='ignore')
                    y = data['Churn']
                    
                    # Handle categorical variables
                    X = pd.get_dummies(X)
                    st.session_state.feature_names = X.columns.tolist()
                    
                    # Split the data
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                    
                    # Scale the features
                    scaler = StandardScaler()
                    X_train_scaled = scaler.fit_transform(X_train)
                    X_test_scaled = scaler.transform(X_test)
                    
                    st.session_state.scaler = scaler
                    
                    if st.button('Train Model'):
                        with st.spinner('Training in progress...'):
                            # Train the model
                            model = RandomForestClassifier(n_estimators=100, random_state=42)
                            model.fit(X_train_scaled, y_train)
                            st.session_state.model = model
                            
                            # Make predictions
                            y_pred = model.predict(X_test_scaled)
                            
                            # Display results
                            st.subheader('Model Performance')
                            st.write(f'Accuracy: {accuracy_score(y_test, y_pred):.2f}')
                            st.write('Classification Report:')
                            st.code(classification_report(y_test, y_pred))
                            
                            # Feature importance
                            st.subheader('Feature Importance')
                            feature_importance = pd.DataFrame({
                                'feature': X.columns,
                                'importance': model.feature_importances_
                            }).sort_values('importance', ascending=False)
                            
                            fig, ax = plt.subplots(figsize=(10, 6))
                            sns.barplot(data=feature_importance.head(10), x='importance', y='feature')
                            plt.title('Top 10 Most Important Features')
                            st.pyplot(fig)
                except Exception as e:
                    st.error(f'Error during model training: {str(e)}')
            else:
                st.error('The uploaded data must contain a "Churn" column')
        else:
            st.warning('Please upload your data first in the "Data Upload & EDA" page')

    # Prediction page
    if page == 'Prediction':
        st.header('Churn Prediction')
        
        if st.session_state.model is not None and st.session_state.scaler is not None:
            st.subheader('Enter Customer Information')
            
            try:
                # Create input fields for features
                input_data = {}
                for column in st.session_state.data.drop(['Churn', 'CustomerID'], axis=1, errors='ignore').columns:
                    if st.session_state.data[column].dtype in ['int64', 'float64']:
                        input_data[column] = st.number_input(f'Enter {column}', value=0.0)
                    else:
                        # For categorical variables, create a selectbox with unique values
                        unique_values = st.session_state.data[column].unique().tolist()
                        input_data[column] = st.selectbox(f'Select {column}', unique_values)
                
                if st.button('Predict'):
                    # Prepare input data
                    input_df = pd.DataFrame([input_data])
                    input_df = pd.get_dummies(input_df)
                    
                    # Ensure the input has the same columns as training data
                    missing_cols = set(st.session_state.feature_names) - set(input_df.columns)
                    for col in missing_cols:
                        input_df[col] = 0
                    
                    input_df = input_df[st.session_state.feature_names]
                    
                    # Scale the input
                    input_scaled = st.session_state.scaler.transform(input_df)
                    
                    # Make prediction
                    prediction = st.session_state.model.predict(input_scaled)
                    probability = st.session_state.model.predict_proba(input_scaled)
                    
                    # Display results
                    st.subheader('Prediction Results')
                    st.write(f'Churn Prediction: {"Yes" if prediction[0] else "No"}')
                    st.write(f'Probability of Churning: {probability[0][1]:.2f}')
            except Exception as e:
                st.error(f'Error during prediction: {str(e)}')
        else:
            st.warning('Please train the model first in the "Model Training" page')

except Exception as e:
    st.error(f'An unexpected error occurred: {str(e)}')