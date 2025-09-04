import streamlit as st
import pandas as pd
import joblib

st.title("Heart Disease Prediction App")

st.sidebar.header("User Input Features")

def user_input_features():
    age = st.sidebar.number_input('Age', 20, 100, 50)
    sex = st.sidebar.selectbox('Sex', [0,1])
    cp = st.sidebar.selectbox('Chest Pain Type', [0,1,2,3])
    trestbps = st.sidebar.number_input('Resting BP', 80, 200, 120)
    chol = st.sidebar.number_input('Cholesterol', 100, 400, 200)
    fbs = st.sidebar.selectbox('Fasting Blood Sugar > 120 mg/dl', [0,1])
    restecg = st.sidebar.selectbox('Rest ECG', [0,1,2])
    thalach = st.sidebar.number_input('Max HR', 70, 210, 150)
    exang = st.sidebar.selectbox('Exercise Induced Angina', [0,1])
    oldpeak = st.sidebar.number_input('ST Depression', 0.0, 6.0, 1.0)
    slope = st.sidebar.selectbox('Slope', [0,1,2])
    ca = st.sidebar.selectbox('Number of Major Vessels (0-3)', [0,1,2,3])
    thal = st.sidebar.selectbox('Thalassemia', [0,1,2,3])

    data = {'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps,
            'chol': chol, 'fbs': fbs, 'restecg': restecg, 'thalach': thalach,
            'exang': exang, 'oldpeak': oldpeak, 'slope': slope, 'ca': ca, 'thal': thal}
    return pd.DataFrame(data, index=[0])

df = user_input_features()

st.subheader('User Input')
st.write(df)

# Load model if available
try:
    model = joblib.load('../models/final_model.pkl')
    prediction = model.predict(df)
    st.subheader('Prediction')
    st.write('Heart Disease' if prediction[0]==1 else 'No Heart Disease')
except:
    st.write("Model not trained yet. Please train and save model as final_model.pkl")
