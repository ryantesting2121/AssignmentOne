# app.py
import streamlit as st
import joblib
import numpy as np

@st.cache_data
def load_model():
    return joblib.load("sentiment_model.pkl")

model = load_model()

st.title("🎬 Movie Review Sentiment Analyzer")
st.write("""
Welcome to the Movie Review Sentiment Analyzer!  
Paste a movie review below and the app will predict whether the sentiment is **positive** or **negative**.
""")

user_input = st.text_area("Enter a movie review to analyze:")

if st.button("Analyze"):
    if user_input.strip():
        prediction = model.predict([user_input])[0]
        probabilities = model.predict_proba([user_input])[0]
        prob_positive = np.round(probabilities[1] * 100, 2)
        prob_negative = np.round(probabilities[0] * 100, 2)

        if prediction == "positive":
            st.subheader(f"Predicted Sentiment: Positive 👍")
            st.write(f"Confidence: {prob_positive}% positive | {prob_negative}% negative")
        else:
            st.subheader(f"Predicted Sentiment: Negative 👎")
            st.write(f"Confidence: {prob_negative}% negative | {prob_positive}% positive")
    else:
        st.warning("⚠️ Please enter some text before analyzing.")
