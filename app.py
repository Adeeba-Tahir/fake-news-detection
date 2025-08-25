import streamlit as st
import joblib
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import numpy as np

# Load the trained model and vectorizer
try:
    model = joblib.load('best_model.pkl')
    tfidf_vectorizer = joblib.load('tfidf_vectorizer.pkl')
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
except FileNotFoundError:
    st.error("Error: Model files not found. Please run the training script first.")
    model = None
    tfidf_vectorizer = None

def preprocess_for_app(text):
    text = text.lower()
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = [lemmatizer.lemmatize(word) for word in text.split() if word not in stop_words]
    return " ".join(tokens)

# --- APP LAYOUT ---
st.set_page_config(page_title="Fake News Detector", page_icon="🕵️")
st.markdown("<h1 style='text-align: center; color: #E74C3C;'>Fake News Detector 🕵️‍♀️</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; font-size: 20px;'>Uncover misinformation with a click.</p>", unsafe_allow_html=True)

st.markdown("---")

# --- PREDICTION LOGIC ---
if model and tfidf_vectorizer:
    st.subheader("Enter a news headline or snippet below:")
    user_input = st.text_area(
        "Your News Article:",
        height=200,
        help="Example: 'Local officials announce $5 million grant to revitalize historic downtown.'"
    )

    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("Analyze News 🔍", use_container_width=True):
            if user_input:
                with st.spinner('Analyzing the text...'):
                    processed_input = preprocess_for_app(user_input)
                    vectorized_input = tfidf_vectorizer.transform([processed_input])
                    prediction = model.predict(vectorized_input)[0]
                
                st.markdown("---")
                st.subheader("Prediction Result:")
                
                if prediction == 0:
                    st.error(f"This appears to be **Fake News** 😠", icon="🚨")
                else:
                    st.success(f"This appears to be **Real News** ✅", icon="👍")
                    
                st.markdown(
                    """
                    <div style='text-align: center; font-size: 14px; font-style: italic; color: #7F8C8D;'>
                        Note: This model is a tool, not a definitive source. Always verify information from multiple sources.
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.warning("Please enter some text to get a prediction.")
else:
    st.info("The model is not loaded. Please train the model first.")