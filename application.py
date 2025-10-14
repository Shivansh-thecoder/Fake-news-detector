import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')
stop=set(stopwords.words('english'))

def clean_text(text):
    text=str(text).lower()
    text=re.sub(r'[^a-z\s]','',text)
    words=[w for w in text.split() if w not in stop]
    return " ".join(words)

model=pickle.load(open('models/model.pkl','rb'))
vectorizer=pickle.load(open('models/vectorizer.pkl','rb'))

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")
st.title("📰 Fake News Detection App")
st.write("Detect whether a news article is **real** or **fake** using Machine Learning.")

user_input=st.text_area("Enter a news article text here:")

if st.button('PREDICT'):
    if user_input.strip()=="":
         st.warning("⚠️ Please enter some text first.")
    else:
        cleaned=clean_text(user_input)
        vec=vectorizer.transform([cleaned])
        pred=model.predict(vec)[0]
        label = "✅ Real News" if pred == 1 else "🚨 Fake News"
        st.success(f"Prediction: {label}")