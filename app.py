import streamlit as st
import pickle
import re
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# =======================
# 1. Load Trained Model
# =======================
with open("model.pkl", "rb") as f:   # replace with your model filename
    model = pickle.load(f)

with open("Vectorizer.pkl", "rb") as f:   # replace with your vectorizer filename
    vectorizer = pickle.load(f)

# --------------------------
# Text cleaning function
# --------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9]", " ", text)
    return text

# =======================
# 2. Streamlit UI
# =======================
st.set_page_config(page_title="Email Spam Classifier", layout="centered")

st.title("📧 Email Spam Classifier")
st.write("Paste your email/message below and check if it is spam or not.")

# User Input
email_text = st.text_area("Enter Email Text", height=200)

if st.button("Predict"):
    if email_text.strip() == "":
        st.warning("⚠️ Please enter some text before predicting.")
    else:
        # Preprocess & predict
        cleaned = clean_text(email_text)
        transformed = vectorizer.transform([cleaned])
        prediction = model.predict(transformed)[0]

        if prediction == 1:  # assuming 1 = spam, 0 = ham
            st.error("🚨 This Email is **SPAM**")
        else:
            st.success("✅ This Email is **NOT Spam**")
