import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Page settings
st.set_page_config(
    page_title="Spam Email Classifier",
    page_icon="📧",
    layout="centered"
)

# Title
st.title("📧 Spam Email Classifier")
st.write("Machine Learning model to detect spam messages.")

# Load dataset
df = pd.read_csv("spam.csv", encoding="latin-1")

# Keep needed columns
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

# Convert labels
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Features and labels
X = df['message']
y = df['label']

# Text vectorization
cv = CountVectorizer()
X = cv.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# Sidebar
st.sidebar.header("Model Information")
st.sidebar.write(f"Accuracy: {accuracy:.2f}")

# User input
input_mail = st.text_area("Enter your message")

if st.button("Predict"):

    if input_mail.strip() == "":
        st.warning("Please enter a message.")
    else:
        transformed_mail = cv.transform([input_mail])

        prediction = model.predict(transformed_mail)

        if prediction[0] == 1:
            st.error("🚨 Spam Message")
        else:
            st.success("✅ Not Spam")