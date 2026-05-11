import streamlit as st
import pandas as pd
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier

from nltk.corpus import stopwords

# Title
st.title("📰 Fake News Detection System")

st.write("Enter a news article below to check whether it is REAL or FAKE.")

# Load dataset
data = pd.read_csv("dataset/fake_news_dataset.csv")

# Keep required columns
data = data[['title', 'text', 'label']]

# Remove empty values
data = data.dropna()

# Combine title and text
data['content'] = data['title'] + " " + data['text']

# Stopwords
stop_words = set(stopwords.words('english'))

# Preprocessing function
def preprocess_text(text):

    text = str(text).lower()

    text = ''.join(
        char for char in text
        if char not in string.punctuation
    )

    words = text.split()

    words = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# Apply preprocessing
data['content'] = data['content'].apply(preprocess_text)

# Convert labels
data['label'] = data['label'].map({
    'fake': 0,
    'real': 1
})

# Features and labels
x = data['content']
y = data['label']

# Split dataset
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

# TF-IDF
vectorizer = TfidfVectorizer(
    stop_words='english'
)

x_train_vectorized = vectorizer.fit_transform(x_train)

# Train model
model = PassiveAggressiveClassifier(max_iter=1000)

model.fit(x_train_vectorized, y_train)

# User input
news_input = st.text_area("Enter News Article")

# Prediction button
if st.button("Predict"):

    processed_news = preprocess_text(news_input)

    news_vectorized = vectorizer.transform([processed_news])

    prediction = model.predict(news_vectorized)

    if prediction[0] == 0:
        st.error("⚠️ This news is predicted as FAKE.")
    else:
        st.success("✅ This news is predicted as REAL.")