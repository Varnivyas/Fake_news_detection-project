import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

import string
print("\n===== FAKE NEWS DETECTION SYSTEM =====\n")

# Download NLTK data
nltk.download('punkt')
nltk.download('stopwords')
# Load dataset
data = pd.read_csv("dataset/fake_news_dataset.csv")

# Show first 5 rows
print(data.head())
# Keep only required columns
data = data[['title', 'text', 'label']]
# Combine title and text
data['content'] = data['title'] + " " + data['text']

# Remove missing values
data = data.dropna()

# Convert all text data into string
data['text'] = data['text'].astype(str)

# Show dataset info
print("\nDataset Shape:", data.shape)

print("\nSample Data:")
print(data.head())
# Load English stopwords
stop_words = set(stopwords.words('english'))

# Text preprocessing function
def preprocess_text(text):

    # Convert to string
    text = str(text)

    # Lowercase
    text = text.lower()

    # Remove punctuation
    text = ''.join(
        char for char in text
        if char not in string.punctuation
    )

    # Simple split instead of word_tokenize
    words = text.split()

    # Remove stopwords
    words = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(words)
print(data['content'].isnull().sum())

print((data['content'] == "").sum())
# Remove empty content rows
data = data[data['content'] != ""]


# Apply preprocessing to all text
data['content'] = data['content'].apply(preprocess_text)
print("\nPreprocessing Completed")
print(data.head())
print(data['label'].value_counts())

# Features and labels
x = data['content']
# Convert labels into numbers
data['label'] = data['label'].map({
    'fake': 0,
    'real': 1
})

y = data['label']
# Split dataset
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

print("\nData Split Completed")
print(data['text'].head(10))
# Convert text into numerical form
vectorizer = TfidfVectorizer(
    stop_words='english',
    max_df=0.75,
    min_df=2,
    ngram_range=(1,2)
)

x_train_vectorized = vectorizer.fit_transform(x_train)
x_test_vectorized = vectorizer.transform(x_test)

print("\nVectorization Completed")
# Create model
model = PassiveAggressiveClassifier(
    max_iter=1000
)

# Train model
model.fit(x_train_vectorized, y_train)

print("\nModel Training Completed")
# Predict results
y_pred = model.predict(x_test_vectorized)

print("\nPrediction Completed")
# Accuracy score
score = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy: {score * 100:.2f}%")
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)
# Accuracy visualization
# Accuracy visualization

correct = score * 100
incorrect = 100 - correct

labels = ['Correct Predictions', 'Incorrect Predictions']
values = [correct, incorrect]

plt.figure(figsize=(6,5))

plt.bar(labels, values)

plt.title("Fake News Detection Model Performance")

plt.ylabel("Percentage")

plt.show()
print(data['label'].value_counts())
# User input prediction
# User prediction system

while True:

    news = input("\nEnter a news article:\n")

    news = preprocess_text(news)

    news_vectorized = vectorizer.transform([news])

    prediction = model.predict(news_vectorized)

    if prediction[0] == 0:
        print("\nPrediction: FAKE NEWS")
    else:
        print("\nPrediction: REAL NEWS")

    choice = input("\nDo you want to check another news? (yes/no): ")

    if choice.lower() != 'yes':
        break