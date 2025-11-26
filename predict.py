import joblib
import re

# Load saved model and vectorizer
model = joblib.load("sentiment_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

# Cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

# Input from user
review = input("Enter a review: ")

# Preprocess
cleaned = clean_text(review)
vector = tfidf.transform([cleaned])

# Predict
pred = model.predict(vector)[0]

if pred == 1:
    print("Sentiment: Positive 😄")
else:
    print("Sentiment: Negative 😠")