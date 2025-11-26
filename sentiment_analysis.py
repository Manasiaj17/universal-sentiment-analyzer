import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# LOAD DATA
df = pd.read_csv("IMDB Dataset.csv")

# Convert labels: positive->1, negative->0
df['sentiment'] = df['sentiment'].map({'positive': 1, 'negative': 0})

# Clean text
import re
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

df['clean_review'] = df['review'].apply(clean_text)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_review'], df['sentiment'], test_size=0.2, random_state=42
)

# Vectorize
tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
X_train = tfidf.fit_transform(X_train)
X_test = tfidf.transform(X_test)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Evaluate
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

# Predict new review
def predict_sentiment(review):
    review = clean_text(review)
    review_vec = tfidf.transform([review])
    pred = model.predict(review_vec)[0]
    return "Positive 😄" if pred == 1 else "Negative 😠"

print(predict_sentiment("this movie was amazing and I loved it!"))
print(predict_sentiment("worst movie ever waste of time"))

import joblib

# Save trained model
joblib.dump(model, "sentiment_model.pkl")

# Save TF-IDF vectorizer
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("Model and vectorizer saved successfully!")