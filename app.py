import streamlit as st
import joblib
import re
import pandas as pd
from collections import Counter

# ======================
# Load models & vectorizer
# ======================
sentiment_model = joblib.load("sentiment_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

# ======================
# Text cleaning
# ======================
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ======================
# Explainable AI: word contributions
# ======================
def explain_sentiment(text: str, model, vectorizer, top_k: int = 5):
    """
    Returns top positive and negative contributing words
    based on logistic regression weights.
    """
    clean = clean_text(text)
    words = clean.split()

    vocab = vectorizer.vocabulary_
    coef = model.coef_[0]  # shape: (n_features,)

    pos_words = []
    neg_words = []

    for w in words:
        if w in vocab:
            idx = vocab[w]
            weight = coef[idx]
            if weight > 0:
                pos_words.append((w, weight))
            elif weight < 0:
                neg_words.append((w, weight))

    # sort by absolute weight
    pos_words = sorted(pos_words, key=lambda x: -x[1])[:top_k]
    neg_words = sorted(neg_words, key=lambda x: x[1])[:top_k]  # more negative first

    return pos_words, neg_words

# ======================
# Simple Emotion Detection (rule-based)
# ======================
EMOTION_KEYWORDS = {
    "joy": ["happy", "great", "awesome", "love", "fantastic", "amazing", "good"],
    "anger": ["angry", "furious", "hate", "worst", "terrible", "rude"],
    "sadness": ["sad", "disappointed", "unhappy", "depressing", "bad"],
    "fear": ["scared", "afraid", "worried", "anxious", "unsafe"],
    "neutral": []
}

def detect_emotion(text: str) -> str:
    text = clean_text(text)
    words = text.split()
    counts = {emo: 0 for emo in EMOTION_KEYWORDS.keys()}

    for w in words:
        for emo, kw_list in EMOTION_KEYWORDS.items():
            if w in kw_list:
                counts[emo] += 1

    # pick emotion with max count
    best_emo = max(counts, key=counts.get)
    if counts[best_emo] == 0:
        return "neutral"
    return best_emo

# ======================
# Sentiment prediction helper
# ======================
def predict_sentiment(text: str, model, vectorizer):
    clean = clean_text(text)
    vec = vectorizer.transform([clean])
    proba = model.predict_proba(vec)[0]  # [neg, pos]
    pred = model.predict(vec)[0]
    sentiment = "Positive" if pred == 1 else "Negative"
    confidence = proba[1] if pred == 1 else proba[0]
    return sentiment, float(confidence)

# ======================
# Streamlit App
# ======================
st.set_page_config(page_title="Universal Sentiment Analyzer", page_icon="💬", layout="wide")

# Session state for history
if "history" not in st.session_state:
    st.session_state.history = []

st.title("💬 Universal AI Sentiment Analyzer")
st.write(
    "Analyze sentiment for **any text** – movies, banking complaints, product reviews, "
    "social media comments and more."
)

# Sidebar controls
st.sidebar.header("Settings")

domain = st.sidebar.selectbox(
    "Choose domain",
    ["General / Mixed", "Movie Reviews", "Banking Complaints", "Product Reviews", "Social Media Comments"]
)

task_type = st.sidebar.radio(
    "Task type",
    ["Single Text Analysis", "Bulk CSV Analysis"]
)

model_type = st.sidebar.selectbox(
    "Model type",
    ["Logistic Regression (TF-IDF)", "Deep Model (placeholder)"]
)

analysis_mode = st.sidebar.selectbox(
    "Analysis",
    ["Sentiment (Positive/Negative)", "Emotion Detection"]
)

show_explanation = st.sidebar.checkbox("Show word-level explanation (for sentiment)", value=True)
show_history = st.sidebar.checkbox("Show previous analyses", value=True)

st.sidebar.markdown("---")
st.sidebar.markdown("Made with ❤️ using Python, ML, and Streamlit")

# ======================
# SINGLE TEXT ANALYSIS
# ======================
if task_type == "Single Text Analysis":
    st.subheader("🔍 Single Text Analysis")

    st.caption(f"Domain selected: **{domain}**")
    user_text = st.text_area("Enter your text here:", height=180)

    if st.button("Analyze"):
        if user_text.strip() == "":
            st.warning("Please enter some text.")
        else:
            # Deep model placeholder
            if model_type != "Logistic Regression (TF-IDF)":
                st.info("Deep model option is a placeholder. "
                        "Currently using Logistic Regression under the hood. "
                        "You can later plug in an LSTM/BERT model here.")
            
            if analysis_mode == "Sentiment (Positive/Negative)":
                sentiment, confidence = predict_sentiment(user_text, sentiment_model, tfidf)
                st.markdown(f"### Result: {'💚' if sentiment=='Positive' else '❤️'} **{sentiment}**")
                st.write(f"Confidence: **{confidence*100:.2f}%**")

                if show_explanation:
                    pos_words, neg_words = explain_sentiment(user_text, sentiment_model, tfidf)
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("**Top Positive Words:**")
                        if pos_words:
                            for w, wt in pos_words:
                                st.write(f"✅ `{w}`  (weight: {wt:.3f})")
                        else:
                            st.write("None detected.")
                    with col2:
                        st.markdown("**Top Negative Words:**")
                        if neg_words:
                            for w, wt in neg_words:
                                st.write(f"❌ `{w}`  (weight: {wt:.3f})")
                        else:
                            st.write("None detected.")
            else:
                # Emotion detection
                emo = detect_emotion(user_text)
                emoji_map = {
                    "joy": "😄",
                    "anger": "😡",
                    "sadness": "😢",
                    "fear": "😨",
                    "neutral": "😐"
                }
                st.markdown(f"### Emotion: {emoji_map.get(emo, '🙂')} **{emo.capitalize()}**")
            
            # save to history
            st.session_state.history.append(
                {"text": user_text, "domain": domain, "mode": analysis_mode}
            )

# ======================
# BULK CSV ANALYSIS
# ======================
else:
    st.subheader("📁 Bulk CSV Analysis")

    st.write("Upload a CSV file with a column named **`text`** containing the reviews/comments.")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

        if "text" not in df.columns:
            st.error("CSV must contain a column named `text`.")
        else:
            st.write("Preview of data:")
            st.dataframe(df.head())

            if st.button("Run Bulk Analysis"):
                texts = df["text"].astype(str).tolist()

                if analysis_mode == "Sentiment (Positive/Negative)":
                    results = []
                    sentiments = []
                    for t in texts:
                        s, conf = predict_sentiment(t, sentiment_model, tfidf)
                        results.append({"text": t, "sentiment": s, "confidence": conf})
                        sentiments.append(s)

                    res_df = pd.DataFrame(results)
                    st.subheader("Results")
                    st.dataframe(res_df.head(20))

                    # Dashboard charts
                    st.subheader("📊 Sentiment Distribution")
                    counts = Counter(sentiments)
                    chart_df = pd.DataFrame(
                        {"Sentiment": list(counts.keys()), "Count": list(counts.values())}
                    )
                    chart_df = chart_df.set_index("Sentiment")
                    st.bar_chart(chart_df)

                    # Add to history: just store summary
                    st.session_state.history.append(
                        {"text": f"[Bulk CSV] {len(texts)} rows", "domain": domain, "mode": analysis_mode}
                    )

                    # Downloadable CSV
                    csv_out = res_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Download results as CSV",
                        data=csv_out,
                        file_name="sentiment_results.csv",
                        mime="text/csv"
                    )

                else:
                    # Emotion mode in bulk
                    emos = []
                    for t in texts:
                        emos.append(detect_emotion(t))

                    emo_df = pd.DataFrame({"text": texts, "emotion": emos})
                    st.subheader("Results")
                    st.dataframe(emo_df.head(20))

                    counts = Counter(emos)
                    chart_df = pd.DataFrame(
                        {"Emotion": list(counts.keys()), "Count": list(counts.values())}
                    )
                    chart_df = chart_df.set_index("Emotion")
                    st.bar_chart(chart_df)

                    st.session_state.history.append(
                        {"text": f"[Bulk CSV] {len(texts)} rows", "domain": domain, "mode": analysis_mode}
                    )

# ======================
# HISTORY
# ======================
if show_history and st.session_state.history:
    st.markdown("---")
    st.subheader("🕒 Analysis History (this session)")
    for item in reversed(st.session_state.history[-10:]):
        st.write(f"- **Domain:** {item['domain']} | **Mode:** {item['mode']} | **Text:** {item['text'][:80]}...")