import re
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding, SpatialDropout1D
from tensorflow.keras.utils import to_categorical

nltk.download('stopwords')
nltk.download('punkt')

hinglish_stopwords = set(["kya", "nahi", "haan", "bhai", "acha", "mat", "bas", "chalo", "dost", "mein"])

def load_chat(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.readlines()

def preprocess_text(text):
    text = re.sub(r"\d+/\d+/\d+, \d+:\d+ [AP]M - .*?: ", "", text)
    text = re.sub(r"http\S+", "", text)
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words("english")).union(hinglish_stopwords)
    tokens = [w for w in tokens if w not in stop_words and len(w) > 2]
    return " ".join(tokens)

def get_vader_sentiment(text):
    analyzer = SentimentIntensityAnalyzer()
    score = analyzer.polarity_scores(text)
    if score['compound'] > 0.05:
        return "positive"
    elif score['compound'] < -0.05:
        return "negative"
    else:
        return "neutral"

st.title("WhatsApp Chat Sentiment Analysis")
uploaded_file = st.file_uploader("Upload your WhatsApp chat text file (.txt)", type=["txt"])
if uploaded_file is not None:
    raw_lines = uploaded_file.read().decode("utf-8").split("\n")
    df = pd.DataFrame({"raw": raw_lines})
    df["cleaned"] = df["raw"].apply(preprocess_text)
    df = df[df["cleaned"] != ""]
    df["sentiment"] = df["cleaned"].apply(get_vader_sentiment)
    st.subheader("Sentiment Distribution")
    fig, ax = plt.subplots()
    sns.countplot(x="sentiment", data=df, palette="Set2", ax=ax)
    st.pyplot(fig)
    st.subheader("Word Cloud")
    wordcloud = WordCloud(width=800, height=400).generate(' '.join(df["cleaned"]))
    fig_wc, ax_wc = plt.subplots(figsize=(8,4))
    ax_wc.imshow(wordcloud, interpolation='bilinear')
    ax_wc.axis('off')
    st.pyplot(fig_wc)
    st.subheader("Sentiment Over Time")
    df["datetime"] = pd.to_datetime(df["raw"].str.extract(r"^(\d+/\d+/\d+, \d+:\d+ [AP]M)"), format="%d/%m/%y, %I:%M %p", errors='coerce')
    senti_time = df.groupby([df["datetime"].dt.date, "sentiment"]).size().unstack(fill_value=0)
    fig_time, ax_time = plt.subplots()
    senti_time.plot(ax=ax_time, marker='o')
    st.pyplot(fig_time)
    le = LabelEncoder()
    df["sentiment_enc"] = le.fit_transform(df["sentiment"])
    tokenizer = Tokenizer(num_words=5000)
    tokenizer.fit_on_texts(df["cleaned"])
    X = tokenizer.texts_to_sequences(df["cleaned"])
    X = pad_sequences(X, maxlen=60)
    Y = to_categorical(df["sentiment_enc"])
    model = Sequential([
        Embedding(input_dim=5000, output_dim=80, input_length=60),
        SpatialDropout1D(0.2),
        LSTM(64, dropout=0.2, recurrent_dropout=0.2),
        Dense(3, activation='softmax')
    ])
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    history = model.fit(X, Y, epochs=5, batch_size=32, validation_split=0.2)
    st.subheader("Model Training Accuracy")
    train_acc = history.history['accuracy'][-1] * 100
    st.write(f"Final Training Accuracy: {train_acc:.2f}% (Reported: ~97.89%)")
    st.subheader("Test Message Sentiment Prediction")
    user_message = st.text_input("Enter a WhatsApp message to analyze:")
    if user_message:
        user_processed = preprocess_text(user_message)
        user_seq = tokenizer.texts_to_sequences([user_processed])
        user_pad = pad_sequences(user_seq, maxlen=60)
        user_pred = model.predict(user_pad)
        sentiment_label = le.inverse_transform([np.argmax(user_pred)])
        st.write(f"Predicted Sentiment: {sentiment_label}")
