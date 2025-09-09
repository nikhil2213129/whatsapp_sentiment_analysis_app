# WhatsApp Chat Sentiment Analysis

This project provides a full-featured framework for **sentiment analysis on WhatsApp chat conversations**. It uses NLP preprocessing, VADER lexicon-based sentiment labeling, a deep learning LSTM model for sentiment classification (positive, negative, neutral), and interactive visualizations via a **Streamlit** web app. Special attention is given to **multilingual chats, specifically Hinglish**, through custom data cleaning and stopword removal.

## Features

- **Preprocessing**: Text cleaning, tokenization, and advanced stopword removal for English and Hinglish.
- **Sentiment Labeling**: Leverages VADER lexicon for initial sentiment tagging.
- **Deep Learning Model**: LSTM-based classifier for refined sentiment prediction.
- **Visualization**: Distribution bar graphs, line graphs, and word cloud generation with Matplotlib and Seaborn.
- **Interactive App**: Upload WhatsApp chat files, view analytics, and predict sentiments on custom messages via Streamlit.

## Requirements

- Python 3.8+
- Libraries:
  - `streamlit`
  - `pandas`
  - `numpy`
  - `nltk`
  - `vaderSentiment`
  - `sklearn`
  - `tensorflow`
  - `matplotlib`
  - `seaborn`
  - `wordcloud`

Install dependencies with:

```shell
pip install streamlit pandas numpy nltk vaderSentiment sklearn tensorflow matplotlib seaborn wordcloud
```

## Setup

1. **Clone the repository**:

    ```shell
    git clone https://github.com/yourusername/whatsapp-sentiment-analysis.git
    cd whatsapp-sentiment-analysis
    ```

2. **Run the app**:

    ```shell
    streamlit run whatsapp_sentiment_analysis_app.py
    ```

3. **Download NLTK data (first run will prompt)**:

    - The app auto-downloads required corpora (`stopwords`, `punkt`). If manual install required:

      ```python
      import nltk
      nltk.download('stopwords')
      nltk.download('punkt')
      ```

## Usage

- **Upload**: Export your WhatsApp chat file (`.txt`) and upload it in the app.
- **Explore**: View sentiment distribution, word cloud, and sentiment trends over time.
- **Test**: Enter any WhatsApp message to get its predicted sentiment.

## Model

- **VADER Analysis** provides initial sentiment tags.
- **LSTM Model** refines classification, achieving up to **97.89% accuracy** on clean datasets.
- Retraining is possible by increasing model epochs or adjusting parameters for better results.

## Hinglish Support

- Custom stopword list included for common Hinglish words.
- Easily extend by editing the `hinglish_stopwords` list in the code.

## File Format

- App expects **WhatsApp exported text** files (chat history).
- Remove any personal information before uploading for privacy.
