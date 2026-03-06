"""
Text Preprocessing Pipeline
Cleans and prepares news articles for DistilBERT classification.
"""

import re
import string
import pandas as pd
import numpy as np
from typing import List, Tuple


def clean_text(text: str) -> str:
    """
    Clean raw news text:
    - Lowercase
    - Remove URLs, HTML tags, special characters
    - Normalize whitespace
    """
    if not isinstance(text, str):
        return ""
    
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)     # Remove URLs
    text = re.sub(r'<.*?>', '', text)                         # Remove HTML tags
    text = re.sub(r'\[.*?\]', '', text)                       # Remove brackets
    text = re.sub(r'[%s]' % re.escape(string.punctuation), ' ', text)  # Punctuation → space
    text = re.sub(r'\d+', '', text)                           # Remove numbers
    text = re.sub(r'\s+', ' ', text).strip()                  # Normalize whitespace
    return text


def combine_title_body(title: str, body: str) -> str:
    """Combine article title and body with separator token."""
    title = clean_text(str(title))
    body = clean_text(str(body))
    if body:
        return f"{title} [SEP] {body[:512]}"  # Limit body length
    return title


def load_dataset(real_path: str, fake_path: str) -> pd.DataFrame:
    """
    Load and combine real/fake news datasets.
    Expected CSV columns: 'title', 'text' (or 'body')
    
    Uses WELFake or Kaggle Fake News dataset format.
    """
    real_df = pd.read_csv(real_path)
    fake_df = pd.read_csv(fake_path)
    
    real_df['label'] = 1  # Real = 1
    fake_df['label'] = 0  # Fake = 0
    
    df = pd.concat([real_df, fake_df], ignore_index=True)
    df = df.dropna(subset=['title'])
    
    # Standardize text column
    text_col = 'text' if 'text' in df.columns else 'body' if 'body' in df.columns else None
    if text_col:
        df['full_text'] = df.apply(lambda r: combine_title_body(r['title'], r[text_col]), axis=1)
    else:
        df['full_text'] = df['title'].apply(clean_text)
    
    df = df.shuffle(random_state=42).reset_index(drop=True) if hasattr(df, 'shuffle') else df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"✅ Dataset loaded: {len(df)} articles | Real: {real_df.shape[0]}, Fake: {fake_df.shape[0]}")
    return df


def create_demo_dataset() -> pd.DataFrame:
    """
    Create a small demo dataset for testing without downloading data.
    """
    data = {
        'full_text': [
            # Real news examples
            "Scientists discover new treatment for alzheimer disease showing promise in clinical trials",
            "federal reserve raises interest rates by basis points to combat inflation concerns",
            "nasa successfully launches artemis mission to orbit moon with crew of astronauts",
            "parliament passes budget with focus on infrastructure healthcare spending",
            "olympic committee announces host city for summer games following voting process",
            "new study published in nature finds link between diet and mental health outcomes",
            "stock markets close higher after positive employment data released by government",
            "supreme court issues ruling on privacy case involving tech company data collection",
            # Fake news examples
            "shocking secret they dont want you to know about vaccines and autism connection revealed",
            "billionaire elites planning global takeover through microchips in coffee cups exposed",
            "doctors hate this one weird trick that cures cancer overnight without chemotherapy",
            "government hiding alien bodies in area discovered by insider whistleblower leaked documents",
            "celebrities are secretly lizard people running the shadow government proof inside",
            "miracle cure discovered that big pharma doesnt want you to buy now banned everywhere",
            "shocking truth about elections rigged by deep state operatives revealed finally",
            "scientists admit the earth is flat and nasa has been lying to us for decades",
        ],
        'label': [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    }
    return pd.DataFrame(data)


if __name__ == "__main__":
    df = create_demo_dataset()
    print(df[['full_text', 'label']].head(5))
