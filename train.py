"""
Training Script
Fine-tune DistilBERT on the WELFake dataset.

Dataset: https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification
Download WELFake_Dataset.csv and place in data/ folder.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from src.model import train_model
from src.preprocess import clean_text


def main():
    print("📊 Loading WELFake dataset...")
    
    try:
        df = pd.read_csv("data/WELFake_Dataset.csv")
        df = df.dropna(subset=['title', 'label'])
        df['full_text'] = df.apply(
            lambda r: f"{clean_text(str(r['title']))} {clean_text(str(r.get('text', ''))[:300])}",
            axis=1
        )
    except FileNotFoundError:
        print("⚠️  WELFake_Dataset.csv not found in data/")
        print("   Download from: https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification")
        print("   Using demo dataset for illustration...")
        
        from src.preprocess import create_demo_dataset
        df = create_demo_dataset()
    
    # Split
    X_train, X_val, y_train, y_val = train_test_split(
        df['full_text'].tolist(),
        df['label'].tolist(),
        test_size=0.15,
        random_state=42,
        stratify=df['label']
    )
    
    print(f"Train: {len(X_train)} | Val: {len(X_val)}")
    
    # Train
    model, tokenizer = train_model(X_train, y_train, X_val, y_val)
    print("\n🎉 Model saved to models/distilbert_fakenews")
    print("   Run: streamlit run app.py")


if __name__ == "__main__":
    main()
