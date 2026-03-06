"""
DistilBERT Fake News Classifier
Fine-tunes DistilBERT for binary classification (REAL=1, FAKE=0).
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm
import os


MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5
WARMUP_STEPS = 100
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class NewsDataset(Dataset):
    """PyTorch dataset for tokenized news articles."""
    
    def __init__(self, texts: list, labels: list, tokenizer, max_length: int = MAX_LENGTH):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding='max_length',
            max_length=max_length,
            return_tensors='pt'
        )
        self.labels = torch.tensor(labels, dtype=torch.long)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return {
            'input_ids': self.encodings['input_ids'][idx],
            'attention_mask': self.encodings['attention_mask'][idx],
            'labels': self.labels[idx]
        }


def load_model_and_tokenizer(model_path: str = None):
    """Load DistilBERT tokenizer and model (pretrained or fine-tuned)."""
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)
    
    if model_path and os.path.exists(model_path):
        model = DistilBertForSequenceClassification.from_pretrained(model_path)
        print(f"✅ Loaded fine-tuned model from {model_path}")
    else:
        model = DistilBertForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=2
        )
        print(f"📥 Loaded base DistilBERT ({MODEL_NAME})")
    
    model = model.to(DEVICE)
    return model, tokenizer


def train_model(
    train_texts: list, train_labels: list,
    val_texts: list, val_labels: list,
    save_path: str = "models/distilbert_fakenews"
):
    """Fine-tune DistilBERT on the fake news dataset."""
    
    print(f"\n🚀 Training on: {DEVICE}")
    print(f"   Model: {MODEL_NAME}")
    print(f"   Train size: {len(train_texts)} | Val size: {len(val_texts)}")
    print(f"   Epochs: {EPOCHS} | Batch size: {BATCH_SIZE} | LR: {LEARNING_RATE}")
    
    model, tokenizer = load_model_and_tokenizer()
    
    train_dataset = NewsDataset(train_texts, train_labels, tokenizer)
    val_dataset = NewsDataset(val_texts, val_labels, tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=WARMUP_STEPS, num_training_steps=total_steps
    )
    
    best_val_acc = 0
    
    for epoch in range(EPOCHS):
        # ── Training ──
        model.train()
        total_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]"):
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            total_loss += loss.item()
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        
        avg_train_loss = total_loss / len(train_loader)
        
        # ── Validation ──
        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(DEVICE)
                attention_mask = batch['attention_mask'].to(DEVICE)
                labels = batch['labels']
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
                val_preds.extend(preds)
                val_true.extend(labels.numpy())
        
        val_acc = accuracy_score(val_true, val_preds)
        print(f"\n  Epoch {epoch+1}: loss={avg_train_loss:.4f} | val_acc={val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs(save_path, exist_ok=True)
            model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)
            print(f"  💾 Best model saved ({val_acc:.4f})")
    
    print(f"\n✅ Training complete! Best validation accuracy: {best_val_acc:.4f}")
    return model, tokenizer


def predict(text: str, model, tokenizer) -> dict:
    """
    Predict whether a news article is REAL or FAKE.
    
    Returns:
        dict with keys: label, confidence, probabilities
    """
    model.eval()
    
    encoding = tokenizer(
        text,
        truncation=True,
        padding='max_length',
        max_length=MAX_LENGTH,
        return_tensors='pt'
    )
    
    input_ids = encoding['input_ids'].to(DEVICE)
    attention_mask = encoding['attention_mask'].to(DEVICE)
    
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
    
    label_idx = int(np.argmax(probs))
    label = "REAL ✅" if label_idx == 1 else "FAKE 🚨"
    confidence = float(probs[label_idx]) * 100
    
    return {
        'label': label,
        'is_real': label_idx == 1,
        'confidence': confidence,
        'prob_fake': float(probs[0]) * 100,
        'prob_real': float(probs[1]) * 100,
    }


if __name__ == "__main__":
    # Quick test
    model, tokenizer = load_model_and_tokenizer()
    result = predict("Scientists discover a new vaccine against malaria with 90% efficacy", model, tokenizer)
    print(result)
