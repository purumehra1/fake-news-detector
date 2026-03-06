"""
Explainability Module
Uses attention weights to highlight which words influenced the prediction.
"""

import torch
import numpy as np
from typing import List, Tuple


def get_attention_weights(text: str, model, tokenizer, max_length: int = 256) -> Tuple[List[str], List[float]]:
    """
    Extract attention weights from DistilBERT's last attention layer.
    Returns words with their importance scores.
    """
    model.eval()
    
    encoding = tokenizer(
        text,
        truncation=True,
        padding='max_length',
        max_length=max_length,
        return_tensors='pt',
        return_offsets_mapping=False
    )
    
    device = next(model.parameters()).device
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)
    
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True
        )
    
    # Get last layer attention, average across all heads
    # Shape: (num_heads, seq_len, seq_len)
    last_attention = outputs.attentions[-1][0]  # (num_heads, seq_len, seq_len)
    avg_attention = last_attention.mean(dim=0)   # (seq_len, seq_len)
    
    # CLS token attends to all other tokens — use as importance
    cls_attention = avg_attention[0].cpu().numpy()  # (seq_len,)
    
    # Map back to tokens (ignore [CLS], [SEP], [PAD])
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0].cpu().numpy())
    
    words = []
    scores = []
    current_word = ""
    current_score = 0
    
    for token, score in zip(tokens[1:], cls_attention[1:]):  # Skip [CLS]
        if token in ['[SEP]', '[PAD]']:
            break
        if token.startswith('##'):
            current_word += token[2:]
            current_score = max(current_score, score)
        else:
            if current_word:
                words.append(current_word)
                scores.append(float(current_score))
            current_word = token
            current_score = score
    
    if current_word:
        words.append(current_word)
        scores.append(float(current_score))
    
    # Normalize scores to 0-1
    if scores:
        max_s = max(scores)
        min_s = min(scores)
        if max_s > min_s:
            scores = [(s - min_s) / (max_s - min_s) for s in scores]
    
    return words, scores


def highlight_text_html(words: List[str], scores: List[float], is_fake: bool) -> str:
    """
    Generate HTML with color-highlighted words based on attention scores.
    Red tones for fake-leaning, green tones for real-leaning.
    """
    base_color = (239, 83, 80) if is_fake else (38, 166, 154)  # red : teal
    
    html_parts = []
    for word, score in zip(words, scores):
        if score > 0.3:
            alpha = min(score * 1.5, 0.9)
            r, g, b = base_color
            style = f"background-color: rgba({r},{g},{b},{alpha:.2f}); border-radius: 3px; padding: 1px 2px;"
            html_parts.append(f'<mark style="{style}">{word}</mark>')
        else:
            html_parts.append(word)
    
    return ' '.join(html_parts)
