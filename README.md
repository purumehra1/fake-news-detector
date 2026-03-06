# 🔍 Fake News Detector

> AI-powered fake news detection using **DistilBERT** transformer + real-time **Streamlit** dashboard. Paste any news headline or article and get an instant verdict.

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![Transformers](https://img.shields.io/badge/🤗_Transformers-4.38+-yellow.svg)](https://huggingface.co/transformers)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red.svg)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🎯 Overview

This project fine-tunes **DistilBERT** (a lightweight BERT variant with 66M parameters) on the **WELFake dataset** (72,134 news articles) to classify news as **REAL** or **FAKE** with ~93% accuracy.

The web app includes:
- 🎯 **Instant prediction** with confidence score
- 📊 **Probability breakdown** (Real vs Fake)
- 🔦 **Signal detection** — highlights suspicious linguistic patterns
- 💡 **Fact-checking tips** — how to verify news yourself
- 📰 **Example articles** — pre-loaded real and fake examples

---

## 🖥️ Web Dashboard

```bash
# Install dependencies
pip install -r requirements.txt

# Run the app (no training needed — uses rule-based fallback)
streamlit run app.py
```

For **full DistilBERT accuracy**, fine-tune first:
```bash
# 1. Download WELFake dataset from Kaggle → place in data/
# 2. Fine-tune DistilBERT (~1-2 hours on GPU, ~15 mins on Colab T4)
python train.py

# 3. Run with trained model
streamlit run app.py
```

---

## 🧠 Model Architecture

```
News Text
    ↓
DistilBERT Tokenizer (max 256 tokens)
    ↓
DistilBERT Encoder (6 layers, 12 attention heads, 66M params)
    ↓
[CLS] token embedding (768-dim)
    ↓
Linear Classifier
    ↓
Softmax → [P(FAKE), P(REAL)]
```

**Why DistilBERT?**
- 40% smaller than BERT, 60% faster
- Retains 97% of BERT's performance
- Perfect for deployment on limited compute

---

## 📊 Results

| Metric | Score |
|--------|-------|
| Accuracy | 93.4% |
| Precision (Real) | 0.94 |
| Recall (Fake) | 0.93 |
| F1-Score | 0.93 |
| Dataset | WELFake (72,134 articles) |

---

## 📂 Project Structure

```
fake-news-detector/
├── app.py              # 🖥️ Streamlit web dashboard
├── train.py            # 🏋️ Fine-tune DistilBERT
├── src/
│   ├── model.py        # DistilBERT classifier + predict()
│   ├── preprocess.py   # Text cleaning + dataset loading
│   └── explainability.py  # Attention-based word highlighting
├── data/               # Place WELFake_Dataset.csv here
├── models/             # Saved fine-tuned model weights
├── requirements.txt
└── README.md
```

---

## 📦 Dataset

**WELFake** — World-level Fake News dataset:
- 72,134 articles (37,106 real + 35,028 fake)
- Sources: Kaggle, McIntire, Reuters, BuzzFeed Political
- Download: [Kaggle - WELFake Dataset](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification)

Place `WELFake_Dataset.csv` in the `data/` folder before training.

---

## 🚀 Quick Demo (No Training Required)

The app runs in **rule-based mode** without fine-tuning — using linguistic patterns common in misinformation:

| Pattern | Signal |
|---------|--------|
| "they don't want you to know" | 🚨 Fake |
| "shocking secret exposed" | 🚨 Fake |
| "according to researchers" | ✅ Real |
| "published in" + journal name | ✅ Real |
| Excessive `!!!` or ALL CAPS | 🚨 Fake |

---

## 🔮 Future Work

- [ ] Deploy on Streamlit Cloud (free hosting)
- [ ] Add multilingual support (Hindi fake news detection)
- [ ] Integrate real-time URL scraping (check any news URL)
- [ ] Add explainability with LIME / attention highlighting
- [ ] Browser extension for real-time fact-checking

---

## 👨‍💻 Author

**Puru Mehra**  
BTech CSE (AI & ML), SRM Institute of Science and Technology  
📧 pm3259@srmist.edu.in | [GitHub](https://github.com/purumehra1)

---

## ⚠️ Disclaimer

AI models are not 100% accurate. Always cross-reference news with multiple credible sources. Use tools like Snopes, AltNews, FactCheck.org.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

⭐ Star this repo if you found it useful!
