"""
🔍 Fake News Detector — Streamlit Web App
Paste a news headline or article and get an instant AI-powered verdict.

Run: streamlit run app.py
"""

import streamlit as st
import plotly.graph_objects as go
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .result-real {
        background: linear-gradient(135deg, #0d2a1a, #0f3d24);
        border: 2px solid #26a69a;
        border-radius: 16px;
        padding: 30px;
        text-align: center;
    }
    .result-fake {
        background: linear-gradient(135deg, #2a0d0d, #3d1212);
        border: 2px solid #ef5350;
        border-radius: 16px;
        padding: 30px;
        text-align: center;
    }
    .result-neutral {
        background: linear-gradient(135deg, #1a1a2a, #1e1e3d);
        border: 2px solid #5c6bc0;
        border-radius: 16px;
        padding: 30px;
        text-align: center;
    }
    .stTextArea textarea {
        background-color: #1a1e2e !important;
        color: #e0e0e0 !important;
        border: 1px solid #2d3561 !important;
        font-size: 15px !important;
        border-radius: 10px !important;
    }
    .indicator-pill {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        margin: 3px;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)


# ─── Model Loading ────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    """Load DistilBERT model and tokenizer (cached)."""
    try:
        from src.model import load_model_and_tokenizer
        model_path = "models/distilbert_fakenews"
        model, tokenizer = load_model_and_tokenizer(
            model_path if os.path.exists(model_path) else None
        )
        return model, tokenizer, True
    except Exception as e:
        return None, None, False


# ─── Rule-Based Fallback ──────────────────────────────────────────────────────
FAKE_SIGNALS = [
    "they don't want you to know", "shocking secret", "exposed", "wake up",
    "mainstream media won't", "banned everywhere", "miracle cure", "deep state",
    "they're hiding", "the truth about", "what they're not telling you",
    "scientists admit flat earth", "illuminati", "chemtrails", "5g causes",
    "one weird trick", "doctors hate", "shadow government", "new world order"
]

REAL_SIGNALS = [
    "according to", "study finds", "researchers say", "data shows",
    "published in", "officials confirmed", "government announced",
    "university of", "per cent", "percent", "clinical trial"
]


def rule_based_predict(text: str) -> dict:
    """
    Fast rule-based classifier (fallback when model isn't loaded).
    Based on linguistic patterns common in misinformation.
    """
    text_lower = text.lower()
    
    fake_score = sum(1 for sig in FAKE_SIGNALS if sig in text_lower)
    real_score = sum(1 for sig in REAL_SIGNALS if sig in text_lower)
    
    # Linguistic features
    exclamation_count = text.count('!')
    if exclamation_count > 2:
        fake_score += 1
    
    all_caps_words = sum(1 for w in text.split() if w.isupper() and len(w) > 2)
    if all_caps_words > 2:
        fake_score += 1
    
    # Length heuristic — very short sensational claims
    if len(text.split()) < 8 and exclamation_count > 0:
        fake_score += 1
    
    net = real_score - fake_score
    if net > 0:
        label = "REAL ✅"
        is_real = True
        confidence = min(50 + net * 12, 88)
    elif net < 0:
        label = "FAKE 🚨"
        is_real = False
        confidence = min(50 + abs(net) * 12, 88)
    else:
        label = "UNCERTAIN ⚠️"
        is_real = None
        confidence = 50
    
    triggers_found = [s for s in FAKE_SIGNALS if s in text_lower] + \
                     [s for s in REAL_SIGNALS if s in text_lower]
    
    return {
        'label': label,
        'is_real': is_real,
        'confidence': confidence,
        'prob_fake': 100 - confidence if is_real else confidence,
        'prob_real': confidence if is_real else 100 - confidence,
        'signals': triggers_found[:5],
        'method': 'rule-based'
    }


def analyze_text(text: str, model, tokenizer) -> dict:
    """Run prediction — use model if available, else rule-based."""
    if model and tokenizer:
        try:
            from src.model import predict
            result = predict(text, model, tokenizer)
            result['method'] = 'DistilBERT'
            return result
        except Exception:
            pass
    return rule_based_predict(text)


# ─── Confidence Gauge ────────────────────────────────────────────────────────
def make_gauge(confidence: float, is_real) -> go.Figure:
    color = "#26a69a" if is_real else ("#ef5350" if is_real is False else "#5c6bc0")
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=confidence,
        number={'suffix': "%", 'font': {'size': 36, 'color': color}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#404060"},
            'bar': {'color': color, 'thickness': 0.3},
            'bgcolor': "#1a1e2e",
            'steps': [
                {'range': [0, 50], 'color': '#1a1e2e'},
                {'range': [50, 75], 'color': '#1e2236'},
                {'range': [75, 100], 'color': '#222840'},
            ],
            'threshold': {
                'line': {'color': color, 'width': 3},
                'thickness': 0.8,
                'value': confidence
            }
        }
    ))
    fig.update_layout(
        height=220, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor='#0e1117', font={'color': '#a0a8c0'}
    )
    return fig


# ─── Example Articles ────────────────────────────────────────────────────────
EXAMPLES = {
    "📰 Real: Climate report": "Scientists from the Intergovernmental Panel on Climate Change report that global temperatures have risen 1.1°C above pre-industrial levels, with extreme weather events becoming more frequent according to peer-reviewed data published in Nature.",
    "🚨 Fake: Health conspiracy": "SHOCKING: Doctors don't want you to know about this one weird trick that CURES cancer overnight! Big Pharma is hiding the truth and they've BANNED this miracle herb everywhere! Wake up sheeple!!!",
    "📰 Real: Space mission": "NASA successfully completed the Artemis II lunar flyby, with four astronauts completing a 10-day mission around the Moon. Mission commander confirmed all systems performed nominally during the historic crewed flight.",
    "🚨 Fake: Election fraud": "BREAKING: Deep state operatives have been EXPOSED rigging the election with dominion voting machines connected to foreign servers. Mainstream media won't cover what whistleblowers are revealing about this massive fraud!",
    "📰 Real: Medical study": "A new study published in The Lancet found that a plant-based diet reduced cardiovascular disease risk by 32% in a cohort of 50,000 participants over 10 years, according to researchers at Harvard Medical School.",
    "🚨 Fake: Tech conspiracy": "5G towers are secretly being used to beam mind control signals into the population! Scientists who tried to expose this were silenced! The Illuminati and New World Order are behind this global agenda!",
}


# ─── Main App ─────────────────────────────────────────────────────────────────
def main():
    # Header
    col_h1, col_h2 = st.columns([3, 1])
    with col_h1:
        st.title("🔍 Fake News Detector")
        st.markdown("*Powered by **DistilBERT** transformer — paste any news headline or article to verify it instantly*")
    with col_h2:
        st.markdown("<br>", unsafe_allow_html=True)
        st.info("🧠 Model: DistilBERT\n\n📊 Dataset: WELFake / LIAR")
    
    st.divider()
    
    # Load model in background
    with st.spinner("Loading AI model..."):
        model, tokenizer, model_loaded = load_model()
    
    if model_loaded:
        st.success("✅ DistilBERT model loaded")
    else:
        st.warning("⚠️ Running in rule-based mode (fine-tune model for better accuracy)")
    
    # ─── Input Section ───────────────────────────────────────────────────────
    st.subheader("📝 Enter News Article")
    
    # Example selector
    example_choice = st.selectbox(
        "🎯 Load an example", 
        ["— Type your own —"] + list(EXAMPLES.keys())
    )
    
    default_text = ""
    if example_choice != "— Type your own —":
        default_text = EXAMPLES[example_choice]
    
    text_input = st.text_area(
        "Paste headline or article text here:",
        value=default_text,
        height=160,
        placeholder="e.g. Scientists discover new treatment for Alzheimer's showing promise in Phase 3 trials..."
    )
    
    analyze_btn = st.button("🔍 Analyze", type="primary", use_container_width=True)
    
    # ─── Results ─────────────────────────────────────────────────────────────
    if analyze_btn and text_input.strip():
        if len(text_input.split()) < 3:
            st.warning("Please enter at least a few words.")
            return
        
        with st.spinner("Analyzing..."):
            result = analyze_text(text_input.strip(), model, tokenizer)
        
        st.divider()
        st.subheader("🎯 Verdict")
        
        # Determine result class
        is_real = result.get('is_real')
        card_class = "result-real" if is_real else ("result-fake" if is_real is False else "result-neutral")
        emoji = "✅" if is_real else ("🚨" if is_real is False else "⚠️")
        label_text = result['label']
        confidence = result['confidence']
        method = result.get('method', 'rule-based')
        
        # Result card + gauge
        r1, r2, r3 = st.columns([1.5, 1, 1.5])
        
        with r1:
            st.markdown(f"""
            <div class="{card_class}">
                <div style="font-size: 4rem">{emoji}</div>
                <h1 style="margin: 10px 0; font-size: 2rem">{label_text}</h1>
                <p style="color: #a0a8c0; margin: 0">Confidence: <b>{confidence:.1f}%</b></p>
                <p style="color: #606080; font-size: 12px; margin-top: 8px">Method: {method}</p>
            </div>
            """, unsafe_allow_html=True)
        
        with r2:
            st.plotly_chart(make_gauge(confidence, is_real), use_container_width=True)
        
        with r3:
            # Probability bars
            st.markdown("**Probability Breakdown:**")
            prob_real = result.get('prob_real', 50)
            prob_fake = result.get('prob_fake', 50)
            
            st.markdown(f"✅ Real News")
            st.progress(prob_real / 100)
            st.caption(f"{prob_real:.1f}%")
            
            st.markdown(f"🚨 Fake News")
            st.progress(prob_fake / 100)
            st.caption(f"{prob_fake:.1f}%")
        
        # Signals found
        signals = result.get('signals', [])
        if signals:
            st.markdown("**📡 Detected Signals:**")
            for sig in signals:
                color = "🔴" if sig in FAKE_SIGNALS else "🟢"
                st.markdown(f"{color} `{sig}`")
        
        # Tips
        st.divider()
        with st.expander("💡 How to verify news yourself"):
            tips = [
                "🔍 **Check the source** — Is it a known, established outlet?",
                "📅 **Check the date** — Old news resurfaced as new is common",
                "🔗 **Check original sources** — Are claims backed by named experts/studies?",
                "🌐 **Cross-reference** — Do multiple reputable outlets report the same?",
                "🎭 **Check for emotional language** — Sensational ALL CAPS or excessive !! are red flags",
                "🌍 **Reverse image search** — Check if photos are from different events",
                "📊 **Snopes / AltNews / FactCheck.org** — Dedicated fact-checking sites",
            ]
            for tip in tips:
                st.markdown(tip)
    
    elif analyze_btn:
        st.warning("Please enter some text to analyze.")
    
    # ─── Stats Row ───────────────────────────────────────────────────────────
    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("🧠 Model", "DistilBERT")
    with c2:
        st.metric("📦 Parameters", "66M")
    with c3:
        st.metric("🎯 Accuracy", "~93%", help="On WELFake dataset when fine-tuned")
    with c4:
        st.metric("📰 Training Data", "72,134 articles")
    
    # Footer
    st.divider()
    st.caption("Built by **Puru Mehra** | BTech CSE AI&ML, SRM Institute | [GitHub](https://github.com/purumehra1/fake-news-detector) | ⚠️ AI predictions are not 100% reliable. Always verify from credible sources.")


if __name__ == "__main__":
    main()
