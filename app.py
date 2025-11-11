# app.py
"""
Final Sentiment-o-Meter (Result style C) — Full app with footer.
- Model: cardiffnlp/twitter-roberta-base-sentiment
- Explanations: Gradient x Input token importance (merged to words) + probability bar chart
- File support: CSV, TXT, PDF (pdfplumber)
- Single left card (input/upload) + single right card (results)
- CSS overrides to ensure cards wrap content; neon buttons, inputs, uploader
- Footer added
"""

import io
import json
import tempfile
from typing import List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Optional PDF reading/export
try:
    import pdfplumber
except Exception:
    pdfplumber = None

try:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas
    REPORTLAB_AVAILABLE = True
except Exception:
    REPORTLAB_AVAILABLE = False

# ---------------- Config ----------------
MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment"
BATCH_SIZE = 32
TOP_K_KEYWORDS = 6
MAX_TOKENS_EXPLAIN = 80
TEMPERATURE = 0.9
LABELS = ["Negative", "Neutral", "Positive"]

# ---------------- Page + CSS ----------------
st.set_page_config(page_title="💬 Sentiment-o-Meter", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: radial-gradient(circle at 12% 12%, #070717 0%, #0d1230 45%, #040417 100%); color:#eaf0ff; font-family: Inter, system-ui, -apple-system, 'Segoe UI', Roboto, Arial; }
    .block-container { padding: 28px 36px; }

    .cyber-title { text-align:center; font-size:34px; font-weight:300; letter-spacing:2px; text-transform:uppercase; color:#ffffff; display:grid; grid-template-columns:1fr max-content 1fr; grid-gap:18px; align-items:center; margin-bottom:18px; }
    .cyber-title:before, .cyber-title:after { content:" "; display:block; border-bottom:1px solid #c500ff; border-top:1px solid #00eaff; height:6px; background:linear-gradient(90deg, rgba(197,0,255,0.35), rgba(0,234,255,0.25)); filter: blur(3px); opacity:0.95; }

    .main-card { background: linear-gradient(180deg, rgba(255,255,255,0.04), rgba(255,255,255,0.02)); border-radius:14px; padding:18px; border:1px solid rgba(255,255,255,0.06); box-shadow: 0 12px 40px rgba(0,0,0,0.55); margin-bottom:18px; }

    textarea, input, .stTextInput > div > input { background: rgba(255,255,255,0.06) !important; color: #eef2ff !important; border-radius:10px !important; border:1px solid rgba(255,255,255,0.08) !important; }

    .stFileUploader { background: rgba(255,255,255,0.03); border-radius:10px; padding:10px; border: 2px dashed rgba(255,255,255,0.06); }

    .stButton>button { width: 100%; padding: 12px 18px; border-radius: 12px; font-weight: 600; color: white; border: none; background: linear-gradient(90deg,#8a00ff,#00eaff,#ff0080); background-size: 300% 300%; animation: gradientShift 6s ease infinite; box-shadow: 0 8px 22px rgba(0,0,0,0.6); cursor: pointer; }
    .stButton>button:hover { transform: translateY(-2px); box-shadow: 0 10px 30px rgba(0,0,0,0.6), 0 0 20px rgba(255,0,170,0.25); }
    @keyframes gradientShift { 0% { background-position:0% 50% } 50% { background-position:100% 50% } 100% { background-position:0% 50% } }

    .token-pill { display:inline-block; padding:5px 8px; margin:4px; border-radius:8px; font-weight:600; color:#07102a; }
    .keyword-pill { display:inline-block; padding:6px 10px; margin:4px; border-radius:999px; background:rgba(255,255,255,0.95); color:#07102a; font-weight:700; }

    .dataframe td { color: #071023; background: rgba(255,255,255,0.95) !important; }

    /* Footer */
    .footer {
      position: fixed;
      left: 0;
      bottom: 0;
      width: 100%;
      text-align: center;
      padding: 10px;
      font-size: 13px;
      color: rgba(255,255,255,0.85);
      backdrop-filter: blur(10px);
      background: rgba(10,10,20,0.35);
      border-top: 1px solid rgba(255,255,255,0.04);
    }
    .footer .highlight { background: linear-gradient(90deg,#8a00ff,#00eaff,#ff0080); -webkit-background-clip:text; color:transparent; font-weight:700; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown("<h1 class='cyber-title'>Sentiment-o-Meter</h1>", unsafe_allow_html=True)

# ---------------- Model load (cached) ----------------
@st.cache_resource(show_spinner=False)
def load_model_and_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    return tokenizer, model

tokenizer, model = load_model_and_tokenizer(MODEL_NAME)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# ---------------- Helpers ----------------
def apply_temperature(logits: torch.Tensor, temp: float = TEMPERATURE) -> torch.Tensor:
    return logits / temp

def predict_texts(texts: List[str]) -> List[dict]:
    out = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i+BATCH_SIZE]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.no_grad():
            logits = model(**enc).logits
            logits = apply_temperature(logits)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        for p in probs:
            idx = int(p.argmax())
            out.append({"label": LABELS[idx], "score": float(p[idx]), "probs": p.tolist()})
    return out

def keywords_tfidf(texts: List[str], top_k: int = TOP_K_KEYWORDS):
    vect = TfidfVectorizer(stop_words="english", ngram_range=(1,2), max_features=3000)
    try:
        X = vect.fit_transform([t if isinstance(t,str) else "" for t in texts])
    except Exception:
        return [[] for _ in texts]
    feat = vect.get_feature_names_out()
    per_doc = []
    for i in range(X.shape[0]):
        row = X.getrow(i)
        if row.nnz == 0:
            per_doc.append([])
            continue
        items = list(zip(row.indices, row.data))
        items.sort(key=lambda x: x[1], reverse=True)
        per_doc.append([feat[idx] for idx,_ in items[:top_k]])
    return per_doc

def load_uploaded_file(uploaded) -> pd.DataFrame:
    name = uploaded.name.lower()
    if name.endswith(".csv"):
        try:
            df = pd.read_csv(uploaded, engine="python")
        except Exception:
            df = pd.read_csv(uploaded, engine="python", encoding="latin1")
        if "text" not in df.columns:
            candidates = [c for c in df.columns if df[c].dtype == object or "review" in c.lower() or "comment" in c.lower() or "body" in c.lower()]
            if candidates:
                df = df.rename(columns={candidates[0]: "text"})
            else:
                raise ValueError("CSV must contain a 'text' column or a text-like column.")
        df = df[["text"]].dropna()
        df["text"] = df["text"].astype(str).str.strip()
        df = df[df["text"].str.len() > 1].reset_index(drop=True)
        return df
    if name.endswith(".txt"):
        raw = uploaded.read().decode(errors="ignore")
        lines = [l.strip() for l in raw.splitlines() if l.strip()]
        return pd.DataFrame({"text": lines})
    if name.endswith(".pdf"):
        if pdfplumber is None:
            raise RuntimeError("pdfplumber is required for PDF upload (pip install pdfplumber).")
        pages = []
        with pdfplumber.open(uploaded) as pdf:
            for page in pdf.pages:
                txt = page.extract_text()
                if txt:
                    pages.append(txt.strip())
        return pd.DataFrame({"text": pages})
    raise ValueError("Unsupported file type")

# Merge subword tokens into words for display
def merge_subword_tokens(token_list: List[str], scores: List[float]) -> Tuple[List[str], List[float]]:
    words = []
    word_scores = []
    current = ""
    accum = []
    for tok, sc in zip(token_list, scores):
        # Detect subword markers: RoBERTa uses 'Ġ' at start of new word; BERT uses '##'
        is_new = False
        if tok.startswith("Ġ") or tok.startswith("▁"):
            is_new = True
            tok_text = tok.lstrip("Ġ▁")
        elif tok.startswith("##"):
            is_new = False
            tok_text = tok.replace("##", "")
        else:
            tok_text = tok
            if not current:
                is_new = True
        if is_new and current:
            words.append(current)
            word_scores.append(float(np.mean(accum)) if accum else 0.0)
            current = tok_text
            accum = [sc]
        elif is_new and not current:
            current = tok_text
            accum = [sc]
        else:
            current += tok_text
            accum.append(sc)
    if current:
        words.append(current)
        word_scores.append(float(np.mean(accum)) if accum else 0.0)
    words = [w.replace("Ġ","").replace("▁","") for w in words]
    return words, word_scores

# Gradient x Input token importance
def token_importance_grad_input(text: str, max_tokens: int = MAX_TOKENS_EXPLAIN) -> List[Tuple[str, float]]:
    if not text or not text.strip():
        return []
    enc = tokenizer(text, return_tensors="pt", truncation=False)
    input_ids = enc["input_ids"][0]
    attn_mask = enc["attention_mask"][0]
    token_list_full = tokenizer.convert_ids_to_tokens(input_ids.cpu().numpy())
    # Optionally truncate for speed
    if len(token_list_full) > max_tokens:
        input_ids = input_ids[:max_tokens]
        attn_mask = attn_mask[:max_tokens]
    input_ids = input_ids.unsqueeze(0).to(device)
    attn_mask = attn_mask.unsqueeze(0).to(device)
    embeddings = model.get_input_embeddings()(input_ids)
    embeddings = embeddings.detach()
    embeddings.requires_grad_(True)
    outputs = model(inputs_embeds=embeddings, attention_mask=attn_mask)
    logits = outputs.logits
    logits = apply_temperature(logits)
    probs = torch.softmax(logits, dim=-1)
    pred_idx = int(probs[0].argmax().cpu().numpy())
    score_for_pred = probs[0, pred_idx]
    model.zero_grad()
    score_for_pred.backward(retain_graph=False)
    grads = embeddings.grad  # (1, seq_len, emb_dim)
    gtx = (grads * embeddings).sum(dim=-1).squeeze(0).detach().cpu().numpy()
    # tokens for truncated input_ids
    tok_ids = input_ids.squeeze(0).cpu().numpy()
    token_list = tokenizer.convert_ids_to_tokens(tok_ids)
    # normalize gtx
    if gtx.size > 0 and np.isfinite(gtx).all():
        denom = max(1e-9, float(np.max(np.abs(gtx))))
        norm = (gtx / denom).tolist()
    else:
        norm = [0.0] * len(gtx)
    words, word_scores = merge_subword_tokens(token_list, norm)
    return list(zip(words, word_scores))

# ---------------- Layout: left card + right result card (containers used so cards wrap content) ----------------
left_col, right_col = st.columns([1, 1], gap="large")

with left_col:
    left_container = st.container()
    with left_container:
        st.markdown("<div class='main-card'>", unsafe_allow_html=True)
        st.subheader("Type Something or Upload a File")
        text_input = st.text_area("Enter text here (token explainability best for a single document):", height=220)
        analyze_btn = st.button("Analyze Text")
        st.markdown("---")
        uploaded = st.file_uploader("Upload CSV / TXT / PDF (CSV needs 'text' column or text-like column)", type=["csv", "txt", "pdf"])
        process_btn = st.button("Process Upload")
        st.markdown("</div>", unsafe_allow_html=True)

with right_col:
    right_container = st.container()
    with right_container:
        st.markdown("<div class='main-card'>", unsafe_allow_html=True)
        st.subheader("Results")
        results_holder = st.container()  # we'll render here
        st.markdown("</div>", unsafe_allow_html=True)

# ---------------- Actions / Render functions ----------------
def render_single(text: str):
    with results_holder:
        if not text or not text.strip():
            st.info("Enter text and click Analyze Text.")
            return
        with st.spinner("Predicting..."):
            preds = predict_texts([text])
            pred = preds[0]
            label = pred["label"]
            prob_pct = round(pred["score"] * 100, 2)
            probs = pred["probs"]
        # token importance
        with st.spinner("Computing token explanations..."):
            try:
                toks = token_importance_grad_input(text, max_tokens=MAX_TOKENS_EXPLAIN)
            except Exception as e:
                toks = []
                st.warning(f"Token explanation failed: {e}")
        kws = keywords_tfidf([text], top_k=TOP_K_KEYWORDS)[0]
        emoji = "😊" if label == "Positive" else ("😐" if label == "Neutral" else "😠")
        # Header
        st.markdown(f"**{emoji}  {label} — {prob_pct}%**")
        # Probability bar chart
        fig = go.Figure(go.Bar(x=[p * 100 for p in probs], y=LABELS, orientation='h', marker_color=['#ff3b3b','#ffd166','#00f5a0']))
        fig.update_layout(title="Class Probabilities", margin=dict(l=0, r=0, t=30, b=10), height=220, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', xaxis_title="Probability (%)")
        st.plotly_chart(fig, use_container_width=True)
        # Token heatmap + emoji markers and highlighted sentence
        if toks:
            # Build highlighted sentence: join tokens with spaces; colorize by score
            token_html = "<div style='margin-top:8px'>"
            highlighted_text = ""
            for tok, score in toks:
                intensity = min(1.0, max(0.0, abs(score)))
                if score > 0.02:
                    bg = f"rgba({int(30 + (1-intensity)*30)},{int(200 + intensity*55)},{int(120 + (1-intensity)*60)},{0.40})"
                    marker = "🔺" if score > 0.08 else "▲"
                elif score < -0.02:
                    bg = f"rgba({int(200 + intensity*30)},{int(40 + (1-intensity)*40)},{int(40 + (1-intensity)*40)},{0.40})"
                    marker = "🔻" if score < -0.08 else "▼"
                else:
                    bg = "transparent"
                    marker = ""
                safe = tok.replace("<", "&lt;").replace(">", "&gt;")
                token_html += f"<span class='token-pill' style='background:{bg}'>{safe} {marker}</span>"
                # For sentence highlight, use same pill but inline
                highlighted_text += f" <span style='background:{bg};padding:3px 6px;border-radius:6px'>{safe}</span>"
            token_html += "</div>"
            st.markdown("<div style='margin-top:6px'><strong>Token-level drivers (heatmap + markers)</strong></div>", unsafe_allow_html=True)
            st.markdown(token_html, unsafe_allow_html=True)
            st.markdown("<div style='margin-top:10px'><strong>Highlighted sentence:</strong></div>", unsafe_allow_html=True)
            st.markdown(f"<div style='padding:10px;border-radius:8px;background:rgba(255,255,255,0.03);'>{highlighted_text}</div>", unsafe_allow_html=True)
        # Keywords
        if kws:
            kw_html = " ".join([f"<span class='keyword-pill'>{k}</span>" for k in kws])
            st.markdown("<div style='margin-top:10px'><strong>Top drivers (TF-IDF):</strong></div>", unsafe_allow_html=True)
            st.markdown(kw_html, unsafe_allow_html=True)
        # Exports
        df = pd.DataFrame([{"text": text, "label": label, "confidence_pct": prob_pct, "keywords": ", ".join(kws)}])
        c1, c2, c3 = st.columns([1,1,1])
        with c1:
            st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"), file_name="sentiment_single.csv")
        with c2:
            st.download_button("Download JSON", json.dumps(df.to_dict(orient="records"), indent=2).encode("utf-8"), file_name="sentiment_single.json")
        with c3:
            if REPORTLAB_AVAILABLE:
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
                cpdf = canvas.Canvas(tmp.name, pagesize=letter)
                t = cpdf.beginText(40, 750)
                t.setFont("Helvetica-Bold", 12)
                t.textLine("Sentiment-o-Meter — Single Analysis")
                t.setFont("Helvetica", 9)
                t.textLine(f"Label: {label} ({prob_pct}%)")
                t.textLine("")
                for ln in [text[i:i+120] for i in range(0, len(text), 120)]:
                    t.textLine(ln)
                cpdf.drawText(t)
                cpdf.save()
                with open(tmp.name, "rb") as f:
                    pdf_bytes = f.read()
                st.download_button("Download PDF", pdf_bytes, file_name="sentiment_single.pdf")
            else:
                st.info("Install reportlab to enable PDF export. (pip install reportlab)")

def render_batch(df_loaded: pd.DataFrame):
    with results_holder:
        if df_loaded is None or df_loaded.shape[0] == 0:
            st.info("No rows to process.")
            return
        texts = df_loaded["text"].astype(str).tolist()
        with st.spinner("Predicting..."):
            preds = predict_texts(texts)
            kws = keywords_tfidf(texts, top_k=TOP_K_KEYWORDS)
        df_loaded["label"] = [p["label"] for p in preds]
        df_loaded["confidence_pct"] = [round(p["score"]*100,2) for p in preds]
        df_loaded["keywords"] = [", ".join(k) for k in kws]
        st.markdown(f"<div style='margin-bottom:6px'><strong>Documents:</strong> {len(df_loaded)}</div>", unsafe_allow_html=True)
        fig = px.histogram(df_loaded, x="label", color="label", category_orders={"label": ["Negative","Neutral","Positive"]}, text_auto=True)
        fig.update_layout(margin=dict(l=0,r=0,t=30,b=0), height=280, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
        # Global keywords
        try:
            vect = TfidfVectorizer(stop_words="english", max_features=2000, ngram_range=(1,2))
            X = vect.fit_transform(df_loaded["text"].astype(str).tolist())
            sums = X.sum(axis=0).A1
            feat = vect.get_feature_names_out()
            top_idx = sums.argsort()[::-1][:12]
            top_words = [feat[i] for i in top_idx]
            st.markdown(f"<div style='margin-top:8px'><strong>Top overall words:</strong> {', '.join(top_words)}</div>", unsafe_allow_html=True)
        except Exception:
            st.markdown("<div style='margin-top:8px'><em>Could not compute global keywords.</em></div>", unsafe_allow_html=True)
        st.markdown("<div style='margin-top:10px'><strong>Results (first 300 rows)</strong></div>", unsafe_allow_html=True)
        st.dataframe(df_loaded[["text", "label", "confidence_pct", "keywords"]].head(300), use_container_width=True)
        c1,c2,c3 = st.columns([1,1,1])
        with c1:
            st.download_button("Download CSV (batch)", df_loaded.to_csv(index=False).encode("utf-8"), file_name="sentiment_batch.csv")
        with c2:
            st.download_button("Download JSON (batch)", json.dumps(df_loaded.to_dict(orient="records"), indent=2).encode("utf-8"), file_name="sentiment_batch.json")
        with c3:
            if REPORTLAB_AVAILABLE:
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
                cpdf = canvas.Canvas(tmp.name, pagesize=letter)
                t = cpdf.beginText(40, 750)
                t.setFont("Helvetica-Bold", 12)
                t.textLine("Sentiment-o-Meter — Batch Report")
                t.setFont("Helvetica", 9)
                t.textLine("")
                for i, r in df_loaded.head(80).iterrows():
                    short = (r["text"][:120] + "...") if len(r["text"]) > 120 else r["text"]
                    t.textLine(f"{i+1}. [{r['label']} - {r['confidence_pct']}%] {short}")
                cpdf.drawText(t)
                cpdf.save()
                with open(tmp.name, "rb") as f:
                    pdf_bytes = f.read()
                st.download_button("Download PDF (batch)", pdf_bytes, file_name="sentiment_batch.pdf")
            else:
                st.info("Install reportlab to enable PDF export. (pip install reportlab)")

# Execute interactions
if analyze_btn:
    results_holder.empty()
    render_single(text_input)

if process_btn and uploaded:
    try:
        df_in = load_uploaded_file(uploaded)
    except Exception as e:
        results_holder.error(f"Failed to load file: {e}")
        df_in = None
    if df_in is not None:
        results_holder.empty()
        render_batch(df_in)

# ---------------- FOOTER ----------------
footer_html = """
<div class="footer">
  Built with ❤️ by Sinenhlahla Qiniso Nkosi &nbsp;•&nbsp; <span class="highlight">Sentiment-o-Meter</span> - Cyber Gradient UI Edition • 2025
</div>
"""
st.markdown(footer_html, unsafe_allow_html=True)
