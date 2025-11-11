import streamlit as st

st.set_page_config(page_title="💬 Sentiment-o-Meter", layout="wide")

# ===================== GLOBAL CSS OVERRIDE =====================
st.markdown("""
<style>

/* Global Layout Fix */
.block-container { padding: 2rem 3rem; }

.stApp {
    background: radial-gradient(circle at 20% 20%, #0b0816 0%, #0e1234 50%, #04050f 100%);
    font-family: 'Inter', sans-serif;
    color: #e8eef9;
}

/* HEADER */
.cyber-title {
  text-align:center;
  font-size:42px;
  font-weight:300;
  letter-spacing:3px;
  text-transform:uppercase;
  margin-bottom:30px;
  display:grid;
  grid-template-columns:1fr max-content 1fr;
  grid-gap:25px;
  align-items:center;
  color:#ffffff;
}
.cyber-title:after,.cyber-title:before {
  content:" ";
  display:block;
  border-bottom:1px solid #ff00e6;
  border-top:1px solid #00ffea;
  height:6px;
  background:linear-gradient(90deg,rgba(255,0,230,0.45),rgba(0,255,234,0.45));
  animation: glowline 4s ease-in-out infinite;
}
@keyframes glowline {
  0% { filter:blur(3px); opacity:0.7; }
  50% { filter:blur(7px); opacity:1; }
  100% { filter:blur(3px); opacity:0.7; }
}

/* MAIN GLASS CARD */
.main-card {
  background: rgba(255,255,255,0.08);
  border-radius: 18px;
  backdrop-filter: blur(14px);
  padding: 25px;
  border: 1px solid rgba(255,255,255,0.15);
  box-shadow: 0 8px 40px rgba(0,0,0,0.35);
  height: 100%;
}

/* Input Fields */
textarea, input, .stTextInput > div > input {
  background: rgba(255,255,255,0.12) !important;
  color: #ffffff !important;
  border-radius: 12px !important;
  border: 1px solid rgba(255,255,255,0.25) !important;
}

/* File Uploader */
.stFileUploader {
  background: rgba(255,255,255,0.10);
  border-radius: 12px;
  padding: 15px;
  border: 2px dashed rgba(255,255,255,0.35);
}
.stFileUploader:hover { border-color: #00fff2; }

/* NEON GRADIENT BUTTON */
.stButton > button {
  width: 100%;
  padding: 14px 18px;
  font-weight: 600;
  color: white;
  border-radius: 12px;
  border: none;
  background: linear-gradient(90deg, #8a00ff, #00eaff, #ff0095);
  background-size: 400% 400%;
  animation: gradientMove 6s ease infinite;
  transition: 0.3s;
  cursor: pointer;
  box-shadow: 0 0 12px rgba(255,0,200,0.4);
}
.stButton > button:hover {
  transform: translateY(-2px);
  box-shadow: 0 0 18px #ff00e6, 0 0 28px #00eaff;
}
@keyframes gradientMove {
  0% {background-position: 0% 50%;}
  50% {background-position: 100% 50%;}
  100% {background-position: 0% 50%;}
}

</style>
""", unsafe_allow_html=True)

# ===================== UI LAYOUT =====================
st.markdown("<h1 class='cyber-title'>Sentiment-o-Meter</h1>", unsafe_allow_html=True)

left, right = st.columns([1.1, 1], gap="large")

with left:
    st.markdown("<div class='main-card'>", unsafe_allow_html=True)
    st.subheader("Type Something or Upload a File")
    text_input = st.text_area("Enter text:", height=160)
    analyze_btn = st.button("Analyze Text")
    st.write("---")
    uploaded = st.file_uploader("Upload CSV / TXT / PDF", type=["csv","txt","pdf"])
    process_file = st.button("Analyze File")
    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown("<div class='main-card'>", unsafe_allow_html=True)
    st.subheader("Sentiment Results")
    st.write("👀 Results will appear here once text is analyzed.")
    st.markdown("</div>", unsafe_allow_html=True)
