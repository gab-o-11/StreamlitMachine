import streamlit as st
import pandas as pd
from io import StringIO
import time

# --- CONFIGURACIÓN DE PÁGINA ---
st.set_page_config(
    page_title="Poker Analytics Pro",
    page_icon="🃏",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CSS AVANZADO CON ANIMACIONES Y EFECTOS DE PÓKER ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Roboto:wght@300;400;700&display=swap');

    /* ANIMACIONES */
    @keyframes glow {
        0% { box-shadow: 0 0 5px #d4af37, 0 0 10px #d4af37, 0 0 15px #d4af37; }
        50% { box-shadow: 0 0 20px #d4af37, 0 0 30px #d4af37, 0 0 40px #d4af37; }
        100% { box-shadow: 0 0 5px #d4af37, 0 0 10px #d4af37, 0 0 15px #d4af37; }
    }

    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.05); }
        100% { transform: scale(1); }
    }

    @keyframes slideIn {
        from { transform: translateY(30px); opacity: 0; }
        to { transform: translateY(0); opacity: 1; }
    }

    @keyframes chipFlip {
        0% { transform: rotateY(0deg); }
        100% { transform: rotateY(360deg); }
    }

    /* FONDO */
    .stApp {
        background: 
            radial-gradient(circle at 20% 80%, #2d5a3e 0%, transparent 50%),
            radial-gradient(circle at 80% 20%, #1a3d2e 0%, transparent 50%),
            linear-gradient(135deg, #1e3c2f 0%, #0f2a1e 100%);
        background-attachment: fixed;
        color: #ffffff;
        min-height: 100vh;
    }

    /* TÍTULO */
    .poker-title {
        font-family: 'Orbitron', monospace;
        font-size: 4.5rem;
        font-weight: 900;
        text-align: center;
        background: linear-gradient(45deg, #d4af37, #ffd700, #ffed4e, #d4af37);
        background-size: 300% 300%;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: glow 2s ease-in-out infinite alternate, 
                   pulse 3s ease-in-out infinite;
        margin: 20px 0 40px 0;
        text-shadow: 0 0 30px rgba(212, 175, 55, 0.8);
        position: relative;
    }

    .poker-title::after {
        content: '♠️ ♦️ ♥️ ♣️';
        position: absolute;
        bottom: -20px;
        left: 50%;
        transform: translateX(-50%);
        font-size: 1.5rem;
        animation: chipFlip 4s linear infinite;
    }

    /* CARDS */
    .poker-card {
        background: linear-gradient(145deg, #2a4a3a, #1e3c2f);
        border: 3px solid;
        border-image: linear-gradient(45deg, #d4af37, #ffd700, #ffed4e) 1;
        border-radius: 20px;
        padding: 25px;
        margin: 15px 0;
        box-shadow: 
            0 10px 30px rgba(0,0,0,0.5),
            0 0 20px rgba(212, 175, 55, 0.2),
            inset 0 1px 0 rgba(255,255,255,0.1);
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        position: relative;
        overflow: hidden;
        animation: slideIn 0.6s ease-out;
    }

    .poker-card:hover {
        transform: translateY(-5px) scale(1.02);
        box-shadow: 
            0 20px 40px rgba(0,0,0,0.6),
            0 0 40px rgba(212, 175, 55, 0.4);
    }

    /* SELECTORES */
    .stSelectbox > div > div > div {
        background-color: #2a4a3a !important;
        border-radius: 12px !important;
        border: 2px solid #d4af37 !important;
        padding: 10px !important;
    }

    .stSelectbox label {
        color: #ffd700 !important;
        font-family: 'Orbitron', sans-serif !important;
        font-weight: 700 !important;
    }

    /* SHOWDOWN */
    .showdown-card {
        background: linear-gradient(145deg, #1a3d2e, #0f2a1e);
        border: 4px solid #d4af37;
        animation: glow 2s ease-in-out infinite alternate;
    }

    </style>
""", unsafe_allow_html=True)

# 🔥 SIN SIDEBAR 🔥
# (El sidebar fue completamente removido)

# --- HEADER ---
st.markdown('<h1 class="poker-title">POKER ANALYTICS PRO</h1>', unsafe_allow_html=True)

# --- BARRA DE ESTADO ---
col1, col2, col3, col4, col5 = st.columns(5)
with col1: st.markdown('<div class="metric-card">👤 Jugador 1</div>', unsafe_allow_html=True)
with col2: st.markdown('<div class="metric-card">💰 25,000</div>', unsafe_allow_html=True)
with col3: st.markdown('<div class="metric-card">🃏 2/2</div>', unsafe_allow_html=True)
with col4: st.markdown('<div class="metric-card">⏱️ 12:34</div>', unsafe_allow_html=True)
with col5: st.markdown('<div class="metric-card">🔥 Mano #47</div>', unsafe_allow_html=True)

st.markdown("---")

# --- CONFIGURACIÓN ---
with st.container():
    st.markdown('<div class="poker-card">', unsafe_allow_html=True)
    st.markdown("### 🎯 **Configuración de la Mesa**")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**🎲 Estilo de Juego**")
        st.markdown("Texas Hold'em")

    with col2:
        st.markdown("**🤖 Nivel de IA**")
        dificultad = st.selectbox(
            "",
            ("🟢 Principiante", "🟡 Intermedio", "🔴 Profesional (GTO)", "⚫ Elite (Solver)"),
            index=2
        )

    st.markdown('</div>', unsafe_allow_html=True)

# --- INPUT ---
st.markdown('<div class="poker-card">', unsafe_allow_html=True)
st.markdown("### 🃏 **Tu Mano - Input de Datos**")

tab1, tab2 = st.tabs(["📁 **Subir Archivo**", "⌨️ **Entrada Manual**"])

datos_entrada = ""

with tab1:
    uploaded_file = st.file_uploader("", type=['txt', 'csv'])
    if uploaded_file:
        stringio = StringIO(uploaded_file.getvalue().decode("utf-8"))
        datos_entrada = stringio.read()
        st.success(f"Archivo cargado: {uploaded_file.name}")

with tab2:
    texto_manual = st.text_area("", height=200)
    if texto_manual:
        datos_entrada = texto_manual

st.markdown('</div>', unsafe_allow_html=True)

# --- BOTÓN ---
st.markdown("---")
col1, col2, col3 = st.columns([1,2,1])
with col2:
    analizar = st.button("🚀 **HACER ALL-IN** 🚀\n**ANÁLISIS COMPLETO**")

# --- RESULTADOS ---
if analizar and datos_entrada:
    with st.container():
        st.markdown('<div class="poker-card showdown-card">', unsafe_allow_html=True)
        st.markdown("### 🏆 **SHOWDOWN - Análisis Completo**")

        with st.spinner("Analizando..."):
            time.sleep(1.5)

        st.metric("EV", "+$247.50", "+12%")
        st.metric("Equity", "68%")
        st.metric("Eficiencia", "92%")

        st.markdown('</div>', unsafe_allow_html=True)
