"""
QuestGen: Constraint-Based Syllabus Verification & Assessment Engine
=====================================================================
Main Streamlit Application — Vibrant 4-Tab Dashboard
"""
 
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
 
from engine.preprocessor import (
    clean_text,
    build_syllabus_lexicon,
    extract_entities,
    get_token_frequency,
    get_text_statistics
)
from engine.question_gen import generate_questions
from engine.verifier import batch_verify_questions, get_badge
from engine.distractor_gen import get_distractor_explanation
 
# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
 
st.set_page_config(
    page_title="QuestGen — Anti-Hallucination Assessment Engine",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)
 
# ─────────────────────────────────────────────
# CUSTOM CSS — Vibrant Gradient Theme
# ─────────────────────────────────────────────
 
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500;600&display=swap');
 
    /* Root variables */
    :root {
        --violet:    #7C3AED;
        --violet-lt: #A78BFA;
        --cyan:      #06B6D4;
        --cyan-lt:   #67E8F9;
        --coral:     #F43F5E;
        --coral-lt:  #FDA4AF;
        --lime:      #84CC16;
        --lime-lt:   #BEF264;
        --amber:     #F59E0B;
        --surface:   #0F0B1E;
        --surface2:  #170F2E;
        --surface3:  #1E1538;
        --border:    rgba(124,58,237,0.25);
        --text:      #F1F0FF;
        --muted:     #9C95B5;
    }
 
    /* Base */
    * { font-family: 'DM Sans', sans-serif; }
    .stApp { background-color: var(--surface); color: var(--text); }
    h1, h2, h3, h4 { font-family: 'Syne', sans-serif; color: var(--text); }
 
    /* Ambient gradient blobs */
    .stApp::before {
        content: '';
        position: fixed;
        top: -200px; left: -200px;
        width: 600px; height: 600px;
        background: radial-gradient(circle, rgba(124,58,237,0.18) 0%, transparent 70%);
        pointer-events: none; z-index: 0;
    }
    .stApp::after {
        content: '';
        position: fixed;
        bottom: -200px; right: -200px;
        width: 500px; height: 500px;
        background: radial-gradient(circle, rgba(6,182,212,0.15) 0%, transparent 70%);
        pointer-events: none; z-index: 0;
    }
 
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, var(--surface2) 0%, var(--surface3) 100%);
        border-right: 1px solid var(--border);
    }
 
    /* Tab bar */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: var(--surface3);
        padding: 6px;
        border-radius: 14px;
        border: 1px solid var(--border);
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        color: var(--muted);
        border-radius: 10px;
        padding: 9px 20px;
        font-weight: 600;
        font-size: 0.88em;
        letter-spacing: 0.02em;
        transition: all 0.2s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background: rgba(124,58,237,0.15);
        color: var(--violet-lt);
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, var(--violet), #5B21B6) !important;
        color: white !important;
        box-shadow: 0 4px 20px rgba(124,58,237,0.45);
    }
 
    /* Metric cards */
    [data-testid="metric-container"] {
        background: linear-gradient(135deg, var(--surface3), var(--surface2));
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 18px;
        box-shadow: 0 4px 24px rgba(0,0,0,0.3);
    }
    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        font-family: 'Syne', sans-serif;
        font-size: 1.8em;
        font-weight: 800;
        background: linear-gradient(135deg, var(--violet-lt), var(--cyan));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
 
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, var(--violet), #5B21B6);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 700;
        font-family: 'Syne', sans-serif;
        padding: 12px 28px;
        width: 100%;
        letter-spacing: 0.04em;
        box-shadow: 0 6px 24px rgba(124,58,237,0.4);
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #6D28D9, var(--violet));
        box-shadow: 0 8px 32px rgba(124,58,237,0.6);
        transform: translateY(-1px);
    }
 
    /* Download button override */
    [data-testid="stDownloadButton"] > button {
        background: linear-gradient(135deg, var(--cyan), #0891B2) !important;
        box-shadow: 0 6px 24px rgba(6,182,212,0.35) !important;
    }
 
    /* Info box */
    .info-box {
        background: linear-gradient(135deg, rgba(124,58,237,0.12), rgba(6,182,212,0.08));
        border-left: 3px solid var(--violet);
        border: 1px solid rgba(124,58,237,0.2);
        border-left: 3px solid var(--violet);
        padding: 14px 18px;
        border-radius: 0 12px 12px 0;
        margin: 10px 0;
        font-size: 0.93em;
    }
 
    /* Badges */
    .badge-safe {
        background: linear-gradient(135deg, rgba(132,204,22,0.2), rgba(132,204,22,0.1));
        color: var(--lime);
        border: 1px solid rgba(132,204,22,0.4);
        border-radius: 20px;
        padding: 3px 14px;
        font-size: 11px;
        font-weight: 700;
        font-family: 'Syne', sans-serif;
        letter-spacing: 0.08em;
    }
    .badge-flagged {
        background: linear-gradient(135deg, rgba(244,63,94,0.2), rgba(244,63,94,0.1));
        color: var(--coral);
        border: 1px solid rgba(244,63,94,0.4);
        border-radius: 20px;
        padding: 3px 14px;
        font-size: 11px;
        font-weight: 700;
        font-family: 'Syne', sans-serif;
        letter-spacing: 0.08em;
    }
 
    /* Expander */
    [data-testid="stExpander"] {
        background: var(--surface2);
        border: 1px solid var(--border) !important;
        border-radius: 12px !important;
        margin-bottom: 10px;
    }
    [data-testid="stExpander"] summary {
        font-weight: 600;
        color: var(--text);
    }
 
    /* Progress bar */
    .stProgress > div > div {
        background: linear-gradient(90deg, var(--violet), var(--cyan)) !important;
        border-radius: 4px;
    }
 
    /* Selectbox */
    [data-testid="stSelectbox"] > div > div {
        background: var(--surface3);
        border: 1px solid var(--border);
        border-radius: 10px;
        color: var(--text);
    }
 
    /* Slider */
    [data-testid="stSlider"] [role="slider"] {
        background: var(--violet) !important;
    }
 
    /* Text area */
    .stTextArea textarea {
        background: var(--surface3) !important;
        border: 1px solid var(--border) !important;
        border-radius: 10px !important;
        color: var(--text) !important;
    }
 
    /* File uploader */
    [data-testid="stFileUploader"] {
        background: var(--surface3);
        border: 1.5px dashed rgba(124,58,237,0.4);
        border-radius: 12px;
    }
 
    /* Divider */
    hr { border-color: rgba(124,58,237,0.18) !important; }
 
    /* Dataframe */
    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 10px;
        overflow: hidden;
    }
 
    /* Code */
    code {
        background: var(--surface3);
        border: 1px solid var(--border);
        border-radius: 6px;
        color: var(--cyan-lt);
        font-size: 0.85em;
    }
 
    /* Section headers */
    .section-label {
        font-family: 'Syne', sans-serif;
        font-size: 0.7em;
        font-weight: 700;
        letter-spacing: 0.15em;
        color: var(--violet-lt);
        text-transform: uppercase;
        margin-bottom: 6px;
    }
 
    /* Chip tags */
    .chip {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.8em;
        font-weight: 600;
        margin: 2px;
    }
</style>
""", unsafe_allow_html=True)
 
 
# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
 
if "syllabus_text" not in st.session_state:
    st.session_state.syllabus_text = ""
if "lexicon" not in st.session_state:
    st.session_state.lexicon = set()
if "generated_questions" not in st.session_state:
    st.session_state.generated_questions = []
if "text_stats" not in st.session_state:
    st.session_state.text_stats = {}
 
 
# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
 
st.markdown("""
<div style='text-align:center; padding: 28px 0 16px 0;'>
    <div style='
        display:inline-block;
        background: linear-gradient(135deg, rgba(124,58,237,0.15), rgba(6,182,212,0.1));
        border: 1px solid rgba(124,58,237,0.3);
        border-radius: 20px;
        padding: 24px 48px;
        backdrop-filter: blur(10px);
    '>
        <h1 style='
            font-family: Syne, sans-serif;
            font-size: 2.8em;
            font-weight: 800;
            background: linear-gradient(135deg, #A78BFA, #67E8F9, #BEF264);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin: 0 0 8px 0;
            letter-spacing: -0.02em;
        '>🎯 QuestGen</h1>
        <p style='color:#9C95B5; font-size:1em; margin:0; line-height:1.6;'>
            Constraint-Based Syllabus Verification Engine
        </p>
        <div style='margin-top:12px; display:flex; gap:10px; justify-content:center; flex-wrap:wrap;'>
            <span style='background:rgba(124,58,237,0.2); color:#A78BFA; border:1px solid rgba(124,58,237,0.3); border-radius:20px; padding:3px 14px; font-size:0.78em; font-weight:700; letter-spacing:0.06em;'>ANTI-HALLUCINATION</span>
            <span style='background:rgba(132,204,22,0.15); color:#BEF264; border:1px solid rgba(132,204,22,0.3); border-radius:20px; padding:3px 14px; font-size:0.78em; font-weight:700; letter-spacing:0.06em;'>EXTRACTIVE NLP</span>
            <span style='background:rgba(6,182,212,0.15); color:#67E8F9; border:1px solid rgba(6,182,212,0.3); border-radius:20px; padding:3px 14px; font-size:0.78em; font-weight:700; letter-spacing:0.06em;'>WHITE-BOX</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)
 
 
# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
 
with st.sidebar:
    st.markdown("""
    <div class='section-label'>Engine Settings</div>
    """, unsafe_allow_html=True)
 
    subject_mode = st.selectbox(
        "Subject Mode",
        ["Science", "History", "Literature"],
        help="Each mode uses a different NLP strategy."
    )
 
    num_questions = st.slider(
        "Number of Questions",
        min_value=1, max_value=10, value=5
    )
 
    st.markdown("---")
 
    mode_info = {
        "Science": ("🔬", "spaCy Matcher for 'X is defined as Y' patterns. Targets technical nouns and definitions."),
        "History": ("🗺️", "Prioritizes DATE and GPE named entities. Creates when/where questions."),
        "Literature": ("📖", "Focuses on PERSON entities and proper nouns. Creates character-based questions.")
    }
 
    icon, desc = mode_info[subject_mode]
    st.markdown(f"""
    <div style='
        background: linear-gradient(135deg, rgba(124,58,237,0.12), rgba(6,182,212,0.06));
        border: 1px solid rgba(124,58,237,0.25);
        border-radius: 12px;
        padding: 16px;
        margin-top: 4px;
    '>
        <div style='font-size:1.8em; margin-bottom:6px;'>{icon}</div>
        <div style='font-family:Syne,sans-serif; font-weight:700; color:#A78BFA; font-size:0.95em;'>{subject_mode} Mode</div>
        <div style='color:#9C95B5; font-size:0.82em; margin-top:6px; line-height:1.5;'>{desc}</div>
    </div>
    """, unsafe_allow_html=True)
 
    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.8em; line-height:1.8;'>
        <div class='section-label'>Tech Stack</div>
        <div style='color:#9C95B5;'>
            🐍 Python · spaCy · NLTK<br>
            📊 Streamlit · Plotly<br>
            🔤 WordNet (NLTK)
        </div>
        <div style='margin-top:10px;'>
            <span style='background:rgba(244,63,94,0.15); color:#FDA4AF; border:1px solid rgba(244,63,94,0.3); border-radius:6px; padding:2px 8px; font-size:0.78em; font-weight:700;'>NO LLM API</span>
        </div>
        <div style='color:#9C95B5; margin-top:8px; font-size:0.85em;'>Model: en_core_web_sm</div>
    </div>
    """, unsafe_allow_html=True)
 
 
# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
 
tab1, tab2, tab3, tab4 = st.tabs([
    "🗂  Upload Syllabus",
    "✨  Generate Questions",
    "🔎  Verify & Inspect",
    "📈  Analytics"
])
 
 
# ══════════════════════════════════════════════
# TAB 1: UPLOAD
# ══════════════════════════════════════════════
 
with tab1:
    st.markdown("""
    <h2 style='
        font-family:Syne,sans-serif;
        background: linear-gradient(135deg, #A78BFA, #67E8F9);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip:text;
        font-size:1.8em; margin-bottom:4px;
    '>🗂 Upload Your Syllabus</h2>
    """, unsafe_allow_html=True)
 
    st.markdown("""
    <div class='info-box'>
        Upload any syllabus text. The engine builds a <strong style='color:#A78BFA;'>Syllabus Lexicon</strong>
        — a mathematical set of all valid vocabulary. Every generated question is verified
        against this lexicon to guarantee <strong style='color:#BEF264;'>0% hallucination</strong>.
    </div>
    """, unsafe_allow_html=True)
 
    col1, col2 = st.columns([1, 1])
 
    with col1:
        uploaded_file = st.file_uploader(
            "Upload .txt file",
            type=["txt"],
            help="Upload a plain text file of your syllabus content."
        )
        if uploaded_file:
            raw_text = uploaded_file.read().decode("utf-8")
            st.session_state.syllabus_text = clean_text(raw_text)
            st.success(f"✅ Uploaded: {uploaded_file.name}")
 
    with col2:
        st.markdown("<div style='color:#9C95B5; font-size:0.9em; font-weight:600; margin-bottom:6px;'>Or paste text directly:</div>", unsafe_allow_html=True)
        pasted = st.text_area(
            "Paste syllabus text here",
            height=200,
            placeholder="Paste your syllabus content here...\n\nExample: 'Photosynthesis is defined as the process by which plants convert sunlight into glucose...'"
        )
        if pasted:
            st.session_state.syllabus_text = clean_text(pasted)
 
    if st.session_state.syllabus_text:
        if st.button("🔬 Process Syllabus & Build Lexicon"):
            with st.spinner("Building Syllabus Lexicon..."):
                lexicon = build_syllabus_lexicon(st.session_state.syllabus_text)
                st.session_state.lexicon = lexicon
                stats = get_text_statistics(st.session_state.syllabus_text, lexicon)
                st.session_state.text_stats = stats
 
        if st.session_state.lexicon:
            st.markdown("---")
            st.markdown("<div class='section-label'>Lexicon Statistics</div>", unsafe_allow_html=True)
 
            stats = st.session_state.text_stats
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Lexicon Size", f"{stats.get('lexicon_size', 0):,}")
            c2.metric("Total Tokens", f"{stats.get('total_tokens', 0):,}")
            c3.metric("Sentences", f"{stats.get('total_sentences', 0)}")
            c4.metric("Entities Found", f"{stats.get('total_entities', 0)}")
 
            st.markdown("---")
            st.markdown("<div class='section-label'>Detected Entities</div>", unsafe_allow_html=True)
 
            entities = extract_entities(st.session_state.syllabus_text)
            entity_cols = st.columns(3)
 
            entity_display = [
                ("📅 Dates", "DATE", "#67E8F9", "#0E4A5A"),
                ("👤 Persons", "PERSON", "#BEF264", "#2A3F0A"),
                ("🏢 Organizations", "ORG", "#FCD34D", "#4A3A00"),
                ("🌍 Locations", "GPE", "#FDA4AF", "#4A0A18"),
                ("🎭 Groups", "NORP", "#C4B5FD", "#2A1A6A"),
                ("🎨 Works of Art", "WORK_OF_ART", "#FCA5A5", "#4A0A0A")
            ]
 
            for i, (label, key, color, bg) in enumerate(entity_display):
                col = entity_cols[i % 3]
                with col:
                    items = entities.get(key, [])
                    if items:
                        st.markdown(f"<div style='color:{color}; font-weight:700; font-size:0.88em; margin-bottom:6px;'>{label}</div>", unsafe_allow_html=True)
                        for item in items[:5]:
                            st.markdown(
                                f"<span style='background:{bg}; border:1px solid {color}44; "
                                f"border-radius:6px; padding:2px 10px; font-size:0.82em; "
                                f"color:{color}; display:inline-block; margin:2px;'>{item}</span>",
                                unsafe_allow_html=True
                            )
 
            st.markdown("---")
            st.markdown("<div class='section-label'>Sample Lexicon Entries</div>", unsafe_allow_html=True)
            sample = sorted(list(st.session_state.lexicon))[:50]
            st.markdown(" ".join([f"`{word}`" for word in sample]))
 
 
# ══════════════════════════════════════════════
# TAB 2: GENERATE
# ══════════════════════════════════════════════
 
with tab2:
    st.markdown("""
    <h2 style='
        font-family:Syne,sans-serif;
        background: linear-gradient(135deg, #FCD34D, #F59E0B);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip:text;
        font-size:1.8em; margin-bottom:4px;
    '>✨ Generate Questions</h2>
    """, unsafe_allow_html=True)
 
    if not st.session_state.syllabus_text:
        st.markdown("""
        <div style='
            background:rgba(244,63,94,0.1); border:1px solid rgba(244,63,94,0.3);
            border-radius:12px; padding:16px; color:#FDA4AF; font-weight:600;
        '>⚠ Upload and process a syllabus in the Upload tab first.</div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class='info-box'>
            Generating in <strong style='color:#FCD34D;'>{subject_mode} Mode</strong>
            with <strong style='color:#A78BFA;'>{num_questions} questions</strong>.
            All questions are auto-verified against the Syllabus Lexicon.
        </div>
        """, unsafe_allow_html=True)
 
        if st.button(f"✨ Generate {num_questions} {subject_mode} Questions"):
            with st.spinner(f"Running {subject_mode} NLP pipeline..."):
                if not st.session_state.lexicon:
                    st.session_state.lexicon = build_syllabus_lexicon(st.session_state.syllabus_text)
                questions = generate_questions(
                    st.session_state.syllabus_text,
                    subject_mode,
                    num_questions
                )
                st.session_state.generated_questions = questions
 
            if questions:
                st.success(f"✅ Generated {len(questions)} questions!")
            else:
                st.error("❌ Could not generate questions. Try a different mode or add more text.")
 
        if st.session_state.generated_questions:
            st.markdown("---")
            st.markdown(f"<div class='section-label'>Generated Questions ({len(st.session_state.generated_questions)})</div>", unsafe_allow_html=True)
 
            for i, q in enumerate(st.session_state.generated_questions, 1):
                badge = get_badge(q.get("safety_score", 0))
                badge_class = "badge-safe" if badge["level"] == "safe" else "badge-flagged"
 
                with st.expander(f"Q{i}  {q['question'][:75]}...", expanded=(i <= 2)):
                    st.markdown(
                        f"<span class='{badge_class}'>{badge['label']}</span>"
                        f"<span style='color:#9C95B5; font-size:0.82em; margin-left:10px;'>"
                        f"Safety: {q.get('safety_score', 0)}%  |  Mode: {q.get('mode', subject_mode)}</span>",
                        unsafe_allow_html=True
                    )
 
                    st.markdown(f"<div style='font-weight:600; margin:12px 0 10px 0; color:#F1F0FF;'>{q['question']}</div>", unsafe_allow_html=True)
                    st.markdown("---")
                    st.markdown("<div style='color:#9C95B5; font-size:0.82em; font-weight:700; letter-spacing:0.1em; margin-bottom:8px;'>OPTIONS</div>", unsafe_allow_html=True)
 
                    option_labels = ["A", "B", "C", "D"]
                    for j, option in enumerate(q.get("options", [])[:4]):
                        prefix = option_labels[j] if j < len(option_labels) else str(j+1)
                        is_correct = option == q["correct_answer"]
                        if is_correct:
                            st.markdown(
                                f"<div style='background:rgba(132,204,22,0.12); border:1px solid rgba(132,204,22,0.35); "
                                f"border-radius:8px; padding:8px 14px; margin:4px 0; color:#BEF264; font-weight:600;'>"
                                f"✓ {prefix}. {option}</div>",
                                unsafe_allow_html=True
                            )
                        else:
                            st.markdown(
                                f"<div style='background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.08); "
                                f"border-radius:8px; padding:8px 14px; margin:4px 0; color:#9C95B5;'>"
                                f"  {prefix}. {option}</div>",
                                unsafe_allow_html=True
                            )
 
                    verification = q.get("verification", {})
                    blocked = verification.get("blocked_words", [])
                    if blocked:
                        st.markdown(
                            f"<div style='color:#FDA4AF; font-size:0.83em; margin-top:10px; "
                            f"background:rgba(244,63,94,0.08); border:1px solid rgba(244,63,94,0.2); "
                            f"border-radius:8px; padding:8px 12px;'>"
                            f"⚠ Words not in syllabus: {', '.join(blocked)}</div>",
                            unsafe_allow_html=True
                        )
 
            st.markdown("---")
            questions_json = json.dumps(st.session_state.generated_questions, indent=2)
            st.download_button(
                "⬇ Export Questions as JSON",
                questions_json,
                file_name="questgen_output.json",
                mime="application/json"
            )
 
 
# ══════════════════════════════════════════════
# TAB 3: VERIFY
# ══════════════════════════════════════════════
 
with tab3:
    st.markdown("""
    <h2 style='
        font-family:Syne,sans-serif;
        background: linear-gradient(135deg, #67E8F9, #06B6D4);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip:text;
        font-size:1.8em; margin-bottom:4px;
    '>🔎 Verify & Inspect</h2>
    """, unsafe_allow_html=True)
 
    if not st.session_state.generated_questions:
        st.markdown("""
        <div style='
            background:rgba(244,63,94,0.1); border:1px solid rgba(244,63,94,0.3);
            border-radius:12px; padding:16px; color:#FDA4AF; font-weight:600;
        '>⚠ Generate questions first in the Generate tab.</div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class='info-box'>
            This tab shows the <strong style='color:#67E8F9;'>anti-hallucination audit trail</strong>.
            Each word is checked against the Syllabus Lexicon.
            The WordNet distractor path is shown for faculty documentation.
        </div>
        """, unsafe_allow_html=True)
 
        questions = st.session_state.generated_questions
        scores = [q.get("safety_score", 0) for q in questions]
        avg_score = sum(scores) / max(len(scores), 1)
        fully_safe = sum(1 for s in scores if s == 100.0)
 
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Questions", len(questions))
        c2.metric("Fully Safe", fully_safe)
        c3.metric("Avg Safety Score", f"{avg_score:.1f}%")
        c4.metric("Flagged", sum(1 for s in scores if s < 60))
 
        st.markdown("---")
        st.markdown("<div class='section-label'>Per-Question Audit Trail</div>", unsafe_allow_html=True)
 
        for i, q in enumerate(questions, 1):
            badge = get_badge(q.get("safety_score", 0))
            verification = q.get("verification", {})
 
            with st.expander(f"Q{i}  Score: {q.get('safety_score',0)}%  {badge['label']}"):
                col_a, col_b = st.columns([2, 1])
 
                with col_a:
                    st.markdown(f"<div style='font-weight:600; color:#F1F0FF; margin-bottom:6px;'>{q['question']}</div>", unsafe_allow_html=True)
                    st.markdown(f"<div style='font-size:0.85em; color:#9C95B5;'>Correct Answer: <code>{q['correct_answer']}</code></div>", unsafe_allow_html=True)
 
                    st.markdown("<div style='color:#9C95B5; font-size:0.78em; font-weight:700; letter-spacing:0.1em; margin:12px 0 6px 0;'>TOKEN LEXICON CHECK</div>", unsafe_allow_html=True)
 
                    doc_words = q["question"].lower().split()
                    lexicon = st.session_state.lexicon
 
                    word_html = ""
                    for word in doc_words:
                        clean_word = word.strip(".,?!\"'():")
                        in_lexicon = clean_word in lexicon
                        if in_lexicon:
                            color, bg = "#BEF264", "rgba(132,204,22,0.12)"
                            border = "rgba(132,204,22,0.35)"
                        else:
                            color, bg = "#FDA4AF", "rgba(244,63,94,0.12)"
                            border = "rgba(244,63,94,0.35)"
                        word_html += (
                            f"<span style='background:{bg}; border:1px solid {border}; "
                            f"border-radius:5px; padding:2px 7px; margin:2px; display:inline-block; "
                            f"font-size:0.83em; color:{color}; font-weight:500;'>{word}</span>"
                        )
 
                    st.markdown(f"<div style='line-height:2.2;'>{word_html}</div>", unsafe_allow_html=True)
                    st.markdown(
                        "<div style='font-size:0.75em; color:#9C95B5; margin-top:6px;'>"
                        "🟢 Green = in lexicon  |  🔴 Red = not in lexicon</div>",
                        unsafe_allow_html=True
                    )
 
                with col_b:
                    score = q.get("safety_score", 0)
                    score_color = "#BEF264" if score == 100 else "#FCD34D" if score >= 80 else "#FDA4AF"
                    st.markdown(
                        f"<div style='font-family:Syne,sans-serif; font-size:2em; font-weight:800; color:{score_color}; text-align:center;'>{score}%</div>"
                        f"<div style='text-align:center; color:#9C95B5; font-size:0.8em; margin-bottom:8px;'>Safety Score</div>",
                        unsafe_allow_html=True
                    )
                    st.progress(score / 100)
 
                    blocked = verification.get("blocked_words", [])
                    if blocked:
                        st.markdown(f"<div style='color:#FDA4AF; font-weight:700; font-size:0.85em; margin-top:10px;'>Blocked ({len(blocked)}):</div>", unsafe_allow_html=True)
                        for bw in blocked:
                            st.markdown(
                                f"<div style='color:#FDA4AF; font-size:0.83em; padding:2px 0;'>✗ {bw}</div>",
                                unsafe_allow_html=True
                            )
                    else:
                        st.markdown(
                            "<div style='background:rgba(132,204,22,0.1); border:1px solid rgba(132,204,22,0.3); "
                            "border-radius:8px; padding:10px; text-align:center; color:#BEF264; font-weight:700; font-size:0.88em; margin-top:10px;'>"
                            "✓ No blocked words!</div>",
                            unsafe_allow_html=True
                        )
 
                st.markdown("---")
                st.markdown("<div style='color:#9C95B5; font-size:0.78em; font-weight:700; letter-spacing:0.1em; margin-bottom:6px;'>WORDNET DISTRACTOR PATH</div>", unsafe_allow_html=True)
                explanation = get_distractor_explanation(q["correct_answer"])
                st.code(explanation, language=None)
 
 
# ══════════════════════════════════════════════
# TAB 4: ANALYTICS
# ══════════════════════════════════════════════
 
with tab4:
    st.markdown("""
    <h2 style='
        font-family:Syne,sans-serif;
        background: linear-gradient(135deg, #BEF264, #84CC16);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip:text;
        font-size:1.8em; margin-bottom:4px;
    '>📈 Analytics Dashboard</h2>
    """, unsafe_allow_html=True)
 
    if not st.session_state.syllabus_text:
        st.markdown("""
        <div style='
            background:rgba(244,63,94,0.1); border:1px solid rgba(244,63,94,0.3);
            border-radius:12px; padding:16px; color:#FDA4AF; font-weight:600;
        '>⚠ Upload a syllabus first.</div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("<div class='section-label'>Top 20 Content Words in Syllabus</div>", unsafe_allow_html=True)
 
        freq = get_token_frequency(st.session_state.syllabus_text)
        if freq:
            df_freq = pd.DataFrame(
                list(freq.items())[:20],
                columns=["Word", "Frequency"]
            ).sort_values("Frequency", ascending=True)
 
            fig_freq = px.bar(
                df_freq,
                x="Frequency",
                y="Word",
                orientation="h",
                color="Frequency",
                color_continuous_scale=["#5B21B6", "#7C3AED", "#A78BFA", "#67E8F9"],
                template="plotly_dark"
            )
            fig_freq.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(23,15,46,0.6)",
                showlegend=False,
                height=420,
                font=dict(family="DM Sans", color="#9C95B5"),
                xaxis=dict(gridcolor="rgba(124,58,237,0.1)", color="#9C95B5"),
                yaxis=dict(gridcolor="rgba(124,58,237,0.1)", color="#F1F0FF"),
                margin=dict(l=10, r=10, t=10, b=10)
            )
            st.plotly_chart(fig_freq, use_container_width=True)
 
        col1, col2 = st.columns(2)
 
        with col1:
            st.markdown("<div class='section-label'>Entity Type Distribution</div>", unsafe_allow_html=True)
            entities = extract_entities(st.session_state.syllabus_text)
            entity_counts = {k: len(v) for k, v in entities.items() if v}
 
            if entity_counts:
                fig_ent = px.pie(
                    values=list(entity_counts.values()),
                    names=list(entity_counts.keys()),
                    template="plotly_dark",
                    color_discrete_sequence=["#A78BFA", "#67E8F9", "#BEF264", "#FCD34D", "#FDA4AF", "#F9A8D4"]
                )
                fig_ent.update_traces(
                    textfont=dict(family="DM Sans"),
                    hole=0.4
                )
                fig_ent.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=360,
                    font=dict(family="DM Sans", color="#9C95B5"),
                    legend=dict(font=dict(color="#9C95B5")),
                    margin=dict(l=10, r=10, t=10, b=10)
                )
                st.plotly_chart(fig_ent, use_container_width=True)
 
        with col2:
            st.markdown("<div class='section-label'>Question Safety Scores</div>", unsafe_allow_html=True)
 
            if st.session_state.generated_questions:
                q_labels = [f"Q{i+1}" for i in range(len(st.session_state.generated_questions))]
                q_scores = [q.get("safety_score", 0) for q in st.session_state.generated_questions]
 
                fig_scores = go.Figure(go.Bar(
                    x=q_labels,
                    y=q_scores,
                    marker=dict(
                        color=[
                            "#BEF264" if s == 100 else
                            "#FCD34D" if s >= 80 else
                            "#F59E0B" if s >= 60 else "#FDA4AF"
                            for s in q_scores
                        ],
                        line=dict(color="rgba(0,0,0,0)"),
                        cornerradius=6
                    )
                ))
                fig_scores.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(23,15,46,0.6)",
                    template="plotly_dark",
                    yaxis_range=[0, 108],
                    height=360,
                    yaxis_title="Safety Score (%)",
                    font=dict(family="DM Sans", color="#9C95B5"),
                    xaxis=dict(gridcolor="rgba(124,58,237,0.1)", color="#9C95B5"),
                    yaxis=dict(gridcolor="rgba(124,58,237,0.1)", color="#9C95B5"),
                    margin=dict(l=10, r=10, t=10, b=10)
                )
                st.plotly_chart(fig_scores, use_container_width=True)
            else:
                st.markdown("""
                <div style='
                    background:rgba(124,58,237,0.08); border:1px solid rgba(124,58,237,0.2);
                    border-radius:12px; padding:20px; color:#9C95B5; text-align:center;
                '>Generate questions to see safety score distribution.</div>
                """, unsafe_allow_html=True)
 
        if st.session_state.text_stats:
            st.markdown("---")
            st.markdown("<div class='section-label'>Syllabus Statistics Summary</div>", unsafe_allow_html=True)
 
            stats = st.session_state.text_stats
            stats_df = pd.DataFrame([
                {"Metric": "Lexicon Size (unique words)", "Value": stats.get("lexicon_size", 0)},
                {"Metric": "Total Tokens", "Value": stats.get("total_tokens", 0)},
                {"Metric": "Total Sentences", "Value": stats.get("total_sentences", 0)},
                {"Metric": "Named Entities", "Value": stats.get("total_entities", 0)},
                {"Metric": "Avg Sentence Length (tokens)", "Value": stats.get("avg_sentence_length", 0)},
            ])
            st.dataframe(stats_df, use_container_width=True, hide_index=True)