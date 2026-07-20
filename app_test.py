"""
Agentic Legal Knowledge Extraction System — Demo App
"""

import streamlit as st
import json
import time
import random
from streamlit_agraph import agraph, Node, Edge, Config

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LexGraph · Agentic Legal KG",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS — dark legal aesthetic, monospace accents, amber highlights
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700&family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

:root {
    --bg-primary:   #0d1117;
    --bg-card:      #161b22;
    --bg-card2:     #1c2333;
    --border:       #30363d;
    --accent-gold:  #d4a017;
    --accent-blue:  #58a6ff;
    --accent-green: #3fb950;
    --accent-red:   #f85149;
    --accent-purple:#bc8cff;
    --text-primary: #e6edf3;
    --text-muted:   #8b949e;
    --font-display: 'Playfair Display', serif;
    --font-mono:    'IBM Plex Mono', monospace;
    --font-sans:    'IBM Plex Sans', sans-serif;
}

html, body, [class*="css"] {
    font-family: var(--font-sans);
    background-color: var(--bg-primary);
    color: var(--text-primary);
}

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.5rem 2rem 2rem; max-width: 1400px; }

/* ── App header ── */
.app-header {
    display: flex; align-items: baseline; gap: 1rem;
    border-bottom: 1px solid var(--border);
    padding-bottom: 1rem; margin-bottom: 1.5rem;
}
.app-title {
    font-family: var(--font-display);
    font-size: 2rem; color: var(--accent-gold); letter-spacing: 0.02em;
}
.app-subtitle { font-size: 0.85rem; color: var(--text-muted); font-family: var(--font-mono); }

/* ── Tab bar ── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-card); border-radius: 8px; padding: 4px;
    gap: 4px; border: 1px solid var(--border);
}
.stTabs [data-baseweb="tab"] {
    background: transparent; border-radius: 6px;
    color: var(--text-muted); font-family: var(--font-mono);
    font-size: 0.8rem; padding: 6px 18px;
    border: none !important;
}
.stTabs [aria-selected="true"] {
    background: var(--accent-gold) !important;
    color: #0d1117 !important; font-weight: 600;
}
.stTabs [data-baseweb="tab-panel"] { padding-top: 1.2rem; }

/* ── Cards ── */
.card {
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 10px; padding: 1.2rem 1.4rem; margin-bottom: 1rem;
}
.card-title {
    font-family: var(--font-mono); font-size: 0.72rem;
    letter-spacing: 0.12em; color: var(--accent-gold);
    text-transform: uppercase; margin-bottom: 0.5rem;
}

/* ── Status pills ── */
.pill {
    display: inline-block; padding: 2px 10px; border-radius: 20px;
    font-family: var(--font-mono); font-size: 0.72rem; font-weight: 600;
}
.pill-green  { background: #1a3a20; color: var(--accent-green); border: 1px solid #2d6a3a; }
.pill-amber  { background: #3a2800; color: var(--accent-gold);  border: 1px solid #6a4a00; }
.pill-blue   { background: #0d2040; color: var(--accent-blue);  border: 1px solid #1a4080; }
.pill-red    { background: #3a0d0d; color: var(--accent-red);   border: 1px solid #6a1a1a; }
.pill-purple { background: #1f1040; color: var(--accent-purple);border: 1px solid #3a2080; }

/* ── Diff view ── */
.diff-block { font-family: var(--font-mono); font-size: 0.82rem; line-height: 1.8; }
.diff-add   { background: #122318; color: #56d364; padding: 0 4px; border-radius: 3px; border-left: 3px solid #3fb950; padding-left: 8px; display: block; }
.diff-del   { background: #2d1117; color: #ff7b72; padding: 0 4px; border-radius: 3px; border-left: 3px solid #f85149; padding-left: 8px; display: block; }
.diff-ctx   { color: var(--text-muted); padding-left: 11px; display: block; }

/* ── Tree nodes ── */
.tree-node {
    cursor: pointer; padding: 5px 10px; border-radius: 6px;
    font-family: var(--font-mono); font-size: 0.82rem;
    border: 1px solid var(--border); background: var(--bg-card2);
    margin: 2px 0; transition: all 0.15s;
}
.tree-node:hover { border-color: var(--accent-gold); color: var(--accent-gold); }
.tree-node-selected { border-color: var(--accent-gold) !important; color: var(--accent-gold) !important; background: #1f1800 !important; }

/* ── Score bar ── */
.score-row { display: flex; align-items: center; gap: 10px; margin: 6px 0; }
.score-label { font-family: var(--font-mono); font-size: 0.78rem; min-width: 120px; color: var(--text-muted); }
.score-bar-bg { flex: 1; height: 8px; background: var(--border); border-radius: 4px; overflow: hidden; }
.score-bar-fill { height: 100%; border-radius: 4px; }
.score-val { font-family: var(--font-mono); font-size: 0.78rem; color: var(--text-primary); min-width: 40px; text-align: right; }

/* ── Subsumption chain ── */
.sub-step {
    display: flex; align-items: flex-start; gap: 12px;
    padding: 10px 14px; border-radius: 8px;
    border: 1px solid var(--border); background: var(--bg-card2);
    margin-bottom: 8px;
}
.sub-step-icon { font-size: 1.1rem; margin-top: 2px; }
.sub-step-label { font-family: var(--font-mono); font-size: 0.7rem; color: var(--text-muted); }
.sub-step-content { font-size: 0.88rem; }

/* ── Verdict box ── */
.verdict-box {
    border: 2px solid var(--accent-gold); background: #1a1400;
    border-radius: 10px; padding: 1.2rem 1.6rem; margin-top: 1rem;
}
.verdict-label { font-family: var(--font-mono); font-size: 0.7rem; letter-spacing: 0.15em; color: var(--accent-gold); }
.verdict-text { font-size: 1.05rem; font-weight: 600; margin-top: 4px; }

/* ── Traceability log ── */
.trace-log {
    background: var(--bg-primary); border: 1px solid var(--border);
    border-radius: 8px; padding: 10px 14px;
    font-family: var(--font-mono); font-size: 0.75rem;
    color: var(--text-muted); line-height: 1.9;
}
.trace-entry { display: flex; gap: 10px; }
.trace-ts { color: var(--accent-blue); min-width: 85px; }
.trace-agent { color: var(--accent-gold); min-width: 90px; }

/* ── Source status row ── */
.source-row {
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 0; border-bottom: 1px solid var(--border);
    font-size: 0.88rem;
}
.source-name { font-weight: 500; }
.source-meta { font-family: var(--font-mono); font-size: 0.75rem; color: var(--text-muted); }

/* ── Metric card ── */
.metric-mini { text-align: center; }
.metric-num { font-family: var(--font-display); font-size: 2rem; color: var(--accent-gold); }
.metric-lbl { font-family: var(--font-mono); font-size: 0.7rem; color: var(--text-muted); margin-top: 2px; }

/* ── Streamlit overrides ── */
.stTextArea textarea, .stTextInput input {
    background: var(--bg-card) !important; border: 1px solid var(--border) !important;
    color: var(--text-primary) !important; font-family: var(--font-mono) !important;
    border-radius: 8px !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
    border-color: var(--accent-gold) !important; box-shadow: 0 0 0 2px #d4a01730 !important;
}
.stButton > button {
    background: var(--accent-gold) !important; color: #0d1117 !important;
    border: none !important; font-family: var(--font-mono) !important;
    font-weight: 600 !important; border-radius: 6px !important;
    font-size: 0.82rem !important; padding: 8px 20px !important;
}
.stButton > button:hover { filter: brightness(1.1) !important; }
.stSelectbox > div { background: var(--bg-card) !important; }
div[data-testid="stExpanderHeader"] {
    font-family: var(--font-mono); font-size: 0.82rem; color: var(--text-muted);
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Mock data — Zero-latency graph, laws, norms
# ─────────────────────────────────────────────────────────────────────────────

LAW_TREE = {
    "id": "BGB",
    "label": "BGB — Bürgerliches Gesetzbuch",
    "type": "Gesetz",
    "children": [
        {
            "id": "BGB_823",
            "label": "§ 823 BGB — Schadensersatzpflicht",
            "type": "Paragraph",
            "children": [
                {
                    "id": "BGB_823_1",
                    "label": "§ 823 Abs. 1",
                    "type": "Absatz",
                    "children": [
                        {"id": "BGB_823_1_S1", "label": "Satz 1", "type": "Satz",
                         "text": "Wer vorsätzlich oder fahrlässig das Leben, den Körper, die Gesundheit, die Freiheit, das Eigentum oder ein sonstiges Recht eines anderen widerrechtlich verletzt, ist dem anderen zum Ersatz des daraus entstehenden Schadens verpflichtet."},
                    ]
                },
                {
                    "id": "BGB_823_2",
                    "label": "§ 823 Abs. 2",
                    "type": "Absatz",
                    "children": [
                        {"id": "BGB_823_2_S1", "label": "Satz 1", "type": "Satz",
                         "text": "Die gleiche Verpflichtung trifft denjenigen, welcher gegen ein den Schutz eines anderen bezweckendes Gesetz verstößt."},
                    ]
                },
            ]
        },
        {
            "id": "BGB_985",
            "label": "§ 985 BGB — Herausgabeanspruch",
            "type": "Paragraph",
            "children": [
                {
                    "id": "BGB_985_1",
                    "label": "§ 985 Abs. 1",
                    "type": "Absatz",
                    "children": [
                        {"id": "BGB_985_1_S1", "label": "Satz 1", "type": "Satz",
                         "text": "Der Eigentümer kann von dem Besitzer die Herausgabe der Sache verlangen."},
                    ]
                }
            ]
        },
        {
            "id": "BGB_280",
            "label": "§ 280 BGB — Schadensersatz wegen Pflichtverletzung",
            "type": "Paragraph",
            "children": [
                {
                    "id": "BGB_280_1",
                    "label": "§ 280 Abs. 1",
                    "type": "Absatz",
                    "children": [
                        {"id": "BGB_280_1_S1", "label": "Satz 1", "type": "Satz",
                         "text": "Verletzt der Schuldner eine Pflicht aus dem Schuldverhältnis, so kann der Gläubiger Ersatz des hierdurch entstehenden Schadens verlangen."},
                        {"id": "BGB_280_1_S2", "label": "Satz 2", "type": "Satz",
                         "text": "Dies gilt nicht, wenn der Schuldner die Pflichtverletzung nicht zu vertreten hat."},
                    ]
                }
            ]
        },
    ]
}

SOURCES = [
    {"name": "Bundesgesetzblatt (BGBL)", "status": "LIVE", "last_check": "08.05.2026 09:14", "version": "v2026.04", "changes": 3},
    {"name": "juris Rechtsdatenbank",    "status": "LIVE", "last_check": "08.05.2026 09:14", "version": "v2026.03", "changes": 1},
    {"name": "EUR-Lex (EU Law)",         "status": "PENDING", "last_check": "08.05.2026 08:55", "version": "v2026.04", "changes": 7},
    {"name": "LandesrechtBW",            "status": "LIVE",  "last_check": "08.05.2026 09:14", "version": "v2026.02", "changes": 0},
]

DIFF_DATA = {
    "title": "§ 823 BGB · Law v1 → v2",
    "lines": [
        ("ctx", "Wer vorsätzlich oder fahrlässig das Leben, den Körper,"),
        ("ctx", "die Gesundheit, die Freiheit, das Eigentum oder ein"),
        ("del", "sonstiges Recht eines anderen widerrechtlich verletzt,"),
        ("add", "sonstiges absolutes Recht eines anderen widerrechtlich"),
        ("add", "verletzt (einschließlich digitaler Vermögenswerte),"),
        ("ctx", "ist dem anderen zum Ersatz des daraus entstehenden"),
        ("ctx", "Schadens verpflichtet."),
    ]
}

KG_NODES_DATA = [
    # Central concepts
    {"id": "rb1", "label": "Schadensersatz", "type": "Rechtsbegriff", "size": 28},
    {"id": "rb2", "label": "Eigentum",       "type": "Rechtsbegriff", "size": 22},
    {"id": "rb3", "label": "Fahrlässigkeit", "type": "Rechtsbegriff", "size": 22},
    {"id": "rb4", "label": "Pflichtverletzung","type": "Rechtsbegriff","size": 20},
    # Tatbestandsmerkmale
    {"id": "tm1", "label": "Vorsatz / Fahrlässigkeit", "type": "Tatbestandsmerkmal", "size": 18},
    {"id": "tm2", "label": "Rechtsgutsverletzung",     "type": "Tatbestandsmerkmal", "size": 18},
    {"id": "tm3", "label": "Widerrechtlichkeit",       "type": "Tatbestandsmerkmal", "size": 16},
    {"id": "tm4", "label": "Kausalität",               "type": "Tatbestandsmerkmal", "size": 16},
    {"id": "tm5", "label": "Schuldverhältnis",         "type": "Tatbestandsmerkmal", "size": 16},
    # Rechtsfolgen
    {"id": "rf1", "label": "Schadensersatzanspruch", "type": "Rechtsfolge", "size": 20},
    {"id": "rf2", "label": "Herausgabeanspruch",     "type": "Rechtsfolge", "size": 18},
    {"id": "rf3", "label": "Naturalrestitution",     "type": "Rechtsfolge", "size": 15},
    # Normen
    {"id": "n823", "label": "§ 823 BGB", "type": "Norm", "size": 24},
    {"id": "n985", "label": "§ 985 BGB", "type": "Norm", "size": 20},
    {"id": "n280", "label": "§ 280 BGB", "type": "Norm", "size": 20},
]

KG_EDGES_DATA = [
    ("n823","tm1","requires"), ("n823","tm2","requires"), ("n823","tm3","requires"),
    ("n823","tm4","requires"), ("n823","rf1","triggers"),
    ("n280","tm5","requires"), ("n280","tm4","requires"), ("n280","rf1","triggers"),
    ("n985","rb2","involves"), ("n985","rf2","triggers"),
    ("tm1","rb3","instance_of"), ("tm2","rb2","involves"),
    ("rb4","tm5","part_of"), ("rf1","rf3","sub_type"),
    ("rb1","rf1","realizes"), ("n823","rb1","relates"),
    ("n280","rb4","relates"),
]

NORMS_DB = [
    {
        "id": "n823", "ref": "§ 823 Abs. 1 BGB",
        "text": "Wer vorsätzlich oder fahrlässig das Leben, den Körper, die Gesundheit, die Freiheit, das Eigentum oder ein sonstiges Recht eines anderen widerrechtlich verletzt, ist dem anderen zum Ersatz des daraus entstehenden Schadens verpflichtet.",
        "type": "Hauptnorm", "parent": None,
        "keywords": ["Körperverletzung", "Eigentumsverletzung", "Schadensersatz", "Fahrlässigkeit", "Vorsatz", "Rechtsgut", "Verletzung", "Widerrechtlich"]
    },
    {
        "id": "n823_2", "ref": "§ 823 Abs. 2 BGB",
        "text": "Die gleiche Verpflichtung trifft denjenigen, welcher gegen ein den Schutz eines anderen bezweckendes Gesetz verstößt.",
        "type": "Ausgangsnorm", "parent": "n823",
        "keywords": ["Schutzgesetz", "Verstoß", "Verpflichtung", "Schutz"]
    },
    {
        "id": "n280", "ref": "§ 280 Abs. 1 BGB",
        "text": "Verletzt der Schuldner eine Pflicht aus dem Schuldverhältnis, so kann der Gläubiger Ersatz des hierdurch entstehenden Schadens verlangen.",
        "type": "Hauptnorm", "parent": None,
        "keywords": ["Pflichtverletzung", "Schuldverhältnis", "Schadensersatz", "Gläubiger", "Schuldner", "Vertrag"]
    },
    {
        "id": "n985", "ref": "§ 985 BGB",
        "text": "Der Eigentümer kann von dem Besitzer die Herausgabe der Sache verlangen.",
        "type": "Hauptnorm", "parent": None,
        "keywords": ["Eigentümer", "Besitzer", "Herausgabe", "Sache", "Besitz", "Eigentum"]
    },
    {
        "id": "n249", "ref": "§ 249 BGB (Naturalrestitution)",
        "text": "Wer zum Schadensersatz verpflichtet ist, hat den Zustand herzustellen, der bestehen würde, wenn der zum Ersatz verpflichtende Umstand nicht eingetreten wäre.",
        "type": "Ausgangsnorm", "parent": "n823",
        "keywords": ["Naturalrestitution", "Schadensersatz", "Wiederherstellung", "Zustand"]
    },
]

TYPE_COLORS = {
    "Rechtsbegriff":     "#58a6ff",
    "Tatbestandsmerkmal":"#3fb950",
    "Rechtsfolge":       "#d4a017",
    "Norm":              "#bc8cff",
}

# ─────────────────────────────────────────────────────────────────────────────
# Helper utilities
# ─────────────────────────────────────────────────────────────────────────────

def bm25_score(query: str, doc_keywords: list[str]) -> float:
    """Simple keyword overlap BM25 approximation for demo."""
    q_terms = set(query.lower().split())
    hits = sum(1 for k in doc_keywords if any(t in k.lower() for t in q_terms))
    return round(min(hits / max(len(doc_keywords), 1) * 1.4, 1.0), 2)

def vector_score(query: str, norm_text: str) -> float:
    """Simulated cosine similarity based on character overlap."""
    q_chars = set(query.lower())
    t_chars = set(norm_text.lower())
    overlap = len(q_chars & t_chars) / max(len(q_chars | t_chars), 1)
    # Add domain-specific boost
    legal_boosts = {
        "schaden": 0.12, "verletz": 0.10, "eigentu": 0.10,
        "herausgab": 0.08, "pflicht": 0.09, "fahrl": 0.08
    }
    boost = sum(b for k, b in legal_boosts.items() if k in query.lower() and k in norm_text.lower())
    return round(min(overlap * 3.2 + boost, 1.0), 2)

def combined_score(bm, vec):
    return round(0.45 * bm + 0.55 * vec, 2)

def retrieve_norms(query: str):
    results = []
    for norm in NORMS_DB:
        bm = bm25_score(query, norm["keywords"])
        vec = vector_score(query, norm["text"])
        cs = combined_score(bm, vec)
        results.append({**norm, "bm25": bm, "vector": vec, "combined": cs})
    return sorted(results, key=lambda x: x["combined"], reverse=True)

def build_subsumption_chain(top_norm):
    chain = []
    # Leaf norms (Ausgangsnorm)
    leaves = [n for n in NORMS_DB if n["parent"] == top_norm["id"]]
    for leaf in leaves[:2]:
        chain.append({"level": "Ausgangsnorm", "ref": leaf["ref"], "text": leaf["text"][:100] + "…",
                       "icon": "🔍", "color": "blue"})
    chain.append({"level": "Hauptnorm", "ref": top_norm["ref"], "text": top_norm["text"][:120] + "…",
                   "icon": "⚖️", "color": "gold"})
    return chain

def critic_review(query: str, norm: dict) -> dict:
    """Simulated Critic/Reviewer agent output."""
    score = norm["combined"]
    if score >= 0.5:
        verdict = "CONFIRMED"
        reasoning = f"The retrieved norm '{norm['ref']}' directly addresses the key legal elements present in the submitted facts. Tatbestandsmerkmale match confirmed."
        confidence = round(0.72 + score * 0.25, 2)
    elif score >= 0.3:
        verdict = "PARTIAL"
        reasoning = f"'{norm['ref']}' partially applies. Some Tatbestandsmerkmale are present but the Kausalitätskette requires further scrutiny. Ermessen applies."
        confidence = round(0.45 + score * 0.2, 2)
    else:
        verdict = "REJECTED"
        reasoning = f"Insufficient overlap between submitted facts and the legal conditions of '{norm['ref']}'. Alternative norms should be explored."
        confidence = round(0.2 + score * 0.1, 2)
    return {"verdict": verdict, "reasoning": reasoning, "confidence": min(confidence, 0.99)}

# ─────────────────────────────────────────────────────────────────────────────
# App header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
  <span class="app-title">⚖ LexGraph</span>
  <span class="app-subtitle">Agentic Legal Knowledge Extraction · Demo v2.1</span>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Tab navigation
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📥  Ingestion Dashboard",
    "🌲  Structural Explorer",
    "🕸  Knowledge Graph",
    "🔎  Norm-Matching Sandbox",
])

# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — Ingestion Dashboard
# ═════════════════════════════════════════════════════════════════════════════
with tab1:
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        # Source polling
        st.markdown('<div class="card-title">Source Polling Status</div>', unsafe_allow_html=True)
        for src in SOURCES:
            pill_cls = "pill-green" if src["status"] == "LIVE" else "pill-amber"
            chg_badge = f'<span class="pill pill-blue">{src["changes"]} Δ</span>' if src["changes"] else '<span class="pill pill-green">no changes</span>'
            st.markdown(f"""
<div class="source-row">
  <div>
    <div class="source-name">{src["name"]}</div>
    <div class="source-meta">Last: {src["last_check"]} · {src["version"]}</div>
  </div>
  <div style="display:flex;gap:6px;align-items:center">
    {chg_badge}
    <span class="pill {pill_cls}">{src["status"]}</span>
  </div>
</div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Ingestion metrics
        st.markdown('<div class="card-title">Pipeline Metrics</div>', unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        for col, num, lbl in [
            (m1, "2,847", "Norms Indexed"),
            (m2, "142",   "Paragraphen"),
            (m3, "11",    "Updates Today"),
            (m4, "99.2%", "Parse Success"),
        ]:
            col.markdown(f'<div class="metric-mini"><div class="metric-num">{num}</div><div class="metric-lbl">{lbl}</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Version check
        st.markdown('<div class="card-title">Version Check Queue</div>', unsafe_allow_html=True)
        for ref, ts, status_cls, status_txt in [
            ("§ 823 BGB",  "09:14:02", "pill-amber",  "DIFF DETECTED"),
            ("§ 280 BGB",  "09:14:05", "pill-green",  "UP TO DATE"),
            ("§ 985 BGB",  "09:14:07", "pill-green",  "UP TO DATE"),
            ("DSGVO Art.6","09:13:51", "pill-amber",  "DIFF DETECTED"),
            ("HGB § 343",  "09:13:44", "pill-blue",   "QUEUED"),
        ]:
            st.markdown(f"""
<div class="source-row">
  <div>
    <span style="font-family:var(--font-mono);font-size:0.85rem;">{ref}</span>
    <span style="font-family:var(--font-mono);font-size:0.72rem;color:var(--text-muted);margin-left:10px;">{ts}</span>
  </div>
  <span class="pill {status_cls}">{status_txt}</span>
</div>""", unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="card-title">⏱ Legal Time Travel — Diff View</div>', unsafe_allow_html=True)
        st.markdown(f"""
<div class="card">
  <div style="font-family:var(--font-mono);font-size:0.7rem;color:var(--text-muted);margin-bottom:10px;">
    {DIFF_DATA["title"]} &nbsp;·&nbsp;
    <span class="pill pill-red">- 1 line removed</span>&nbsp;
    <span class="pill pill-green">+ 2 lines added</span>
  </div>
  <div class="diff-block">""", unsafe_allow_html=True)

        lines_html = ""
        for kind, line in DIFF_DATA["lines"]:
            prefix = "+" if kind == "add" else ("−" if kind == "del" else " ")
            css = f"diff-{kind}"
            lines_html += f'<span class="{css}">{prefix} {line}</span>'

        st.markdown(lines_html + "</div></div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="card-title">Graph Delta — What Changed?</div>', unsafe_allow_html=True)
        st.markdown("""
<div class="card">
  <div style="font-size:0.88rem;line-height:2">
    <div>🔴 <b>Node updated:</b> <span style="font-family:var(--font-mono);color:var(--accent-gold)">rb2 · Eigentum</span> — scope broadened to include digital assets</div>
    <div>🟢 <b>Edge added:</b> <span style="font-family:var(--font-mono);color:var(--accent-gold)">n823 → rb2_digital</span> [involves]</div>
    <div>⚪ <b>Nodes unchanged:</b> <span style="font-family:var(--font-mono);color:var(--text-muted)">tm1, tm3, tm4, rf1, rf3 (+38 more)</span></div>
  </div>
</div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="card-title">Traceability Log</div>', unsafe_allow_html=True)
        st.markdown("""
<div class="trace-log">
  <div class="trace-entry"><span class="trace-ts">09:14:02</span><span class="trace-agent">PollerAgent</span><span>Fetched § 823 BGB from BGBL · SHA256: a3f1c…</span></div>
  <div class="trace-entry"><span class="trace-ts">09:14:03</span><span class="trace-agent">DiffAgent</span><span>Computed textual diff · 2 insertions, 1 deletion detected</span></div>
  <div class="trace-entry"><span class="trace-ts">09:14:04</span><span class="trace-agent">ParserAgent</span><span>Re-parsed affected Absatz · 3 nodes flagged for update</span></div>
  <div class="trace-entry"><span class="trace-ts">09:14:05</span><span class="trace-agent">ReviewerAgent</span><span>Critic confirmed: semantic change in Eigentumsbegriff scope</span></div>
  <div class="trace-entry"><span class="trace-ts">09:14:06</span><span class="trace-agent">GraphWriter</span><span>Neo4j: MERGE node rb2_digital, CREATE edge n823-[:involves]->rb2_digital</span></div>
</div>""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — Structural Explorer
# ═════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="card-title">Hierarchical Law Structure — BGB (Excerpt)</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-family:var(--font-mono);font-size:0.75rem;color:var(--text-muted);margin-bottom:1rem;">Click any node to inspect its raw text · Gesetz → Paragraph → Absatz → Satz</div>', unsafe_allow_html=True)

    if "selected_node" not in st.session_state:
        st.session_state.selected_node = None

    col_tree, col_detail = st.columns([1, 1.2], gap="large")

    with col_tree:
        type_icons = {"Gesetz": "📚", "Paragraph": "§", "Absatz": "¶", "Satz": "✦"}
        type_colors_tree = {"Gesetz": "var(--accent-gold)", "Paragraph": "var(--accent-blue)",
                            "Absatz": "var(--accent-green)", "Satz": "var(--accent-purple)"}

        def render_tree(node, depth=0):
            indent = depth * 22
            icon = type_icons.get(node["type"], "•")
            color = type_colors_tree.get(node["type"], "var(--text-primary)")
            is_sel = st.session_state.selected_node == node["id"]
            sel_cls = "tree-node-selected" if is_sel else ""

            btn_label = f"{'  ' * depth}{icon}  {node['label']}"
            if st.button(btn_label, key=f"btn_{node['id']}"):
                st.session_state.selected_node = node["id"]
                st.rerun()

            for child in node.get("children", []):
                render_tree(child, depth + 1)

        render_tree(LAW_TREE)

    with col_detail:
        # Find selected node text
        def find_node(node, nid):
            if node["id"] == nid:
                return node
            for c in node.get("children", []):
                res = find_node(c, nid)
                if res:
                    return res
            return None

        if st.session_state.selected_node:
            found = find_node(LAW_TREE, st.session_state.selected_node)
            if found:
                type_pill_map = {
                    "Gesetz": "pill-gold", "Paragraph": "pill-blue",
                    "Absatz": "pill-green", "Satz": "pill-purple"
                }
                pill_cls = {"Gesetz": "pill-amber", "Paragraph": "pill-blue",
                            "Absatz": "pill-green", "Satz": "pill-purple"}.get(found["type"], "pill-blue")
                st.markdown(f"""
<div class="card">
  <div style="display:flex;align-items:center;gap:10px;margin-bottom:12px;">
    <span class="pill {pill_cls}">{found["type"]}</span>
    <span style="font-family:var(--font-mono);font-size:0.82rem;color:var(--text-muted);">{found["id"]}</span>
  </div>
  <div style="font-size:1rem;font-weight:600;margin-bottom:10px;">{found["label"]}</div>
""", unsafe_allow_html=True)
                if "text" in found:
                    st.markdown(f"""
  <div style="background:var(--bg-primary);border-left:3px solid var(--accent-gold);
              padding:12px 16px;border-radius:0 6px 6px 0;font-size:0.9rem;line-height:1.75;
              color:var(--text-primary);">
    {found["text"]}
  </div>""", unsafe_allow_html=True)
                else:
                    child_count = len(found.get("children", []))
                    st.markdown(f"""
  <div style="color:var(--text-muted);font-size:0.88rem;">
    Contains <b style="color:var(--accent-gold)">{child_count}</b> sub-element(s).
    Click a leaf node (Satz) to read the legal text.
  </div>""", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.markdown("""
<div class="card" style="border-style:dashed;text-align:center;padding:3rem 2rem;">
  <div style="font-size:2rem;margin-bottom:8px;">🌲</div>
  <div style="font-family:var(--font-mono);font-size:0.82rem;color:var(--text-muted);">
    Select a node from the tree<br>to inspect its legal text
  </div>
</div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="card-title">Hierarchy Legend</div>', unsafe_allow_html=True)
        st.markdown("""
<div class="card" style="display:flex;gap:20px;flex-wrap:wrap;">
  <span><span class="pill pill-amber">Gesetz</span> <span style="font-size:0.8rem;color:var(--text-muted)"> — Entire law</span></span>
  <span><span class="pill pill-blue">Paragraph</span> <span style="font-size:0.8rem;color:var(--text-muted)"> — Section (§)</span></span>
  <span><span class="pill pill-green">Absatz</span> <span style="font-size:0.8rem;color:var(--text-muted)"> — Sub-section</span></span>
  <span><span class="pill pill-purple">Satz</span> <span style="font-size:0.8rem;color:var(--text-muted)"> — Sentence (leaf)</span></span>
</div>""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — Knowledge Graph
# ═════════════════════════════════════════════════════════════════════════════
with tab3:
    col_kg, col_legend = st.columns([3, 1], gap="large")

    with col_legend:
        st.markdown('<div class="card-title">Node Types</div>', unsafe_allow_html=True)
        for ntype, color in TYPE_COLORS.items():
            st.markdown(f"""
<div style="display:flex;align-items:center;gap:10px;margin:8px 0;">
  <div style="width:14px;height:14px;border-radius:50%;background:{color};flex-shrink:0;"></div>
  <span style="font-family:var(--font-mono);font-size:0.78rem;">{ntype}</span>
</div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="card-title">Graph Stats</div>', unsafe_allow_html=True)
        st.markdown(f"""
<div style="font-family:var(--font-mono);font-size:0.78rem;line-height:2.2;color:var(--text-muted);">
  Nodes: <b style="color:var(--text-primary)">{len(KG_NODES_DATA)}</b><br>
  Edges: <b style="color:var(--text-primary)">{len(KG_EDGES_DATA)}</b><br>
  Layers: <b style="color:var(--text-primary)">4</b><br>
  Source: <b style="color:var(--accent-green)">Neo4j (mocked)</b>
</div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="card-title">Filter by Type</div>', unsafe_allow_html=True)
        show_norm = st.checkbox("Normen", value=True)
        show_rb   = st.checkbox("Rechtsbegriffe", value=True)
        show_tm   = st.checkbox("Tatbestandsmerkmale", value=True)
        show_rf   = st.checkbox("Rechtsfolgen", value=True)

        type_filter = set()
        if show_norm: type_filter.add("Norm")
        if show_rb:   type_filter.add("Rechtsbegriff")
        if show_tm:   type_filter.add("Tatbestandsmerkmal")
        if show_rf:   type_filter.add("Rechtsfolge")

    with col_kg:
        st.markdown('<div class="card-title">Concept Knowledge Graph — BGB Excerpt</div>', unsafe_allow_html=True)

        filtered_nodes = [n for n in KG_NODES_DATA if n["type"] in type_filter]
        filtered_ids   = {n["id"] for n in filtered_nodes}

        nodes = [
            Node(
                id=n["id"],
                label=n["label"],
                size=n["size"],
                color=TYPE_COLORS.get(n["type"], "#8b949e"),
                font={"color": "#e6edf3", "size": 11, "face": "IBM Plex Mono"},
            )
            for n in filtered_nodes
        ]
        edges = [
            Edge(source=e[0], target=e[1], label=e[2],
                 color="#30363d", font={"color": "#8b949e", "size": 9})
            for e in KG_EDGES_DATA
            if e[0] in filtered_ids and e[1] in filtered_ids
        ]

        config = Config(
            width=780, height=480,
            directed=True,
            physics=True,
            hierarchical=False,
            nodeHighlightBehavior=True,
            highlightColor="#d4a017",
            collapsible=False,
            node={"labelProperty": "label"},
            link={"labelProperty": "label", "renderLabel": True},
        )

        agraph(nodes=nodes, edges=edges, config=config)

# ═════════════════════════════════════════════════════════════════════════════
# TAB 4 — Norm-Matching Sandbox
# ═════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="card-title">Case Facts Input</div>', unsafe_allow_html=True)

    col_inp, col_ex = st.columns([2, 1], gap="large")
    with col_inp:
        user_facts = st.text_area(
            "Enter case facts (Sachverhalt)",
            value="Der Beklagte beschädigte vorsätzlich das Fahrzeug des Klägers beim Einparken und verursachte einen Schaden von 3.200 €. Der Kläger fordert Schadensersatz.",
            height=110,
            label_visibility="collapsed",
        )
    with col_ex:
        st.markdown('<div style="font-family:var(--font-mono);font-size:0.75rem;color:var(--text-muted);line-height:1.8">Example scenarios:<br>→ Fahrzeugschaden + Vorsatz<br>→ Vertragliche Pflichtverletzung<br>→ Besitzentziehung</div>', unsafe_allow_html=True)

    run_btn = st.button("⚡  Run Norm-Matching Pipeline")

    if run_btn and user_facts.strip():
        with st.spinner("Retrieving norms…"):
            time.sleep(0.4)
            results = retrieve_norms(user_facts)

        st.markdown("<br>", unsafe_allow_html=True)

        col_scores, col_sub = st.columns([1, 1], gap="large")

        with col_scores:
            st.markdown('<div class="card-title">Retrieval Scores — BM25 + Vector Search</div>', unsafe_allow_html=True)
            for r in results:
                pill_cls = "pill-green" if r["combined"] >= 0.5 else ("pill-amber" if r["combined"] >= 0.3 else "pill-red")
                st.markdown(f"""
<div class="card" style="margin-bottom:8px;padding:10px 14px;">
  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
    <span style="font-family:var(--font-mono);font-size:0.82rem;font-weight:600;">{r["ref"]}</span>
    <span class="pill {pill_cls}">Ø {r["combined"]:.2f}</span>
  </div>
  <div class="score-row">
    <span class="score-label">BM25</span>
    <div class="score-bar-bg"><div class="score-bar-fill" style="width:{r['bm25']*100:.0f}%;background:var(--accent-blue);"></div></div>
    <span class="score-val">{r['bm25']:.2f}</span>
  </div>
  <div class="score-row">
    <span class="score-label">Vector</span>
    <div class="score-bar-bg"><div class="score-bar-fill" style="width:{r['vector']*100:.0f}%;background:var(--accent-green);"></div></div>
    <span class="score-val">{r['vector']:.2f}</span>
  </div>
  <div style="font-size:0.78rem;color:var(--text-muted);margin-top:6px;line-height:1.5">{r['text'][:90]}…</div>
</div>""", unsafe_allow_html=True)

        with col_sub:
            top = results[0]
            st.markdown('<div class="card-title">Hierarchical Subsumption Chain</div>', unsafe_allow_html=True)
            chain = build_subsumption_chain(top)
            for i, step in enumerate(chain):
                color_map = {"blue": "var(--accent-blue)", "gold": "var(--accent-gold)"}
                c = color_map.get(step["color"], "var(--text-muted)")
                st.markdown(f"""
<div class="sub-step">
  <div class="sub-step-icon">{step["icon"]}</div>
  <div>
    <div class="sub-step-label">{step["level"]}</div>
    <div class="sub-step-content" style="font-family:var(--font-mono);font-size:0.82rem;color:{c};font-weight:600;">{step["ref"]}</div>
    <div style="font-size:0.78rem;color:var(--text-muted);margin-top:3px;">{step["text"]}</div>
  </div>
</div>""", unsafe_allow_html=True)
                if i < len(chain) - 1:
                    st.markdown('<div style="text-align:center;color:var(--text-muted);font-size:1.2rem;margin:2px 0;">↓</div>', unsafe_allow_html=True)

            # Verdict
            critic = critic_review(user_facts, top)
            verdict_color = {"CONFIRMED": "var(--accent-green)", "PARTIAL": "var(--accent-gold)", "REJECTED": "var(--accent-red)"}.get(critic["verdict"], "var(--text-muted)")
            st.markdown(f"""
<div class="verdict-box">
  <div class="verdict-label">⚖ HAUPTNORM VERDICT</div>
  <div class="verdict-text" style="color:{verdict_color};">{top["ref"]} — {critic["verdict"]}</div>
  <div style="font-size:0.82rem;color:var(--text-muted);margin-top:8px;">{critic["reasoning"]}</div>
  <div style="margin-top:8px;font-family:var(--font-mono);font-size:0.72rem;color:var(--text-muted);">
    Critic confidence: <b style="color:{verdict_color}">{critic['confidence']*100:.0f}%</b>
  </div>
</div>""", unsafe_allow_html=True)

        # ── Critic Agent Loop ──────────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="card-title">🤖 Reviewer / Critic Agent Loop</div>', unsafe_allow_html=True)
        agent_logs = [
            ("RetrieverAgent", "BM25 + vector retrieval complete · top-5 norms ranked"),
            ("CriticAgent",    f"Reviewing top norm: {top['ref']} · combined score {top['combined']:.2f}"),
            ("CriticAgent",    f"Verdict: {critic['verdict']} · confidence {critic['confidence']*100:.0f}%"),
            ("ScorerAgent",    f"Hierarchical subsumption path computed · {len(chain)} steps"),
            ("ErmessenCheck",  "Discretionary clause check: no Ermessen detected in primary norm"),
        ]
        log_html = '<div class="trace-log">'
        for i, (agent, msg) in enumerate(agent_logs):
            ts = f"09:15:{14+i:02d}"
            log_html += f'<div class="trace-entry"><span class="trace-ts">{ts}</span><span class="trace-agent">{agent}</span><span>{msg}</span></div>'
        log_html += "</div>"
        st.markdown(log_html, unsafe_allow_html=True)

        # ── Human-in-the-Loop Override ─────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="card-title">👤 Human-in-the-Loop — Traceability & Override</div>', unsafe_allow_html=True)
        col_ov1, col_ov2 = st.columns([1, 1], gap="medium")
        with col_ov1:
            override_norm = st.selectbox(
                "Override primary norm",
                options=[n["ref"] for n in NORMS_DB],
                index=[n["ref"] for n in NORMS_DB].index(top["ref"]) if top["ref"] in [n["ref"] for n in NORMS_DB] else 0
            )
        with col_ov2:
            ermessen = st.selectbox("Ermessen (Discretionary) call", ["No Ermessen", "Intendiertes Ermessen", "Gerichtliches Ermessen", "Verwaltungsermessen"])
        override_reason = st.text_input("Override justification (optional)", placeholder="e.g. Specialist review: §823 Abs.2 more applicable given Schutzgesetz violation…")
        if st.button("✅  Confirm Override & Update Graph"):
            st.success(f"Override logged · Primary norm set to **{override_norm}** · Ermessen: {ermessen}")
            if override_reason:
                st.markdown(f'<div class="trace-log"><div class="trace-entry"><span class="trace-ts">MANUAL</span><span class="trace-agent">HumanReview</span><span>{override_reason}</span></div></div>', unsafe_allow_html=True)