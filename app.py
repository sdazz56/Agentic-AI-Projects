"""
Streamlit UI — Legal Knowledge Extraction & Norm-Matching System
Interview-ready dashboard with 4 pipeline stages + chat interface.
"""

import json
import sys
import time
from pathlib import Path

# Ensure project root is on path
ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

try:
    import streamlit as st
except ImportError:
    raise SystemExit("Install streamlit: pip install streamlit")

from extractor import run_extractor
from concept_extractor import run_concept_extractor
from versioning import run_versioning, format_diff_for_display
from norm_matcher import run_norm_matcher, run_norm_matcher_llm
from critic import run_critic, run_critic_llm
# Backward-compat: vector_store.py may or may not expose get_vector_store.
# Provide a minimal in-memory fallback if import fails.
try:
    from vector_store import get_vector_store  # type: ignore
except Exception:

    class _FallbackVectorStore:
        def __init__(self):
            self.total_nodes = 0
            self.paragraphs = 0
            self.absätze = 0
            self.sätze = 0
            self.concept_nodes = 0

        def index_nodes(self, nodes):
            self.total_nodes = len(nodes)
            self.paragraphs = sum(1 for n in nodes if getattr(n, 'node_type', '') == 'Paragraph')
            self.absätze = sum(1 for n in nodes if getattr(n, 'node_type', '') == 'Absatz')
            self.sätze = sum(1 for n in nodes if getattr(n, 'node_type', '') == 'Satz')

        def index_concepts(self, concept_nodes):
            self.concept_nodes = len(concept_nodes)

        def get_stats(self):
            return {
                'total_nodes': self.total_nodes,
                'paragraphs': self.paragraphs,
                'absätze': self.absätze,
                'sätze': self.sätze,
                'concept_nodes': self.concept_nodes,
            }

    _GLOBAL_STORE = _FallbackVectorStore()

    def get_vector_store():
        return _GLOBAL_STORE



# ─────────────────────────────────────────────
#  Page Config
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="LexAgent — Legal AI Pipeline",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CSS Styling
# ─────────────────────────────────────────────

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=EB+Garamond:ital,wght@0,400;0,600;1,400&family=JetBrains+Mono:wght@400;500&family=Outfit:wght@300;400;500;600&display=swap');

  :root {
    --navy: #0B1F3A;
    --gold: #C9A84C;
    --gold-light: #E8C97A;
    --slate: #1E3A5F;
    --cream: #F5F0E8;
    --text-dark: #1A1A2E;
    --success: #2D6A4F;
    --warn: #B85C38;
    --mid: #4A6FA5;
  }

  html, body, [class*="css"] { font-family: 'Outfit', sans-serif; }

  /* Header */
  .lex-header {
    background: linear-gradient(135deg, #0B1F3A 0%, #1E3A5F 60%, #2A4A6F 100%);
    padding: 2rem 2.5rem 1.8rem;
    border-radius: 12px;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
  }
  .lex-header::before {
    content: "§";
    position: absolute;
    right: 2rem;
    top: -0.5rem;
    font-family: 'EB Garamond', serif;
    font-size: 9rem;
    color: rgba(201,168,76,0.12);
    line-height: 1;
  }
  .lex-header h1 {
    font-family: 'EB Garamond', serif;
    font-size: 2.2rem;
    color: #E8C97A;
    margin: 0;
    letter-spacing: 0.02em;
  }
  .lex-header p {
    color: rgba(255,255,255,0.65);
    font-size: 0.9rem;
    margin: 0.4rem 0 0;
    font-weight: 300;
  }

  /* Stage cards */
  .stage-card {
    background: white;
    border: 1px solid #E2E8F0;
    border-left: 4px solid var(--gold);
    border-radius: 8px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.75rem;
  }
  .stage-card h4 {
    margin: 0 0 0.3rem;
    font-size: 0.9rem;
    font-weight: 600;
    color: var(--navy);
  }
  .stage-card p {
    margin: 0;
    font-size: 0.8rem;
    color: #64748B;
  }

  /* Node pills */
  .node-pill {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 500;
    margin: 2px;
  }
  .pill-gesetz   { background: #1E3A5F; color: white; }
  .pill-paragraph { background: #C9A84C; color: white; }
  .pill-absatz   { background: #4A6FA5; color: white; }
  .pill-satz     { background: #E2E8F0; color: #334155; }
  .pill-amended  { background: #FEF3C7; color: #92400E; border: 1px solid #F59E0B; }

  /* Concept badges */
  .badge-tatbestand { background: #DBEAFE; color: #1E40AF; border-radius: 4px; padding: 2px 8px; font-size: 0.73rem; }
  .badge-rechtsfolge { background: #D1FAE5; color: #065F46; border-radius: 4px; padding: 2px 8px; font-size: 0.73rem; }

  /* Subsumption steps */
  .step-card {
    border-left: 3px solid;
    padding: 0.6rem 1rem;
    margin: 0.4rem 0;
    border-radius: 0 6px 6px 0;
    font-size: 0.83rem;
  }
  .step-obersatz   { border-color: #1E3A5F; background: #EFF6FF; }
  .step-definition { border-color: #C9A84C; background: #FFFBEB; }
  .step-subsumtion { border-color: #4A6FA5; background: #F0F9FF; }
  .step-ergebnis   { border-color: #2D6A4F; background: #ECFDF5; }

  /* Verdict banner */
  .verdict-yes  { background: #ECFDF5; border: 2px solid #059669; border-radius: 10px; padding: 1rem 1.5rem; }
  .verdict-no   { background: #FEF2F2; border: 2px solid #DC2626; border-radius: 10px; padding: 1rem 1.5rem; }
  .verdict-unk  { background: #FFFBEB; border: 2px solid #D97706; border-radius: 10px; padding: 1rem 1.5rem; }

  /* Quality score ring */
  .score-ring {
    width: 80px; height: 80px;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.4rem; font-weight: 700;
    margin: 0 auto;
  }

  /* Chat */
  .chat-user {
    background: #EFF6FF;
    border-radius: 12px 12px 4px 12px;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0;
    text-align: right;
    font-size: 0.87rem;
  }
  .chat-bot {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 12px 12px 12px 4px;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0;
    font-size: 0.87rem;
  }

  /* Diff colors */
  .diff-added   { background: #D1FAE5; color: #065F46; padding: 2px 4px; border-radius: 3px; }
  .diff-removed { background: #FEE2E2; color: #991B1B; padding: 2px 4px; border-radius: 3px; text-decoration: line-through; }
  .diff-equal   { color: #64748B; }

  /* Metric tiles */
  .metric-tile {
    background: white;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    border: 1px solid #E2E8F0;
    text-align: center;
  }
  .metric-tile .val { font-size: 1.8rem; font-weight: 700; color: var(--navy); }
  .metric-tile .lbl { font-size: 0.72rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.05em; }

  /* Hide Streamlit defaults */
  #MainMenu, footer { visibility: hidden; }
  .stDeployButton { display: none; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  Session State Init
# ─────────────────────────────────────────────

def _init_state():
    defaults = {
        "structural_nodes": [],
        "concept_nodes": [],
        "cross_refs": [],
        "version_diff": None,
        "subsumption_result": None,
        "critic_report": None,
        "matched_norms": [],
        "pipeline_run": False,
        "chat_history": [],
        "api_key": "",
        "use_llm": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ─────────────────────────────────────────────
#  Sidebar
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0 0.5rem;">
      <div style="font-size:2.2rem;">⚖️</div>
      <div style="font-family:'EB Garamond',serif; font-size:1.2rem; color:#0B1F3A; font-weight:600;">LexAgent</div>
      <div style="font-size:0.7rem; color:#94A3B8; margin-top:2px;">Legal Knowledge System v1.0</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    page = st.radio(
        "Navigation",
        ["🏠 Overview", "⚙️ Pipeline", "🕰️ Time Travel", "💬 Chat (Subsumption)", "📊 Evals"],
        label_visibility="collapsed",
    )

    st.divider()

    with st.expander("⚙️ Settings", expanded=False):
        api_key = st.text_input(
            "Anthropic API Key",
            type="password",
            value=st.session_state.api_key,
            help="Optional: enables LLM-powered agents",
        )
        if api_key:
            st.session_state.api_key = api_key
            st.session_state.use_llm = True

        law_version = st.selectbox("Law Version", ["v1 (2019)", "v2 (2024 — Amended)"])
        st.session_state.law_version = "v1" if "v1" in law_version else "v2"

    st.markdown("""
    <div style="margin-top:2rem; font-size:0.7rem; color:#94A3B8; text-align:center;">
      Built with LangGraph · ChromaDB · Anthropic<br>
      GitHub Codespaces · Databricks Ready
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  Helper: Run Full Pipeline
# ─────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def _load_law(version: str) -> str:
    fname = f"data/sample_law_{version}.txt"
    try:
        with open(ROOT / fname, encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "§ 1 Demo\n(1) Dies ist ein Testgesetz. Der Schuldner ist verpflichtet zu leisten."


def run_pipeline(version: str = "v1"):
    """Execute the full 4-stage pipeline and store results."""
    raw = _load_law(version)
    store = get_vector_store()

    with st.status("Running Legal AI Pipeline…", expanded=True) as status:
        st.write("📂 Stage 1: Ingestion & Structural Parsing…")
        time.sleep(0.3)
        ext_result = run_extractor(raw, version)
        nodes = ext_result["structural_nodes"]
        st.session_state.structural_nodes = nodes
        st.write(f"  ✅ {len(nodes)} structural nodes extracted")

        st.write("🧠 Stage 2: Semantic Enrichment — Concept Extraction…")
        time.sleep(0.3)
        concept_result = run_concept_extractor(nodes)
        st.session_state.concept_nodes = concept_result["concept_nodes"]
        st.session_state.cross_refs = concept_result["cross_references"]

        # Index in vector store
        store.index_nodes(nodes)
        store.index_concepts(concept_result["concept_nodes"])
        st.write(f"  ✅ {len(concept_result['concept_nodes'])} concept nodes")

        st.write("🕰️ Stage 3: Legal Time Machine (comparing v1 → v2)…")
        time.sleep(0.3)
        raw_v2 = _load_law("v2")
        diff_result = run_versioning(raw, raw_v2)
        st.session_state.version_diff = diff_result["version_diff"]
        diff = st.session_state.version_diff
        st.write(f"  ✅ {len(diff.amended_norms)} amended, {len(diff.added_norms)} added")

        status.update(label="✅ Pipeline Complete!", state="complete", expanded=False)

    st.session_state.pipeline_run = True
    st.session_state.law_raw = raw


# ─────────────────────────────────────────────
#  PAGE: Overview
# ─────────────────────────────────────────────

if "Overview" in page:
    st.markdown("""
    <div class="lex-header">
      <h1>Legal Knowledge Extraction & Norm-Matching</h1>
      <p>Agentic AI Pipeline · LangGraph · ChromaDB · Hierarchical Subsumption · Legal Time Travel</p>
    </div>
    """, unsafe_allow_html=True)

    # Architecture diagram via mermaid-like text
    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown("### 🏗️ System Architecture")
        st.markdown("""
        The pipeline consists of **four modular stages**, each implemented as a dedicated LangGraph node:
        """)

        stages = [
            ("1", "🗂️ Digital Twin — Ingestion & Parsing",
             "Loads raw statutory text → builds Structural Tree (Gesetz → § → Absatz → Satz). Every sentence receives a unique machine-readable ID."),
            ("2", "🧠 Semantic Enrichment — Concept Extraction",
             "LLM agents extract Tatbestandsmerkmale (conditions) and Rechtsfolge (consequences), turning dead text into a Living Knowledge Graph."),
            ("3", "🕰️ Legal Time Machine — Versioning",
             "Myers diff algorithm compares law versions. Only changed nodes are re-embedded. Enables evaluating past cases with historically-correct law."),
            ("4", "⚖️ Automated Subsumption — Decision Engine",
             "Hybrid BM25 + vector search retrieves relevant norms. Critic Agent performs Materielle Prüfung and scores reasoning quality 0–100."),
        ]

        for num, title, desc in stages:
            st.markdown(f"""
            <div class="stage-card">
              <h4>Stage {num}: {title}</h4>
              <p>{desc}</p>
            </div>
            """, unsafe_allow_html=True)

    with c2:
        st.markdown("### 📐 Tech Stack")
        stack = {
            "Orchestration": "LangGraph State Machine",
            "LLM": "Claude Sonnet (Anthropic)",
            "Vector DB": "ChromaDB / Pinecone",
            "Retrieval": "BM25 + TF-IDF Hybrid",
            "Diff": "Myers Algorithm",
            "UI": "Streamlit",
            "Config": "YAML (agents + tasks)",
            "CI/CD": "GitHub Actions",
            "Cloud": "Databricks / Codespaces",
        }
        for k, v in stack.items():
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;padding:5px 8px;
                        border-bottom:1px solid #F1F5F9;font-size:0.8rem;">
              <span style="color:#64748B;font-weight:500;">{k}</span>
              <span style="color:#0B1F3A;font-weight:600;">{v}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### 🗂️ Key Concepts")
        for label, kind in [
            ("Tatbestandsmerkmal", "badge-tatbestand"),
            ("Rechtsfolge", "badge-rechtsfolge"),
        ]:
            st.markdown(f'<span class="{kind}">{label}</span>', unsafe_allow_html=True)

    st.divider()
    st.markdown("### 🔑 Hierarchy Parsing Example")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown('<span class="node-pill pill-gesetz">Gesetz (Law)</span><br><small>Root node — entire statute</small>', unsafe_allow_html=True)
    with col2:
        st.markdown('<span class="node-pill pill-paragraph">Paragraph §</span><br><small>§ 280 BGB</small>', unsafe_allow_html=True)
    with col3:
        st.markdown('<span class="node-pill pill-absatz">Absatz (Abs.)</span><br><small>§ 280 Abs. 1</small>', unsafe_allow_html=True)
    with col4:
        st.markdown('<span class="node-pill pill-satz">Satz (Sentence)</span><br><small>§ 280 Abs. 1 Satz 1</small>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  PAGE: Pipeline
# ─────────────────────────────────────────────

elif "Pipeline" in page:
    st.markdown("## ⚙️ Pipeline Execution")

    version = st.session_state.get("law_version", "v1")

    if st.button("▶ Run Full Pipeline", type="primary", use_container_width=True):
        run_pipeline(version)

    if st.session_state.pipeline_run:
        nodes = st.session_state.structural_nodes
        concepts = st.session_state.concept_nodes
        store = get_vector_store()
        stats = store.get_stats()

        # Metrics row
        m_cols = st.columns(5)
        tiles = [
            (stats["total_nodes"], "Total Nodes"),
            (stats["paragraphs"], "Paragraphs §"),
            (stats["absätze"], "Absätze"),
            (stats["sätze"], "Sätze"),
            (stats["concept_nodes"], "Concepts"),
        ]
        for col, (val, lbl) in zip(m_cols, tiles):
            with col:
                st.markdown(f"""
                <div class="metric-tile">
                  <div class="val">{val}</div>
                  <div class="lbl">{lbl}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Stage tabs
        t1, t2, t3 = st.tabs(["🗂️ Structural Nodes", "🧠 Concept Nodes", "📊 Cross-References"])

        with t1:
            st.markdown("#### Hierarchy Tree")
            type_colors = {
                "Gesetz": "pill-gesetz",
                "Paragraph": "pill-paragraph",
                "Absatz": "pill-absatz",
                "Satz": "pill-satz",
            }
            for node in nodes[:40]:
                indent = "&nbsp;" * (node.depth * 4)
                pill_class = type_colors.get(node.node_type, "pill-satz")
                amended_tag = '<span class="node-pill pill-amended">AMENDED</span>' if node.is_amended else ""
                st.markdown(
                    f"{indent}"
                    f'<span class="node-pill {pill_class}">{node.node_type}</span> '
                    f'<code style="font-size:0.75rem;color:#475569;">{node.node_id}</code> '
                    f'{amended_tag} '
                    f'<span style="font-size:0.8rem;color:#334155;">{node.text[:80]}</span>',
                    unsafe_allow_html=True,
                )

            if len(nodes) > 40:
                st.caption(f"Showing 40 of {len(nodes)} nodes")

        with t2:
            st.markdown("#### Extracted Legal Concepts")
            tatbestand = [c for c in concepts if c.concept_type == "Tatbestandsmerkmal"]
            rechtsfolge = [c for c in concepts if c.concept_type == "Rechtsfolge"]

            c_col1, c_col2 = st.columns(2)
            with c_col1:
                st.markdown(f"**Tatbestandsmerkmale** ({len(tatbestand)})")
                for c in tatbestand[:10]:
                    st.markdown(
                        f'<span class="badge-tatbestand">{c.sub_type}</span> '
                        f'<small style="color:#475569;">{c.source_node_id}</small><br>'
                        f'<span style="font-size:0.8rem;">{c.text[:90]}</span>',
                        unsafe_allow_html=True,
                    )
                    st.markdown("---")

            with c_col2:
                st.markdown(f"**Rechtsfolgen** ({len(rechtsfolge)})")
                for c in rechtsfolge[:10]:
                    st.markdown(
                        f'<span class="badge-rechtsfolge">{c.sub_type}</span> '
                        f'<small style="color:#475569;">{c.source_node_id}</small><br>'
                        f'<span style="font-size:0.8rem;">{c.text[:90]}</span>',
                        unsafe_allow_html=True,
                    )
                    st.markdown("---")

        with t3:
            st.markdown("#### Cross-References (Verweise)")
            refs = st.session_state.cross_refs
            if refs:
                for ref in refs[:20]:
                    st.markdown(
                        f'<span style="font-size:0.82rem;">'
                        f'<code>{ref["source"]}</code> → '
                        f'<code style="color:#C9A84C;">{ref["target"]}</code>'
                        f'</span>',
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No cross-references found in corpus.")

    else:
        st.info("⬆️ Click 'Run Full Pipeline' to execute all four stages.")

# ─────────────────────────────────────────────
#  PAGE: Time Travel
# ─────────────────────────────────────────────

elif "Time Travel" in page:
    st.markdown("## 🕰️ Legal Time Machine")
    st.markdown("""
    Compare law versions to see exactly what changed.
    **Legal Time Travel** lets you evaluate a case under historically-applicable law.
    """)

    if not st.session_state.pipeline_run:
        st.warning("Run the pipeline first (⚙️ Pipeline tab).")
    else:
        diff = st.session_state.version_diff
        if not diff:
            st.error("Version diff not available.")
        else:
            # Summary cards
            d_cols = st.columns(4)
            summary = [
                (len(diff.added_norms), "➕ Added", "#ECFDF5", "#059669"),
                (len(diff.deleted_norms), "➖ Deleted", "#FEF2F2", "#DC2626"),
                (len(diff.amended_norms), "✏️ Amended", "#FFFBEB", "#D97706"),
                (len(diff.unchanged_norms), "✔ Unchanged", "#EFF6FF", "#3B82F6"),
            ]
            for col, (val, lbl, bg, color) in zip(d_cols, summary):
                with col:
                    st.markdown(f"""
                    <div style="background:{bg};border-radius:8px;padding:0.8rem;text-align:center;border:1px solid {color}30;">
                      <div style="font-size:2rem;font-weight:700;color:{color};">{val}</div>
                      <div style="font-size:0.8rem;color:#64748B;">{lbl}</div>
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            if diff.amended_norms:
                st.markdown("### ✏️ Amendment Details")
                for change in diff.amended_norms:
                    impact = change["impact_level"]
                    impact_colors = {"critical": "#DC2626", "significant": "#D97706", "minor": "#059669"}
                    color = impact_colors.get(impact, "#64748B")

                    with st.expander(
                        f"[{impact.upper()}] {change['node_id']} — Similarity: {change['similarity']:.1%}"
                    ):
                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.markdown("**v1 (2019)**")
                            st.markdown(
                                f'<div style="background:#FEF2F2;padding:0.75rem;border-radius:6px;'
                                f'font-size:0.8rem;font-family:\'JetBrains Mono\',monospace;">'
                                f'{change["old_text"][:300]}</div>',
                                unsafe_allow_html=True,
                            )
                        with col_b:
                            st.markdown("**v2 (2024 — Amended)**")
                            st.markdown(
                                f'<div style="background:#ECFDF5;padding:0.75rem;border-radius:6px;'
                                f'font-size:0.8rem;font-family:\'JetBrains Mono\',monospace;">'
                                f'{change["new_text"][:300]}</div>',
                                unsafe_allow_html=True,
                            )

                        st.markdown("**Diff (sentence-level)**")
                        for d in change.get("diff", [])[:6]:
                            css_class = f"diff-{d['type']}"
                            st.markdown(
                                f'<span class="{css_class}">{d["content"][:120]}</span><br>',
                                unsafe_allow_html=True,
                            )

                        retro = "⚠️ Yes — affects past cases" if change.get("retroactivity") else "✅ No"
                        st.markdown(f"**Retroactivity:** {retro}")

            if diff.added_norms:
                st.markdown("### ➕ Added Norms (v2 only)")
                for nid in diff.added_norms:
                    st.markdown(f'<span class="node-pill pill-paragraph">NEW</span> <code>{nid}</code>', unsafe_allow_html=True)

            st.markdown("### 🗃️ Knowledge Graph Update Plan")
            for op in diff.update_plan[:12]:
                icon = {"INSERT": "➕", "ARCHIVE": "🗄️", "UPDATE_EMBEDDING": "🔄"}.get(op["op"], "•")
                st.markdown(
                    f'{icon} `{op["op"]}` → **{op["node_id"]}** — _{op["reason"]}_',
                    unsafe_allow_html=True,
                )

# ─────────────────────────────────────────────
#  PAGE: Chat (Subsumption)
# ─────────────────────────────────────────────

elif "Chat" in page:
    st.markdown("## 💬 Materielle Prüfung — Subsumption Chat")
    st.markdown("""
    Enter a **Sachverhalt** (fact pattern) to receive a full Hierarchical Subsumption
    with Materielle Prüfung by the Critic Agent.
    """)

    if not st.session_state.pipeline_run:
        st.warning("Run the pipeline first (⚙️ Pipeline tab) to load norms.")
        with st.expander("Quick-start: Run pipeline now"):
            if st.button("Run Pipeline", type="primary"):
                run_pipeline()

    # Example queries
    st.markdown("**💡 Example Sachverhalte:**")
    ex_col1, ex_col2, ex_col3 = st.columns(3)
    examples = [
        "Käufer K hat eine Rechnung am 1.3.2024 erhalten. Er hat bis zum 1.4.2024 nicht gezahlt. Kommt K in Verzug?",
        "Verkäufer V verletzt eine vertragliche Pflicht. Kann Käufer K Schadensersatz verlangen?",
        "Schulze fährt fahrlässig in das Auto von Müller. Müller erleidet einen Schaden. Was sind die Ansprüche?",
    ]
    for col, ex in zip([ex_col1, ex_col2, ex_col3], examples):
        with col:
            if st.button(ex[:45] + "…", key=f"ex_{ex[:20]}", use_container_width=True):
                st.session_state._prefill_query = ex

    # Chat display
    st.markdown("---")
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f'<div class="chat-user">👤 {msg["content"]}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="chat-bot">⚖️ {msg["content"]}</div>', unsafe_allow_html=True)

    # Input
    prefill = st.session_state.pop("_prefill_query", "")
    query = st.text_area(
        "Sachverhalt eingeben:",
        value=prefill,
        height=100,
        placeholder="Beschreiben Sie den Sachverhalt…",
    )

    target_date = st.text_input(
        "Legal Time Travel — Target Date (optional)",
        placeholder="e.g. 2019-06-01 — evaluate under that era's law",
    )

    if st.button("⚖️ Analyse ausführen", type="primary", use_container_width=True):
        if not query.strip():
            st.warning("Bitte Sachverhalt eingeben.")
        else:
            st.session_state.chat_history.append({"role": "user", "content": query})

            nodes = st.session_state.structural_nodes
            concepts = st.session_state.concept_nodes

            if not nodes:
                # Auto-run pipeline
                run_pipeline()
                nodes = st.session_state.structural_nodes
                concepts = st.session_state.concept_nodes

            with st.spinner("Subsumtion wird durchgeführt…"):
                if st.session_state.use_llm and st.session_state.api_key:
                    match_result = run_norm_matcher_llm(
                        query, nodes, concepts,
                        target_date=target_date or None,
                        api_key=st.session_state.api_key,
                    )
                else:
                    match_result = run_norm_matcher(
                        query, nodes, concepts,
                        target_date=target_date or None,
                    )

                result = match_result["subsumption_result"]
                critic_result = run_critic(result, nodes, query)
                report = critic_result["critic_report"]

                st.session_state.subsumption_result = result
                st.session_state.critic_report = report
                st.session_state.matched_norms = match_result["matched_norms"]

                bot_reply = f"**Ergebnis:** {result.verdict} (Konfidenz: {result.confidence:.0%}) | Qualitätsscore: {report.quality_score:.0f}/100"
                st.session_state.chat_history.append({"role": "bot", "content": bot_reply})

            st.rerun()

    # Show full analysis if available
    if st.session_state.subsumption_result:
        result = st.session_state.subsumption_result
        report = st.session_state.critic_report

        st.markdown("---")
        st.markdown("### 📋 Vollständige Subsumtionsanalyse")

        # Verdict banner
        if "ja" in result.verdict.lower() or "besteht" in result.verdict.lower():
            banner_cls = "verdict-yes"
            icon = "✅"
        elif "nein" in result.verdict.lower():
            banner_cls = "verdict-no"
            icon = "❌"
        else:
            banner_cls = "verdict-unk"
            icon = "⚠️"

        st.markdown(f"""
        <div class="{banner_cls}">
          <h3 style="margin:0;">{icon} {result.verdict}</h3>
          <p style="margin:0.3rem 0 0;opacity:0.8;">
            Konfidenz: {result.confidence:.0%} &nbsp;|&nbsp;
            Zitierte Normen: {', '.join(result.cited_norms[:5])}
          </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Reasoning chain
        r_col, c_col = st.columns([3, 2])

        with r_col:
            st.markdown("#### Subsumtionskette")
            step_cls = {
                "Obersatz": "step-obersatz",
                "Definition": "step-definition",
                "Subsumtion": "step-subsumtion",
                "Ergebnis": "step-ergebnis",
            }
            for step in result.reasoning_chain:
                cls = step_cls.get(step.get("type", ""), "step-card")
                label = step.get("type", "Step")
                norm = step.get("norm_id", step.get("element", ""))
                text = step.get("analysis", "")
                st.markdown(f"""
                <div class="step-card {cls}">
                  <strong>{label}</strong>
                  {f'<code style="font-size:0.73rem;margin-left:8px;">{norm}</code>' if norm else ''}
                  <br><span style="color:#475569;">{text[:150]}</span>
                </div>
                """, unsafe_allow_html=True)

            if result.open_questions:
                st.markdown("**⚠️ Offene Fragen:**")
                for q in result.open_questions:
                    st.warning(q)

        with c_col:
            st.markdown("#### Materielle Prüfung — Critic Report")

            # Quality score ring
            score = report.quality_score
            ring_color = "#059669" if score >= 80 else "#D97706" if score >= 65 else "#DC2626"
            st.markdown(f"""
            <div class="score-ring" style="border:6px solid {ring_color};color:{ring_color};">
              {score:.0f}
            </div>
            <p style="text-align:center;font-size:0.75rem;color:#64748B;margin-top:4px;">Quality Score</p>
            """, unsafe_allow_html=True)

            # Dimension bars
            dims = [
                ("Completeness", report.completeness),
                ("Correctness", report.correctness),
                ("Consistency", report.consistency),
                ("Citation", report.citation_accuracy),
            ]
            for dim, val in dims:
                bar_color = "#059669" if val >= 75 else "#D97706" if val >= 55 else "#DC2626"
                st.markdown(f"""
                <div style="margin:6px 0;">
                  <div style="display:flex;justify-content:space-between;font-size:0.78rem;">
                    <span>{dim}</span><span style="color:{bar_color};font-weight:600;">{val}</span>
                  </div>
                  <div style="background:#E2E8F0;border-radius:4px;height:6px;">
                    <div style="background:{bar_color};width:{val}%;height:100%;border-radius:4px;"></div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown(f"<br>**{report.recommendation}**", unsafe_allow_html=True)

            if report.error_sources:
                st.markdown("**Fehlerquellen:**")
                for err in report.error_sources:
                    st.markdown(f"• {err}", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  PAGE: Evals
# ─────────────────────────────────────────────

elif "Evals" in page:
    st.markdown("## 📊 Automated Evals — Reasoning Accuracy")

    eval_cases = [
        {
            "id": "TC-001",
            "sachverhalt": "Schuldner S zahlt eine fällige Rechnung von EUR 5.000 nicht. Gläubiger G hat gemahnt.",
            "expected_verdict": "Ja",
            "expected_norms": ["§286", "§288"],
            "category": "Verzug",
        },
        {
            "id": "TC-002",
            "sachverhalt": "Unternehmer U verletzt eine vertragliche Pflicht. Vertragspartner V erleidet EUR 10.000 Schaden.",
            "expected_verdict": "Ja",
            "expected_norms": ["§280"],
            "category": "Schadensersatz",
        },
        {
            "id": "TC-003",
            "sachverhalt": "Fahrer F fährt fahrlässig in ein geparktes Auto. Eigentümer E fragt nach Schadensersatz.",
            "expected_verdict": "Ja",
            "expected_norms": ["§823"],
            "category": "Deliktsrecht",
        },
    ]

    if st.button("▶ Run Evals", type="primary"):
        if not st.session_state.pipeline_run:
            run_pipeline()

        nodes = st.session_state.structural_nodes
        concepts = st.session_state.concept_nodes

        results_data = []
        progress = st.progress(0)

        for i, case in enumerate(eval_cases):
            result = run_norm_matcher(case["sachverhalt"], nodes, concepts)
            critic = run_critic(result["subsumption_result"], nodes, case["sachverhalt"])

            sub = result["subsumption_result"]
            crit = critic["critic_report"]

            actual_verdict = "Ja" if "ja" in sub.verdict.lower() else "Nein"
            verdict_match = actual_verdict == case["expected_verdict"]
            norm_recall = len(
                set(case["expected_norms"]) & set(sub.cited_norms)
            ) / len(case["expected_norms"])

            results_data.append({
                "id": case["id"],
                "category": case["category"],
                "verdict_match": verdict_match,
                "norm_recall": norm_recall,
                "critic_score": crit.quality_score,
                "sub": sub,
            })
            progress.progress((i + 1) / len(eval_cases))

        st.success("Evals complete!")

        # Summary
        avg_score = sum(r["critic_score"] for r in results_data) / len(results_data)
        avg_recall = sum(r["norm_recall"] for r in results_data) / len(results_data)
        verdict_acc = sum(r["verdict_match"] for r in results_data) / len(results_data)

        e_cols = st.columns(3)
        metrics = [
            (f"{verdict_acc:.0%}", "Verdict Accuracy"),
            (f"{avg_recall:.0%}", "Norm Recall @2"),
            (f"{avg_score:.0f}/100", "Avg Critic Score"),
        ]
        for col, (val, lbl) in zip(e_cols, metrics):
            with col:
                st.markdown(f"""
                <div class="metric-tile">
                  <div class="val">{val}</div>
                  <div class="lbl">{lbl}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        for r in results_data:
            verdict_icon = "✅" if r["verdict_match"] else "❌"
            with st.expander(f"{verdict_icon} {r['id']} — {r['category']} | Critic: {r['critic_score']:.0f}"):
                c1, c2 = st.columns(2)
                with c1:
                    st.metric("Norm Recall", f"{r['norm_recall']:.0%}")
                    st.metric("Verdict Match", "✅ Yes" if r["verdict_match"] else "❌ No")
                with c2:
                    st.metric("Critic Score", f"{r['critic_score']:.0f}/100")
                    st.metric("Cited Norms", len(r["sub"].cited_norms))
    else:
        st.info("Click 'Run Evals' to execute all test cases and measure pipeline accuracy.")

        st.markdown("### 📋 Test Cases")
        for case in eval_cases:
            st.markdown(f"""
            **{case['id']}** — *{case['category']}*
            > {case['sachverhalt']}

            Expected: `{case['expected_verdict']}` via `{', '.join(case['expected_norms'])}`
            ---
            """)