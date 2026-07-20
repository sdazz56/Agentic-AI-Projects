"""
LangGraph Pipeline Graph — Orchestrates all four pipeline stages.
Builds a state machine: Ingest → Extract → Version → Match → Critic
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from typing import Any, Dict

# LangGraph imports (graceful fallback for demo without install)
try:
    from langgraph.graph import StateGraph, END
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False

from src.orchestration.state import PipelineState
from src.agents.extractor import run_extractor
from src.agents.concept_extractor import run_concept_extractor
from src.agents.norm_matcher import run_norm_matcher
from src.agents.critic import run_critic
from src.agents.versioning import run_versioning


# ─────────────────────────────────────────────
#  Node Functions (one per pipeline stage)
# ─────────────────────────────────────────────

def ingest_node(state: PipelineState) -> PipelineState:
    """Stage 1 — Load raw text and run structural extraction."""
    print("[Stage 1] Ingestion & Structural Parsing...")
    law_file = state.get("law_file", "data/sample_law_v1.txt")

    # Load raw text if not already set
    if not state.get("raw_text"):
        try:
            with open(law_file, "r", encoding="utf-8") as f:
                state["raw_text"] = f.read()
        except FileNotFoundError:
            state["raw_text"] = "§ 1 Demo\n(1) Dies ist ein Testgesetz."

    result = run_extractor(state["raw_text"], state.get("version", "v1"))
    state["structural_nodes"] = result["structural_nodes"]
    state["hierarchy_tree"] = result["hierarchy_tree"]
    state["current_stage"] = "stage_1_complete"
    print(f"  ✓ Extracted {len(state['structural_nodes'])} structural nodes")
    return state


def enrich_node(state: PipelineState) -> PipelineState:
    """Stage 2 — Extract legal concepts from structural nodes."""
    print("[Stage 2] Semantic Enrichment — Concept Extraction...")
    result = run_concept_extractor(state["structural_nodes"])
    state["concept_nodes"] = result["concept_nodes"]
    state["cross_references"] = result["cross_references"]
    state["current_stage"] = "stage_2_complete"
    print(f"  ✓ Extracted {len(state['concept_nodes'])} concept nodes")
    return state


def version_node(state: PipelineState) -> PipelineState:
    """Stage 3 — Legal Time Travel versioning (optional)."""
    print("[Stage 3] Legal Time Machine — Version Comparison...")
    if state.get("raw_text_v2"):
        result = run_versioning(
            state["raw_text"],
            state["raw_text_v2"],
        )
        state["version_diff"] = result["version_diff"]
        print(f"  ✓ {len(result['version_diff'].amended_norms)} norms amended")
    else:
        print("  ℹ  No v2 provided — skipping version diff")
        state["version_diff"] = None
    state["current_stage"] = "stage_3_complete"
    return state


def match_node(state: PipelineState) -> PipelineState:
    """Stage 4a — Norm retrieval and Hierarchical Subsumption."""
    print("[Stage 4] Automated Subsumption — Norm Matching...")
    query = state.get("query", "")
    if not query:
        print("  ℹ  No query provided — skipping subsumption")
        state["current_stage"] = "stage_4_skipped"
        return state

    result = run_norm_matcher(
        query=query,
        structural_nodes=state["structural_nodes"],
        concept_nodes=state["concept_nodes"],
        target_date=state.get("target_date"),
    )
    state["matched_norms"] = result["matched_norms"]
    state["subsumption_result"] = result["subsumption_result"]
    state["current_stage"] = "stage_4_complete"
    print(f"  ✓ Verdict: {state['subsumption_result'].verdict}")
    return state


def critic_node(state: PipelineState) -> PipelineState:
    """Stage 4b — Materielle Prüfung by the Critic Agent."""
    print("[Critic] Running Materielle Prüfung...")
    if not state.get("subsumption_result"):
        state["current_stage"] = "critic_skipped"
        return state

    result = run_critic(
        subsumption_result=state["subsumption_result"],
        structural_nodes=state["structural_nodes"],
        query=state.get("query", ""),
    )
    state["critic_report"] = result["critic_report"]
    print(f"  ✓ Quality Score: {state['critic_report'].quality_score:.0f}/100")
    return state


def should_run_query(state: PipelineState) -> str:
    """Router — decide whether to run subsumption or skip."""
    if state.get("query"):
        return "match"
    return "end"


# ─────────────────────────────────────────────
#  Graph Assembly
# ─────────────────────────────────────────────

def build_pipeline_graph():
    """Assemble and compile the LangGraph state machine."""
    if not LANGGRAPH_AVAILABLE:
        # Return a simple sequential fallback runner
        return _FallbackPipeline()

    graph = StateGraph(PipelineState)

    # Add nodes
    graph.add_node("ingest", ingest_node)
    graph.add_node("enrich", enrich_node)
    graph.add_node("version", version_node)
    graph.add_node("match", match_node)
    graph.add_node("critic", critic_node)

    # Define edges (linear pipeline)
    graph.set_entry_point("ingest")
    graph.add_edge("ingest", "enrich")
    graph.add_edge("enrich", "version")
    graph.add_conditional_edges(
        "version",
        should_run_query,
        {"match": "match", "end": END},
    )
    graph.add_edge("match", "critic")
    graph.add_edge("critic", END)

    return graph.compile()


class _FallbackPipeline:
    """Simple sequential pipeline when LangGraph is not installed."""

    def invoke(self, state: PipelineState) -> PipelineState:
        for node_fn in [ingest_node, enrich_node, version_node, match_node, critic_node]:
            try:
                state = node_fn(state)
            except Exception as e:
                print(f"  ⚠ Node error ({node_fn.__name__}): {e}")
        return state