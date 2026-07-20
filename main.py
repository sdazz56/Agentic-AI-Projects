"""CLI entry point for the Agentic Legal Knowledge Extraction app."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from src.orchestration.graph import build_pipeline_graph
from src.orchestration.state import PipelineState


ROOT = Path(__file__).parent.resolve()


def run_pipeline(law_file: str, query: str | None = None) -> PipelineState:
    initial_state: PipelineState = {
        "law_file": law_file,
        "raw_text": "",
        "query": query or "",
        "version": "v1",
        "structural_nodes": [],
        "concept_nodes": [],
        "matched_norms": [],
        "messages": [],
    }
    result = build_pipeline_graph().invoke(initial_state)

    print("Pipeline complete")
    print(f"Stage: {result.get('current_stage')}")
    print(f"Structural nodes: {len(result.get('structural_nodes', []))}")
    print(f"Concept nodes: {len(result.get('concept_nodes', []))}")
    if result.get("subsumption_result"):
        verdict = result["subsumption_result"].verdict
        print(f"Verdict: {verdict}")
    if result.get("critic_report"):
        score = result["critic_report"].quality_score
        print(f"Critic score: {score}/100")
    return result


def launch_ui() -> None:
    subprocess.run(["streamlit", "run", str(ROOT / "src" / "ui" / "app.py")], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Agentic Legal Knowledge Extraction")
    parser.add_argument("--mode", choices=["pipeline", "ui"], default="ui")
    parser.add_argument("--law-file", default=str(ROOT / "data" / "sample_law_v1.txt"))
    parser.add_argument("--query", default=None)
    args = parser.parse_args()

    if args.mode == "pipeline":
        run_pipeline(args.law_file, args.query)
    else:
        launch_ui()
