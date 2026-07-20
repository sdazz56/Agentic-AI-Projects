"""
Critic Agent — Materielle Prüfung (Substantive Review)
Scores the subsumption result across five quality dimensions.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from state import CriticReport, StructuralNode, SubsumptionResult



# ─────────────────────────────────────────────
#  Heuristic Scoring Rules
# ─────────────────────────────────────────────

def _score_completeness(
    result: SubsumptionResult,
    nodes: List[StructuralNode],
    query: str,
) -> int:
    """Check if all relevant §§ were considered."""
    score = 60

    # Bonus: at least 2 norms cited
    if len(result.cited_norms) >= 2:
        score += 15
    # Bonus: no open questions
    if not result.open_questions:
        score += 15
    # Bonus: reasoning chain has all 4 steps
    step_types = {step.get("type") for step in result.reasoning_chain}
    if {"Obersatz", "Definition", "Subsumtion", "Ergebnis"}.issubset(step_types):
        score += 10

    return min(score, 100)


def _score_correctness(result: SubsumptionResult) -> int:
    """Check logical validity of the subsumption."""
    score = 65
    chain = result.reasoning_chain

    # Has Obersatz?
    if any(s.get("type") == "Obersatz" for s in chain):
        score += 10
    # Has concrete norm text?
    if any(s.get("norm_text") for s in chain):
        score += 10
    # Confidence above threshold?
    if result.confidence >= 0.75:
        score += 10
    # Verdict is concrete?
    if result.verdict and "unklar" not in result.verdict.lower():
        score += 5

    return min(score, 100)


def _score_consistency(result: SubsumptionResult) -> int:
    """Check that verdict follows from reasoning."""
    score = 70
    last_step = None
    for step in reversed(result.reasoning_chain):
        if step.get("type") == "Ergebnis":
            last_step = step
            break

    if last_step and "anspruch" in last_step.get("analysis", "").lower():
        if "ja" in result.verdict.lower() or "besteht" in result.verdict.lower():
            score += 20   # Ergebnis consistent with verdict
    elif last_step:
        score += 5        # Has Ergebnis but may be inconsistent

    # Chain length bonus
    if len(result.reasoning_chain) >= 6:
        score += 10

    return min(score, 100)


def _score_citation(result: SubsumptionResult, nodes: List[StructuralNode]) -> int:
    """Check that cited norms actually exist in the corpus."""
    if not result.cited_norms:
        return 40

    existing_ids = {n.node_id for n in nodes}
    valid = sum(1 for nid in result.cited_norms if nid in existing_ids)
    ratio = valid / len(result.cited_norms)
    base = 50 + int(ratio * 45)
    return min(base + 5, 100)  # +5 for having citations at all


def _collect_errors(
    completeness: int,
    correctness: int,
    consistency: int,
    citation: int,
    result: SubsumptionResult,
) -> List[str]:
    errors = []
    if completeness < 70:
        errors.append("Unvollständige Normenauswahl — relevante §§ möglicherweise übersehen")
    if correctness < 70:
        errors.append("Subsumtionsfehler — logische Schritte unvollständig")
    if consistency < 70:
        errors.append("Widerspruch zwischen Begründung und Ergebnis")
    if citation < 60:
        errors.append("Zitierfehler — Normen nicht im Korpus verifizierbar")
    if result.open_questions:
        errors.append(f"Offene Fragen: {'; '.join(result.open_questions[:2])}")
    return errors


# ─────────────────────────────────────────────
#  Main Entry Point
# ─────────────────────────────────────────────

def run_critic(
    subsumption_result: SubsumptionResult,
    structural_nodes: List[StructuralNode],
    query: str,
) -> Dict[str, Any]:
    """
    Run the Critic Agent heuristic scoring.
    """
    completeness = _score_completeness(subsumption_result, structural_nodes, query)
    correctness = _score_correctness(subsumption_result)
    consistency = _score_consistency(subsumption_result)
    citation = _score_citation(subsumption_result, structural_nodes)

    # Weighted quality score
    quality = (
        completeness * 0.25
        + correctness * 0.30
        + consistency * 0.25
        + citation * 0.20
    )

    errors = _collect_errors(completeness, correctness, consistency, citation, subsumption_result)

    if quality >= 85:
        recommendation = "Analyse entspricht den Anforderungen der materiellen Prüfung."
    elif quality >= 70:
        recommendation = "Analyse ist ausreichend. Verbesserungen empfohlen."
    else:
        recommendation = "Erhebliche Mängel — Analyse muss überarbeitet werden."

    report = CriticReport(
        quality_score=round(quality, 1),
        completeness=completeness,
        correctness=correctness,
        consistency=consistency,
        citation_accuracy=citation,
        error_sources=errors,
        recommendation=recommendation,
    )

    return {"critic_report": report}


def run_critic_llm(
    subsumption_result: SubsumptionResult,
    structural_nodes: List[StructuralNode],
    query: str,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """LLM-powered Critic via Anthropic API. Falls back to heuristic."""
    try:
        import anthropic
        import yaml
        import os

        config_path = Path(__file__).parent.parent.parent / "config" / "agents.yaml"
        with open(config_path) as f:
            agent_cfg = yaml.safe_load(f)["critic_agent"]

        client = anthropic.Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))

        analysis_str = json.dumps(
            {
                "verdict": subsumption_result.verdict,
                "reasoning_chain": subsumption_result.reasoning_chain[:5],
                "cited_norms": subsumption_result.cited_norms,
            },
            ensure_ascii=False,
        )

        prompt = (
            f"SACHVERHALT: {query}\n\n"
            f"SUBSUMTIONSANALYSE:\n{analysis_str}\n\n"
            "Bewerte die Qualität. Antworte NUR mit JSON."
        )

        msg = client.messages.create(
            model=agent_cfg["model"],
            max_tokens=1024,
            system=agent_cfg["system_prompt"],
            messages=[{"role": "user", "content": prompt}],
        )
        raw = re.sub(r"```(?:json)?|```", "", msg.content[0].text).strip()
        data = json.loads(raw)

        report = CriticReport(
            quality_score=float(data.get("quality_score", 75)),
            completeness=int(data.get("completeness", 70)),
            correctness=int(data.get("correctness", 70)),
            consistency=int(data.get("consistency", 70)),
            citation_accuracy=int(data.get("citation", 70)),
            error_sources=data.get("fehlerquellen", []),
            recommendation=data.get("recommendation", ""),
        )
        return {"critic_report": report}

    except Exception:
        return run_critic(subsumption_result, structural_nodes, query)