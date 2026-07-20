"""
Concept Extractor Agent — Stage 2: Semantic Enrichment
Extracts Tatbestandsmerkmale (conditions) and Rechtsfolge (consequences)
from each structural node. Calls the Anthropic API for LLM-based extraction.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Dict, List, Optional
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from state import StructuralNode, ConceptNode



# ─────────────────────────────────────────────
#  Keyword-based Heuristic Extractor (offline)
# ─────────────────────────────────────────────

# German legal indicators for Tatbestandsmerkmale
CONDITION_KEYWORDS = {
    "SubjectRequirement": [
        "der schuldner", "der gläubiger", "wer", "derjenige",
        "der verbraucher", "eine person",
    ],
    "ObjectiveCondition": [
        "verletzt", "leistet nicht", "verweigert", "verstößt",
        "eintritt", "fälligkeit", "zugang",
    ],
    "SubjectiveCondition": [
        "vorsätzlich", "fahrlässig", "zu vertreten hat",
        "verschulden", "kenntnis",
    ],
    "TemporalCondition": [
        "innerhalb von", "spätestens", "nach dem kalender",
        "tagen", "frist",
    ],
}

# German legal indicators for Rechtsfolge
CONSEQUENCE_KEYWORDS = {
    "Obligation": [
        "ist verpflichtet", "hat zu", "muss", "schuldet",
        "trifft die verpflichtung",
    ],
    "Right": [
        "kann verlangen", "steht zu", "hat das recht",
        "berechtigt", "darf",
    ],
    "Sanction": [
        "haftet", "ist nichtig", "tritt die ersatzpflicht",
        "zu verzinsen", "pauschale",
    ],
    "Presumption": [
        "gilt als", "wird vermutet", "ist anzunehmen",
    ],
}

# Cross-reference pattern
VERWEIS_PATTERN = re.compile(r"§\s*\d+[a-z]?(?:\s+Abs\.\s*\d+)?")


def _detect_concept_type(text: str) -> List[Dict]:
    """
    Heuristic extraction of legal concepts from text.
    Returns list of {concept_type, sub_type, snippet}.
    """
    text_lower = text.lower()
    found = []

    for sub_type, keywords in CONDITION_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                snippet = _extract_snippet(text_lower, kw)
                found.append({
                    "concept_type": "Tatbestandsmerkmal",
                    "sub_type": sub_type,
                    "text": snippet,
                    "confidence": 0.75,
                })
                break  # one match per sub_type

    for sub_type, keywords in CONSEQUENCE_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                snippet = _extract_snippet(text_lower, kw)
                found.append({
                    "concept_type": "Rechtsfolge",
                    "sub_type": sub_type,
                    "text": snippet,
                    "confidence": 0.78,
                })
                break

    return found


def _extract_snippet(text: str, keyword: str, window: int = 80) -> str:
    """Return text window around keyword."""
    idx = text.find(keyword)
    if idx < 0:
        return keyword
    start = max(0, idx - 20)
    end = min(len(text), idx + window)
    return text[start:end].strip()


def _extract_cross_references(text: str) -> List[str]:
    """Find all § references in text."""
    return list({m.group().strip() for m in VERWEIS_PATTERN.finditer(text)})


def run_concept_extractor(
    structural_nodes: List[StructuralNode],
) -> Dict[str, Any]:
    """
    Main entry point: extract concepts from all leaf nodes.
    Only processes Absatz and Satz nodes (not headers).
    """
    concept_nodes: List[ConceptNode] = []
    cross_references: List[Dict] = []

    leaf_types = {"Absatz", "Satz"}

    for node in structural_nodes:
        if node.node_type not in leaf_types:
            continue
        if not node.text or len(node.text.strip()) < 20:
            continue

        # Heuristic concept detection
        concepts = _detect_concept_type(node.text)
        refs = _extract_cross_references(node.text)

        for c in concepts:
            cnode = ConceptNode(
                concept_id=f"CONCEPT_{uuid.uuid4().hex[:8].upper()}",
                source_node_id=node.node_id,
                concept_type=c["concept_type"],
                sub_type=c["sub_type"],
                text=c["text"],
                confidence=c["confidence"],
                cross_references=refs,
            )
            concept_nodes.append(cnode)

        # Record cross-references
        for ref in refs:
            cross_references.append({
                "source": node.node_id,
                "target": ref,
                "type": "Verweis",
            })

    return {
        "concept_nodes": concept_nodes,
        "cross_references": cross_references,
    }


def run_concept_extractor_llm(
    structural_nodes: List[StructuralNode],
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    LLM-powered concept extraction via Anthropic API.
    Falls back to heuristic if API unavailable.
    """
    try:
        import anthropic
        import yaml
        import os

        config_path = Path(__file__).parent.parent.parent / "config" / "agents.yaml"
        with open(config_path) as f:
            agent_cfg = yaml.safe_load(f)["concept_extractor_agent"]

        client = anthropic.Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))
        concept_nodes: List[ConceptNode] = []
        cross_references: List[Dict] = []

        batch = [n for n in structural_nodes if n.node_type in {"Absatz", "Satz"}]

        for node in batch[:20]:  # limit to first 20 for demo
            prompt = (
                f"Node ID: {node.node_id}\nText: {node.text}\n\n"
                "Extract legal concepts. Return JSON array."
            )
            msg = client.messages.create(
                model=agent_cfg["model"],
                max_tokens=1024,
                system=agent_cfg["system_prompt"],
                messages=[{"role": "user", "content": prompt}],
            )
            raw = msg.content[0].text
            try:
                # Strip markdown fences
                raw = re.sub(r"```(?:json)?|```", "", raw).strip()
                items = json.loads(raw)
                for item in items:
                    cnode = ConceptNode(
                        concept_id=f"CONCEPT_{uuid.uuid4().hex[:8].upper()}",
                        source_node_id=node.node_id,
                        concept_type=item.get("concept_type", "Tatbestandsmerkmal"),
                        sub_type=item.get("sub_type", "Unknown"),
                        text=item.get("text", ""),
                        confidence=item.get("confidence", 0.8),
                        cross_references=item.get("cross_references", []),
                    )
                    concept_nodes.append(cnode)
            except json.JSONDecodeError:
                pass

        return {"concept_nodes": concept_nodes, "cross_references": cross_references}

    except Exception:
        return run_concept_extractor(structural_nodes)