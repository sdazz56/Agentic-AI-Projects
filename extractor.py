"""
Extractor Agent — Stage 1: Structural Parsing
Parses raw legal text into a Gesetz → § → Absatz → Satz hierarchy.
Uses regex-based parsing for structure, then optionally calls the LLM
for disambiguation and metadata enrichment.
"""

from __future__ import annotations

import re
import json
from typing import Any, Dict, List, Optional, Tuple
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from state import StructuralNode



# ─────────────────────────────────────────────
#  Regex Patterns for German Legal Text
# ─────────────────────────────────────────────

PARAGRAPH_PATTERN = re.compile(
    r"(§\s*\d+[a-z]?)\s+([^\n]+)\n(.*?)(?=§\s*\d+[a-z]?\s|\Z)",
    re.DOTALL | re.MULTILINE,
)
ABSATZ_PATTERN = re.compile(
    r"\((\d+)\)\s*(?:\[.*?\]\s*)?(.*?)(?=\(\d+\)|\Z)",
    re.DOTALL,
)
AMENDMENT_TAG = re.compile(r"\[(AMENDED|NEW|DELETED)[^\]]*\]")
GESETZ_HEADER = re.compile(r"^([A-ZÄÖÜ][A-ZÄÖÜa-zäöü\s\(\)&–-]+)\s*—\s*AUSZUG",
                            re.MULTILINE)
FASSUNG = re.compile(r"Fassung vom (\d{2}\.\d{2}\.\d{4})")


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def parse_structural_tree(raw_text: str, version_tag: str = "v1") -> Tuple[List[StructuralNode], Dict]:
    """
    Parse raw German legal text into a list of StructuralNodes.
    Returns (nodes, hierarchy_tree).
    """
    nodes: List[StructuralNode] = []

    # Extract law name and date
    gesetz_match = GESETZ_HEADER.search(raw_text)
    law_name = gesetz_match.group(1).strip() if gesetz_match else "Gesetz"

    fassung_match = FASSUNG.search(raw_text)
    effective_date = fassung_match.group(1) if fassung_match else "2019-01-01"
    # Normalize to ISO
    if "." in effective_date:
        parts = effective_date.split(".")
        effective_date = f"{parts[2]}-{parts[1]}-{parts[0]}"

    # Root Gesetz node
    gesetz_node = StructuralNode(
        node_id="GESETZ_ROOT",
        node_type="Gesetz",
        text=law_name,
        parent_id=None,
        depth=0,
        version_tag=version_tag,
        effective_date=effective_date,
    )
    nodes.append(gesetz_node)

    hierarchy = {
        "id": "GESETZ_ROOT",
        "type": "Gesetz",
        "text": law_name,
        "children": [],
    }

    # Parse paragraphs
    for para_match in PARAGRAPH_PATTERN.finditer(raw_text):
        para_ref = para_match.group(1).strip()          # e.g. "§ 280"
        para_title = _clean(para_match.group(2))         # e.g. "Schadensersatz..."
        para_body = para_match.group(3)

        para_num = re.sub(r"[^\d]", "", para_ref)
        para_id = f"§{para_num}"

        para_node = StructuralNode(
            node_id=para_id,
            node_type="Paragraph",
            text=f"{para_ref} {para_title}",
            parent_id="GESETZ_ROOT",
            depth=1,
            version_tag=version_tag,
            effective_date=effective_date,
        )
        nodes.append(para_node)

        para_tree: Dict = {"id": para_id, "type": "Paragraph",
                           "text": f"{para_ref} {para_title}", "children": []}

        # Parse Absätze within paragraph
        absatz_matches = list(ABSATZ_PATTERN.finditer(para_body))

        if not absatz_matches:
            # Fallback: treat entire body as single Satz
            satz_id = f"{para_id}_Abs1_Satz1"
            satz_node = StructuralNode(
                node_id=satz_id,
                node_type="Satz",
                text=_clean(para_body),
                parent_id=para_id,
                depth=3,
                version_tag=version_tag,
                effective_date=effective_date,
                is_amended=bool(AMENDMENT_TAG.search(para_body)),
            )
            nodes.append(satz_node)
        else:
            for abs_match in absatz_matches:
                abs_num = abs_match.group(1)
                abs_text = _clean(abs_match.group(2))
                abs_id = f"{para_id}_Abs{abs_num}"

                is_amended = bool(AMENDMENT_TAG.search(abs_text))

                abs_node = StructuralNode(
                    node_id=abs_id,
                    node_type="Absatz",
                    text=f"({abs_num}) {abs_text}",
                    parent_id=para_id,
                    depth=2,
                    version_tag=version_tag,
                    effective_date=effective_date,
                    is_amended=is_amended,
                )
                nodes.append(abs_node)

                abs_tree: Dict = {"id": abs_id, "type": "Absatz",
                                  "text": f"({abs_num})", "children": []}

                # Parse Sätze within Absatz
                # Split by ". " boundary or numbered items
                raw_sätze = _split_sentences(abs_text)
                for satz_idx, satz_text in enumerate(raw_sätze, start=1):
                    if not satz_text.strip():
                        continue
                    satz_id = f"{abs_id}_Satz{satz_idx}"
                    satz_node = StructuralNode(
                        node_id=satz_id,
                        node_type="Satz",
                        text=satz_text.strip(),
                        parent_id=abs_id,
                        depth=3,
                        version_tag=version_tag,
                        effective_date=effective_date,
                        is_amended=is_amended,
                    )
                    nodes.append(satz_node)
                    abs_tree["children"].append(
                        {"id": satz_id, "type": "Satz", "text": satz_text[:60]}
                    )

                para_tree["children"].append(abs_tree)

        hierarchy["children"].append(para_tree)

    return nodes, hierarchy


def _split_sentences(text: str) -> List[str]:
    """Split German legal text into individual Sätze."""
    # Split on sentence-ending punctuation followed by capital letter
    sätze = re.split(r'(?<=[.!?])\s+(?=[A-ZÄÖÜ])', text)
    return [s.strip() for s in sätze if s.strip()]


def run_extractor(raw_text: str, version: str = "v1") -> Dict[str, Any]:
    """
    Main entry point for the Extractor Agent.
    Returns structural_nodes and hierarchy_tree.
    """
    nodes, tree = parse_structural_tree(raw_text, version_tag=version)

    return {
        "structural_nodes": nodes,
        "hierarchy_tree": tree,
    }


# ─── CLI Test ─────────────────────────────────
if __name__ == "__main__":
    sample = open("../../data/sample_law_v1.txt", encoding="utf-8").read()
    result = run_extractor(sample)
    print(f"Parsed {len(result['structural_nodes'])} nodes")
    for n in result["structural_nodes"][:8]:
        print(f"  [{n.node_type:12}] {n.node_id:30} | {n.text[:60]}")