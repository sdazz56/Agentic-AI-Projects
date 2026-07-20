"""
Versioning Agent — Stage 3: Legal Time Travel
Compares two versions of a law using text-diff algorithms.
Updates only changed nodes in the Knowledge Graph.
"""

from __future__ import annotations

import difflib
import re
from typing import Any, Dict, List, Optional, Tuple
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from state import StructuralNode, VersionDiff

from extractor import parse_structural_tree



# ─────────────────────────────────────────────
#  Text Diff Utilities
# ─────────────────────────────────────────────

def _normalize(text: str) -> str:
    """Normalize text for comparison (lowercase, no extra whitespace)."""
    return re.sub(r"\s+", " ", text.strip().lower())


def _sentence_diff(text_v1: str, text_v2: str) -> List[Dict]:
    """
    Compute sentence-level diff between two texts.
    Returns list of {type, content} where type ∈ {equal, added, removed}.
    """
    sent_v1 = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text_v1) if s.strip()]
    sent_v2 = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text_v2) if s.strip()]

    matcher = difflib.SequenceMatcher(
        None,
        [_normalize(s) for s in sent_v1],
        [_normalize(s) for s in sent_v2],
        autojunk=False,
    )

    result = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for s in sent_v1[i1:i2]:
                result.append({"type": "equal", "content": s})
        elif tag == "replace":
            for s in sent_v1[i1:i2]:
                result.append({"type": "removed", "content": s})
            for s in sent_v2[j1:j2]:
                result.append({"type": "added", "content": s})
        elif tag == "insert":
            for s in sent_v2[j1:j2]:
                result.append({"type": "added", "content": s})
        elif tag == "delete":
            for s in sent_v1[i1:i2]:
                result.append({"type": "removed", "content": s})

    return result


def _compute_similarity(text_v1: str, text_v2: str) -> float:
    """SequenceMatcher similarity ratio."""
    return difflib.SequenceMatcher(
        None, _normalize(text_v1), _normalize(text_v2)
    ).ratio()


def _assess_impact(similarity: float, node_type: str) -> str:
    """Classify change impact level."""
    if node_type == "Paragraph" or similarity < 0.5:
        return "critical"
    elif similarity < 0.85:
        return "significant"
    else:
        return "minor"


# ─────────────────────────────────────────────
#  Main Versioning Logic
# ─────────────────────────────────────────────

def run_versioning(
    raw_text_v1: str,
    raw_text_v2: str,
) -> Dict[str, Any]:
    """
    Compare two law versions and produce a VersionDiff.
    Returns diff_report and update_plan for the Knowledge Graph.
    """

    # Parse both versions
    nodes_v1, _ = parse_structural_tree(raw_text_v1, version_tag="v1")
    nodes_v2, _ = parse_structural_tree(raw_text_v2, version_tag="v2")

    # Index by node_id
    index_v1: Dict[str, StructuralNode] = {n.node_id: n for n in nodes_v1}
    index_v2: Dict[str, StructuralNode] = {n.node_id: n for n in nodes_v2}

    ids_v1 = set(index_v1.keys())
    ids_v2 = set(index_v2.keys())

    added_norms = list(ids_v2 - ids_v1)
    deleted_norms = list(ids_v1 - ids_v2)
    common_ids = ids_v1 & ids_v2

    amended_norms = []
    unchanged_norms = []

    for nid in common_ids:
        n1 = index_v1[nid]
        n2 = index_v2[nid]
        similarity = _compute_similarity(n1.text, n2.text)

        if similarity >= 0.99:
            unchanged_norms.append(nid)
        else:
            diff_lines = _sentence_diff(n1.text, n2.text)
            impact = _assess_impact(similarity, n1.node_type)
            amended_norms.append({
                "node_id": nid,
                "old_text": n1.text,
                "new_text": n2.text,
                "similarity": round(similarity, 3),
                "impact_level": impact,
                "diff": diff_lines,
                "retroactivity": impact in {"critical", "significant"},
            })

    # Build Knowledge Graph update plan
    update_plan = []
    for nid in added_norms:
        update_plan.append({
            "op": "INSERT",
            "node_id": nid,
            "reason": "New norm in v2 — embed and index",
        })
    for nid in deleted_norms:
        update_plan.append({
            "op": "ARCHIVE",
            "node_id": nid,
            "reason": "Norm removed in v2 — archive, keep for time-travel",
        })
    for change in amended_norms:
        update_plan.append({
            "op": "UPDATE_EMBEDDING",
            "node_id": change["node_id"],
            "reason": f"Text changed (sim={change['similarity']}) — re-embed node",
            "impact": change["impact_level"],
        })

    diff = VersionDiff(
        added_norms=added_norms,
        deleted_norms=deleted_norms,
        amended_norms=amended_norms,
        unchanged_norms=unchanged_norms,
        update_plan=update_plan,
    )

    return {
        "version_diff": diff,
    }


def format_diff_for_display(diff: VersionDiff) -> str:
    """Format version diff as human-readable report."""
    lines = [
        "═" * 60,
        "  LEGAL TIME MACHINE — VERSION COMPARISON REPORT",
        "═" * 60,
        f"  Added norms:    {len(diff.added_norms)}",
        f"  Deleted norms:  {len(diff.deleted_norms)}",
        f"  Amended norms:  {len(diff.amended_norms)}",
        f"  Unchanged:      {len(diff.unchanged_norms)}",
        "",
    ]

    if diff.amended_norms:
        lines.append("AMENDMENTS:")
        for change in diff.amended_norms:
            lines.append(f"\n  [{change['impact_level'].upper()}] {change['node_id']}")
            lines.append(f"  Similarity: {change['similarity']:.1%}")
            for d in change.get("diff", [])[:4]:
                prefix = "+" if d["type"] == "added" else "-" if d["type"] == "removed" else " "
                lines.append(f"  {prefix} {d['content'][:80]}")

    return "\n".join(lines)