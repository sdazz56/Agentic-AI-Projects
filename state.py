"""
Orchestration State — TypedDict schema for the LangGraph state machine.
All agents read from and write to this shared state object.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, TypedDict


# ─────────────────────────────────────────────
#  Domain Models
# ─────────────────────────────────────────────

@dataclass
class StructuralNode:
    """A single node in the legal hierarchy tree."""
    node_id: str                      # e.g. "§280_Abs1_Satz1"
    node_type: str                    # Gesetz | Abschnitt | Paragraph | Absatz | Satz
    text: str
    parent_id: Optional[str]
    depth: int
    version_tag: str = "v1"
    effective_date: str = "2019-01-01"
    is_amended: bool = False
    embedding: Optional[List[float]] = None

    def to_dict(self) -> Dict:
        return {
            "node_id": self.node_id,
            "node_type": self.node_type,
            "text": self.text,
            "parent_id": self.parent_id,
            "depth": self.depth,
            "version_tag": self.version_tag,
            "effective_date": self.effective_date,
            "is_amended": self.is_amended,
        }


@dataclass
class ConceptNode:
    """An extracted legal concept from a structural node."""
    concept_id: str
    source_node_id: str
    concept_type: str           # Tatbestandsmerkmal | Rechtsfolge | Verweis
    sub_type: str               # SubjectRequirement | Obligation | Sanction | ...
    text: str
    confidence: float
    cross_references: List[str] = field(default_factory=list)
    embedding: Optional[List[float]] = None

    def to_dict(self) -> Dict:
        return {
            "concept_id": self.concept_id,
            "source_node_id": self.source_node_id,
            "concept_type": self.concept_type,
            "sub_type": self.sub_type,
            "text": self.text,
            "confidence": self.confidence,
            "cross_references": self.cross_references,
        }


@dataclass
class VersionDiff:
    """Result of comparing two law versions."""
    added_norms: List[str]
    deleted_norms: List[str]
    amended_norms: List[Dict]    # [{node_id, old_text, new_text, impact_level}]
    unchanged_norms: List[str]
    update_plan: List[Dict]      # [{op, node_id, reason}]


@dataclass
class SubsumptionResult:
    """Final verdict from the Hierarchical Subsumption engine."""
    verdict: str                         # Ja/Nein/Unklar
    confidence: float
    reasoning_chain: List[Dict]          # [{step, norm_id, analysis}]
    cited_norms: List[str]
    open_questions: List[str]
    sachverhalt_summary: str = ""


@dataclass
class CriticReport:
    """Quality assessment from the Critic Agent."""
    quality_score: float
    completeness: int
    correctness: int
    consistency: int
    citation_accuracy: int
    error_sources: List[str] = field(default_factory=list)
    recommendation: str = ""


# ─────────────────────────────────────────────
#  LangGraph State TypedDict
# ─────────────────────────────────────────────

class PipelineState(TypedDict, total=False):
    """Shared state flowing through all LangGraph nodes."""

    # ── Input
    raw_text: str
    law_file: str
    query: str                              # User's Sachverhalt
    version: str                            # "v1" or "v2"
    target_date: Optional[str]              # For Legal Time Travel

    # ── Stage 1: Structure
    structural_nodes: List[StructuralNode]
    hierarchy_tree: Dict[str, Any]

    # ── Stage 2: Concepts
    concept_nodes: List[ConceptNode]
    cross_references: List[Dict]

    # ── Stage 3: Versioning
    version_diff: Optional[VersionDiff]
    raw_text_v2: Optional[str]

    # ── Stage 4: Matching & Verdict
    matched_norms: List[StructuralNode]
    subsumption_result: Optional[SubsumptionResult]
    critic_report: Optional[CriticReport]

    # ── Routing
    current_stage: str
    error: Optional[str]
    messages: List[Dict]                    # Chat history for UI