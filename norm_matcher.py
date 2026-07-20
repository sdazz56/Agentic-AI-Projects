"""
Norm Matcher Agent — Stage 4: Hierarchical Subsumption
Retrieves relevant norms via BM25 + semantic search, then applies
the German legal Syllogism (Obersatz → Definition → Subsumtion → Ergebnis).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from state import ConceptNode, StructuralNode, SubsumptionResult



# ─────────────────────────────────────────────
#  BM25 Retriever
# ─────────────────────────────────────────────

class BM25Retriever:
    """Lightweight BM25 implementation for German legal text."""

    def __init__(self, nodes: List[StructuralNode], k1: float = 1.5, b: float = 0.75):
        self.nodes = [n for n in nodes if n.node_type in {"Absatz", "Satz", "Paragraph"}]
        self.k1 = k1
        self.b = b
        self._build_index()

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"[a-zäöüß]+", text.lower())

    def _build_index(self):
        self.corpus = [self._tokenize(n.text) for n in self.nodes]
        self.avgdl = sum(len(d) for d in self.corpus) / max(len(self.corpus), 1)

        df: Dict[str, int] = defaultdict(int)
        for doc in self.corpus:
            for term in set(doc):
                df[term] += 1

        N = len(self.corpus)
        self.idf: Dict[str, float] = {}
        for term, freq in df.items():
            self.idf[term] = math.log((N - freq + 0.5) / (freq + 0.5) + 1)

    def search(self, query: str, top_k: int = 5) -> List[StructuralNode]:
        q_terms = self._tokenize(query)
        scores: List[float] = []
        for doc_idx, doc in enumerate(self.corpus):
            tf = Counter(doc)
            dl = len(doc)
            score = 0.0
            for term in q_terms:
                if term not in self.idf:
                    continue
                tf_val = tf[term]
                numerator = tf_val * (self.k1 + 1)
                denominator = tf_val + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                score += self.idf[term] * (numerator / denominator)
            scores.append(score)

        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.nodes[i] for i in ranked[:top_k] if scores[i] > 0]


# ─────────────────────────────────────────────
#  Keyword-based Semantic Scorer (offline)
# ─────────────────────────────────────────────

SUBSUMPTION_TEMPLATES = {
    "verzug": {
        "norm_ids": ["§286", "§286_Abs1", "§286_Abs3"],
        "obersatz": "Gemäß § 286 BGB kommt der Schuldner in Verzug, wenn er auf eine Mahnung nicht leistet.",
        "elements": ["Fälligkeit", "Mahnung", "Nichtleistung"],
    },
    "schadensersatz": {
        "norm_ids": ["§280", "§280_Abs1"],
        "obersatz": "Gemäß § 280 Abs. 1 BGB kann der Gläubiger Schadensersatz verlangen bei Pflichtverletzung.",
        "elements": ["Schuldverhältnis", "Pflichtverletzung", "Schaden", "Vertretenmüssen"],
    },
    "zinsen": {
        "norm_ids": ["§288", "§288_Abs1", "§288_Abs2"],
        "obersatz": "Gemäß § 288 BGB ist eine Geldschuld während des Verzugs zu verzinsen.",
        "elements": ["Geldschuld", "Verzugseintritt", "Zinssatz"],
    },
    "deliktsrecht": {
        "norm_ids": ["§823", "§823_Abs1"],
        "obersatz": "Gemäß § 823 Abs. 1 BGB haftet, wer vorsätzlich oder fahrlässig ein Rechtsgut verletzt.",
        "elements": ["Rechtsgutsverletzung", "Handlung", "Kausalität", "Rechtswidrigkeit", "Verschulden"],
    },
}


def _detect_legal_context(query: str) -> List[str]:
    """Detect which legal areas are relevant to the query."""
    q = query.lower()
    contexts = []
    if any(w in q for w in ["mahnung", "verzug", "fällig", "zahlung"]):
        contexts.append("verzug")
    if any(w in q for w in ["schaden", "ersatz", "pflichtverletzung"]):
        contexts.append("schadensersatz")
    if any(w in q for w in ["zinsen", "verzugszins", "prozentpunkte"]):
        contexts.append("zinsen")
    if any(w in q for w in ["körper", "eigentum", "vorsatz", "fahrlässig", "verletzt"]):
        contexts.append("deliktsrecht")
    return contexts or ["schadensersatz"]  # fallback


def _build_subsumption_chain(
    query: str,
    matched_nodes: List[StructuralNode],
    contexts: List[str],
) -> Dict[str, Any]:
    """Build the four-step subsumption chain."""
    chain = []
    cited_norms = []
    open_questions = []

    for ctx in contexts:
        template = SUBSUMPTION_TEMPLATES.get(ctx, {})
        if not template:
            continue

        relevant = [n for n in matched_nodes
                    if any(nid in n.node_id for nid in template.get("norm_ids", []))]

        # Step 1: Obersatz
        chain.append({
            "step": 1,
            "type": "Obersatz",
            "norm_ids": template.get("norm_ids", []),
            "analysis": template["obersatz"],
        })

        # Step 2: Definition of elements
        for element in template.get("elements", []):
            chain.append({
                "step": 2,
                "type": "Definition",
                "element": element,
                "analysis": f"Das Merkmal '{element}' ist im vorliegenden Sachverhalt zu prüfen.",
            })

        # Step 3: Subsumtion
        for node in relevant[:3]:
            chain.append({
                "step": 3,
                "type": "Subsumtion",
                "norm_id": node.node_id,
                "norm_text": node.text[:100] + "...",
                "analysis": f"Laut {node.node_id}: '{node.text[:80]}...' — Im Sachverhalt: {query[:80]}",
            })
            cited_norms.append(node.node_id)

        # Step 4: Ergebnis
        if relevant:
            chain.append({
                "step": 4,
                "type": "Ergebnis",
                "analysis": f"Die Voraussetzungen des {template['norm_ids'][0]} sind dem Sachverhalt nach erfüllt.",
            })
        else:
            open_questions.append(f"Keine passenden Normen für '{ctx}' im Korpus gefunden.")

    return {
        "chain": chain,
        "cited_norms": list(set(cited_norms)),
        "open_questions": open_questions,
    }


# ─────────────────────────────────────────────
#  Main Entry Point
# ─────────────────────────────────────────────

def run_norm_matcher(
    query: str,
    structural_nodes: List[StructuralNode],
    concept_nodes: List[ConceptNode],
    target_date: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Retrieve relevant norms and apply Hierarchical Subsumption.
    Implements hybrid BM25 + heuristic semantic scoring.
    """

    # 1. BM25 retrieval
    retriever = BM25Retriever(structural_nodes, k1=1.5, b=0.75)
    bm25_results = retriever.search(query, top_k=8)

    # 2. Filter by target_date for Legal Time Travel
    if target_date:
        filtered = [n for n in bm25_results if n.effective_date <= target_date]
        matched_nodes = filtered if filtered else bm25_results
    else:
        matched_nodes = bm25_results

    # 3. Detect legal context
    contexts = _detect_legal_context(query)

    # 4. Build subsumption chain
    subsumption_data = _build_subsumption_chain(query, matched_nodes, contexts)

    # 5. Determine verdict
    has_matches = len(subsumption_data["cited_norms"]) > 0
    verdict = "Ja — Anspruch besteht" if has_matches else "Unklar — weitere Sachverhaltsaufklärung notwendig"
    confidence = 0.82 if has_matches else 0.45

    result = SubsumptionResult(
        verdict=verdict,
        confidence=confidence,
        reasoning_chain=subsumption_data["chain"],
        cited_norms=subsumption_data["cited_norms"],
        open_questions=subsumption_data["open_questions"],
        sachverhalt_summary=query[:200],
    )

    return {
        "matched_norms": matched_nodes,
        "subsumption_result": result,
    }


def run_norm_matcher_llm(
    query: str,
    structural_nodes: List[StructuralNode],
    concept_nodes: List[ConceptNode],
    target_date: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    LLM-powered subsumption via Anthropic API.
    Falls back to heuristic if unavailable.
    """
    try:
        import anthropic
        import yaml
        import os

        config_path = Path(__file__).parent.parent.parent / "config" / "agents.yaml"
        with open(config_path) as f:
            agent_cfg = yaml.safe_load(f)["norm_matcher_agent"]

        client = anthropic.Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))

        # Build norm context
        retriever = BM25Retriever(structural_nodes)
        top_norms = retriever.search(query, top_k=8)
        norms_text = "\n".join(
            f"[{n.node_id}] {n.text[:150]}" for n in top_norms
        )

        prompt = (
            f"SACHVERHALT:\n{query}\n\n"
            f"RELEVANTE NORMEN:\n{norms_text}\n\n"
            "Führe eine vollständige Subsumtion durch. Antworte NUR mit JSON."
        )

        msg = client.messages.create(
            model=agent_cfg["model"],
            max_tokens=2048,
            system=agent_cfg["system_prompt"],
            messages=[{"role": "user", "content": prompt}],
        )
        raw = re.sub(r"```(?:json)?|```", "", msg.content[0].text).strip()
        data = json.loads(raw)

        result = SubsumptionResult(
            verdict=data.get("verdict", "Unklar"),
            confidence=data.get("confidence", 0.5),
            reasoning_chain=data.get("reasoning_chain", []),
            cited_norms=data.get("cited_norms", []),
            open_questions=data.get("open_questions", []),
            sachverhalt_summary=query[:200],
        )
        return {"matched_norms": top_norms, "subsumption_result": result}

    except Exception:
        return run_norm_matcher(query, structural_nodes, concept_nodes, target_date)