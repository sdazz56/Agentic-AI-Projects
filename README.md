# Agentic Legal Knowledge Extraction

Production-ready Python scaffold for extracting a legal knowledge graph from German statutory text and reviewing an auditable subsumption chain.

## Architecture

```text
src/
  agents/
    parser_agent.py          Gesetz -> Paragraph -> Absatz -> Satz
    concept_agent.py         Tatbestandsmerkmale, Rechtsfolgen, Verweise
    norm_matcher_agent.py    Hybrid retrieval and Subsumption Chain
    critic_agent.py          Materielle Prüfung / substantive review
    versioning_agent.py      Legal Time Travel diffing
  tools/
    bm25_search.py           Keyword retrieval
    vector_search.py         Offline vector-style cosine search
    knowledge_graph.py       UI graph payload helper
  orchestration/
    graph.py                 LangGraph workflow with fallback runner
    state.py                 Shared domain models
  ui/
    app.py                   Streamlit dashboard
config/
  agents.yaml                Agent prompts and roles
  tasks.yaml                 Pipeline configuration
neo4j/
  init_db.cypher             Demo graph for § 823 BGB
data/
  sample_law_v1.txt
  sample_law_v2.txt
```

## Substantive Review Pipeline

The workflow is designed for a walkthrough where every legal conclusion remains traceable:

1. **Ingestion** loads statute text or PDF-extracted text.
2. **ParserAgent** creates the hierarchy `Gesetz -> Paragraph -> Absatz -> Satz`.
3. **ConceptAgent** extracts `Tatbestandsmerkmal`, `Rechtsfolge`, and cross-reference nodes.
4. **BM25 + Vector tools** retrieve candidate norms for a user fact pattern.
5. **NormMatcherAgent** builds a Subsumption Chain from `Leaf -> Ausgangsnorm -> Hauptnorm`.
6. **CriticAgent** performs the substantive review: completeness, correctness, consistency, and citation accuracy.
7. **VersioningAgent** supports Legal Time Travel by comparing historical law versions and producing graph update actions.

## Run

```bash
pip install -r requirements.txt
python main.py --mode pipeline --query "A beschädigt fahrlässig das Eigentum des B. B verlangt Ersatz."
python main.py --mode ui
```

The UI can also be launched directly:

```bash
streamlit run src/ui/app.py
```

## Neo4j Demo Data

The presentation seed graph models § 823 BGB:

```bash
cypher-shell -f neo4j/init_db.cypher
```

It creates:

- `Norm` node for `§ 823 BGB`
- `Tatbestandsmerkmal` nodes such as `Widerrechtlichkeit` and `Fahrlässigkeit`
- `REQUIRES`, `SATISFIED_BY`, and `TRIGGERS` relationships for decision logic

## Real BGB Neo4j Data

Generate real-data import artifacts from the official BGB XML published by Gesetze im Internet:

```bash
python3 scripts/build_real_bgb_neo4j.py
```

Ready-to-import outputs are in [data/real_neo4j](/Users/sonudazz/Documents/LegalTextExtractor/data/real_neo4j). Aura setup instructions are in [docs/neo4j_aura_setup.md](/Users/sonudazz/Documents/LegalTextExtractor/docs/neo4j_aura_setup.md).

## Notes

The application is offline-capable for demos. YAML prompts are included so the same architecture can be connected to a hosted LLM later without changing the pipeline contract.
