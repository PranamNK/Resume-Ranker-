# Resume Ranker Pipeline

This system processes candidate profiles to rank the top 100 individuals matching a Senior AI Engineer role out of a corpus of 100,000 resumes.

## Problem Solved

When evaluating large-volume candidate pipelines, manual screening is slow, and simple keyword matching is vulnerable to candidate resume padding and logical inconsistencies (honeypots). This pipeline automates candidate retrieval, screens for inconsistent resume claims, filters by role criteria, and applies a multi-dimensional weighted score to produce a structured ranking.

## Target Users

Hiring teams and technical recruiters evaluating large volume candidate pipelines.

## Architectural Design

The codebase uses a two-stage funnel architecture to separate high-latency indexing operations from low-latency scoring operations.

### 1. Offline Precomputation (`precompute.py`)

Parses the raw candidate JSONL stream line-by-line. It performs:

- **Honeypot Screening:** Flags logical inconsistencies (e.g., job duration exceeding company age, expert proficiency with zero months of usage, and total experience padding relative to chronological history).
- **Feature Extraction:** Extracts 24 quantitative signals (job titles, tenure, skill quality, action verb frequencies, and active engagement metrics).
- **Indexing:** Builds a BM25 lexical index and a dense vector index (FAISS IndexFlatIP utilizing normalized embeddings from the `all-MiniLM-L6-v2` transformer model).

### 2. Online Ranking (`rank.py`)

Executes the scoring pipeline on the target query:

- **Hybrid Retrieval:** Performs lexical search (BM25) and semantic vector search (FAISS), merging results via Reciprocal Rank Fusion (RRF).
- **Hard Filtering:** Drops flagged honeypots and profiles failing the minimum years of experience threshold.
- **Composite Reranking:** Computes a weighted score based on:
  - Hybrid RRF Score: 35%
  - Title & Career Fit: 30%
  - Technical Skill Evidence: 15%
  - Availability and Signals: 12%
  - Location: 5%
  - Education: 3%
- **Tie-Breaking:** Re-sorts tied rounded scores alphabetically by candidate ID to meet output schema validation constraints.

## Deployment & Usage

### Dependencies

Install the required packages:

```bash
pip install -r requirements.txt
```

### Precomputation Step (Offline)

Run precomputation to parse the raw dataset and write index files:

```bash
python precompute.py --candidates ./INSTRUCTIONS/candidates.jsonl --out ./artifacts/
```

_Note: Generating dense embeddings for 100,000 candidates requires approximately 30-40 minutes on CPU._

### Ranking Step (Online)

Run the search and ranking script against the precomputed artifacts:

```bash
python rank.py --candidates ./INSTRUCTIONS/candidates.jsonl --out ./submission.csv
```

_Note: Ranking executes in under 2 minutes._

### Format Validation

Verify the final submission format:

```bash
python INSTRUCTIONS/validate_submission.py submission.csv
```

## System Assumptions

- Date-based availability and experience calculations are anchored to a reference date of `2026-06-28`.
- Input data must conform to the candidate schema, specifically providing the nested lists for career history, skills, education, and redrob signals.
- Stop-word matching in `rank.py` assumes English keywords.

## Limitations

- The BM25 parser tokenizes solely on whitespace boundaries, which does not handle compound token matching in non-English character sets.
- Embedding generation is CPU-bound during the precomputation stage and does not automatically split workloads across multiple threads.

## Extensibility Guide

Future developers can modify the following configuration matrices:

- **Scoring Weights:** Update the `WEIGHTS` dictionary in `rank.py` to re-balance the composite score.
- **Role Tiers:** Edit `AI_TITLES_TIER1` and `AI_TITLES_TIER2` sets in `precompute.py` to change job title relevance.
- **Honeypot Logic:** Add new logical checks inside the `extract_features` function in `precompute.py`.

## Engineering Documentation Map

Detailed design specifications, logs, and architectural history are located in the `docs/` folder:

- [ARCHITECTURE.md](file:///c:/project/Resume%20Ranker/project/docs/ARCHITECTURE.md): Explains the technical design of the two-stage asymmetric funnel and indexing systems.
- [DECISIONS.md](file:///c:/project/Resume%20Ranker/project/docs/DECISIONS.md): Logs architectural choices and technical justifications (e.g., RRF vs. raw score blending).
- [IMPLEMENTATION_LOG.md](file:///c:/project/Resume%20Ranker/project/docs/IMPLEMENTATION_LOG.md): Chronological record of development phases, metrics, and optimization cycles.
- [CHANGELOG.md](file:///c:/project/Resume%20Ranker/project/docs/CHANGELOG.md): Tracking log of file updates, features added, and bug fixes.
- [KNOWN_ISSUES.md](file:///c:/project/Resume%20Ranker/project/docs/KNOWN_ISSUES.md): Documented execution boundaries, warnings, and resolutions.
- [NEXT_STEPS.md](file:///c:/project/Resume%20Ranker/project/docs/NEXT_STEPS.md): Structural improvements and performance priorities for future developers.
