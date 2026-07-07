# Architecture

This document maintains the current architectural design of the Resume Ranking System.

## Overall Pipeline: The Asymmetric Funnel
The architecture is split into two distinct environments to exploit the hackathon rule: *"Pre-computation may exceed the 5-minute window, but the ranking step that produces the CSV must complete within it."*

### Stage 1: Offline Pre-computation
This stage runs once on the developer machine without strict compute limits.
1. **Data Ingestion:** Parse the `candidates.jsonl` (100k records).
2. **Feature Extraction:** 
   * Extract Years of Experience (YoE).
   * Calculate Honeypot Flags (e.g., tenure > company age, expert proficiency with 0 years used).
   * Calculate Behavioral Multiplier from `redrob_signals` (e.g., penalties for high ghosting/low login).
3. **Evidence Extraction:** Run heuristics/regex to extract action verbs (e.g., "deployed", "architected") and count occurrences as an Evidence Score.
4. **Dense Indexing:** Embed all 100k candidate texts using `all-MiniLM-L6-v2` and build a FAISS index (`faiss.index`).
5. **Lexical Indexing:** Build a BM25 index over all 100k candidate texts (`bm25.pkl`).

### Stage 2: Online Ranking
This stage runs in the sandbox and must execute in < 5 minutes on CPU.
1. **Input:** Job Description (JD).
2. **JD Processing:** Extract requirements and embed the JD text.
3. **Hybrid Retrieval (100,000 → 1,000):** Query FAISS (Dense) and BM25 (Lexical) for the top 1,000 candidates. Combine using Reciprocal Rank Fusion (RRF).
4. **Hard Filtering (1,000 → ~300):** 
   * **DROP** any candidate with a True Honeypot Flag.
   * **DROP** any candidate who fails the minimum YoE threshold for the JD.
5. **Behavioral Reranking (~300 → Top 100):** 
   * Final Score = `0.5 * Hybrid_Score + 0.3 * Evidence_Score + 0.2 * Behavioral_Score`.
6. **Output Generation:** Sort by Final Score, take exactly the Top 100, generate deterministic reasoning strings, and output `submission.csv`.

## Execution Flow
`candidates.jsonl` -> `precompute.py` -> (`faiss.index`, `bm25.pkl`, `features.parquet`) -> `rank.py` + JD -> `submission.csv`

## Dependencies
* `sentence-transformers` (for all-MiniLM-L6-v2)
* `faiss-cpu` (for fast vector retrieval)
* `rank_bm25` (for lexical retrieval)
* `pandas` / `numpy`
* `pyarrow` or `fastparquet` (for parquet serialization)
* `tqdm` (progress bars)

## Validated Performance (from smoke test + precompute run)

| Step | Input Size | Duration | Notes |
|------|-----------|----------|-------|
| Feature extraction | 100k candidates | ~68s | Pure Python, no ML model |
| BM25 index build | 100k candidates | ~35s | Whitespace tokenization |
| Embedding generation | 100k candidates | ~20-30 min (est.) | Bottleneck: CPU-only inference |
| Online artifact load | — | ~0.2s | FAISS + BM25 + Parquet |
| JD embedding | 1 document | ~10s | First-run model load |
| Hybrid retrieval | 100k → 500 | <0.2s | FAISS + BM25 query |
| Reranking | 500 candidates | <0.1s | Pure numpy/pandas |
| **Total online ranking** | **100k → 100** | **~15-30s** | **Well within 5-min limit** |

## Ranking Quality Validation (50-candidate smoke test)
- CAND_0000031 (Recommendation Systems Engineer) ranked **#1** with score 0.9900
- Score gap between Rank 1 and Rank 2: 0.9900 vs 0.8628 (large margin — correct)
- Disqualifying titles (34/50 in sample) correctly deprioritized
- 0 honeypots in sample (expected — sample is clean)
- Validator: Expected "fail" on row count (44 rows from 50-candidate pool — correct behavior)
