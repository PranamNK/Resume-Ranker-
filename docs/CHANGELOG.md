# Changelog

## Phase 1
- Established Engineering Documentation Protocol (docs/ folder created).
- Finalized architecture to strictly adhere to 5-minute CPU constraint and No-LLM rules.
- Designed 2-stage Offline Pre-computation and Online Ranking pipeline.

## Phase 2
- Created `precompute.py`: Offline pipeline that parses 100k candidates, extracts 24 structured features, detects honeypots, builds BM25 lexical index and FAISS dense index.
- Created `rank.py`: Online ranking pipeline with 6-stage processing: artifact loading, JD embedding, hybrid retrieval (BM25+FAISS+RRF), hard filtering, feature-weighted reranking, CSV output.
- Created `smoke_test.py`: Full end-to-end validation on 50 sample candidates.
- Created `requirements.txt` and `README.md`.
- Bug fix: Added `pyarrow` and `fastparquet` to requirements after smoke test failure.
- Bug fix: Expanded AI_TITLES_TIER1 to include `recommendation systems engineer`, `junior ml engineer`, etc. based on sample data analysis.

## Phase 3: Parameter Tuning from 100k Data Analysis
- Analyzed real feature distributions from 100k candidates.
- Key insight: Only 907 true-positive AI candidates (0.9%), 68% have disqualifying titles, 50 honeypots.
- Re-calibrated weights: `hybrid_rrf 0.40→0.35`, `title_career 0.25→0.30` (stronger title discrimination needed).
- Increased retrieval pool: `BM25_TOP_K/DENSE_TOP_K 2000→3000`, `RETRIEVAL_POOL 500→1000` (maximizes recall of 907 true positives).
- Strengthened JD requirements text with repeated key terms for better BM25 coverage.
- Server restart mid-precompute: features.parquet, bm25.pkl, candidate_ids.json all saved successfully (100k). Restarted FAISS index build with `build_faiss_only.py`.
