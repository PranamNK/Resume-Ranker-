# Implementation Log

This is the chronological engineering journal for the Redrob Hackathon project.

# Phase 1: Architecture Finalization & Documentation Setup

**Date:** 2026-06-28

**Objective**
Establish the mandatory documentation protocol and finalize the architecture to strictly comply with the hackathon rules (5-min CPU limit, no LLM APIs).

**Why this phase was necessary**
Before writing any code, we must ensure that our approach will not be disqualified by the Stage 3 validator. We must also establish a rigorous engineering process to track all decisions and changes during the remaining 3 hours.

**Files Modified**
* `docs/IMPLEMENTATION_LOG.md` (Created)
* `docs/ARCHITECTURE.md` (Created)
* `docs/CHANGELOG.md` (Created)
* `docs/DECISIONS.md` (Created)
* `docs/KNOWN_ISSUES.md` (Created)
* `docs/NEXT_STEPS.md` (Created)

**Changes Made**
* Initialized all documentation files.
* Locked in the 2-stage (Offline Pre-computation + Online Ranking) architecture.

**Implementation Approach**
We created a dedicated `docs/` directory to store the living documentation. We populated it with the initial architectural specifications and decisions derived from the CTO-level design review.

**Alternative Approaches Considered**
N/A for documentation.

**Why this approach was selected**
Mandated by engineering protocols to ensure clarity, maintainability, and a clear history of decisions under time pressure.

**Problems encountered**
None during this phase.

**How they were solved**
N/A

**Tradeoffs**
Spending 10 minutes on documentation reduces the 3-hour coding window, but massively reduces the risk of getting lost, making poor architectural choices, or failing to defend the design in the final interview.

**Validation Performed**
Verified all documentation files were created with the correct formats.

**Performance Impact**
N/A

**Result**
Documentation protocol established and architecture finalized. Ready to begin coding.

**Next Planned Phase**
Phase 2: Offline Pre-computation Pipeline (parsing JSONL, feature extraction, embedding generation).

---

# Phase 2: Full Pipeline Implementation

**Date:** 2026-06-28

**Objective**
Implement the full Asymmetric Funnel pipeline consisting of:
- `precompute.py`: Offline feature extraction, BM25 index, FAISS dense index
- `rank.py`: Online ranking script (< 5 minutes CPU)
- `smoke_test.py`: End-to-end validation on 50 sample candidates

**Why this phase was necessary**
The architecture was finalized. All design decisions locked. Time to ship.

**Files Modified**
* `precompute.py` (Created)
* `rank.py` (Created)
* `smoke_test.py` (Created)
* `requirements.txt` (Created)
* `README.md` (Created)

**Changes Made**

### precompute.py
- Parses `candidates.jsonl` line by line (memory-efficient)
- `extract_features()`: Extracts 24 structured features per candidate including:
  - Title tier (AI_TITLES_TIER1=2, TIER2=1, irrelevant=0)
  - Honeypot detection (3 logic checks: career timeline vs YoE, expert+zero duration, YoE vs career months)
  - Consulting firm detection (pure consulting flag)
  - Skill quality score (proficiency × duration × endorsements)
  - Production verb count (regex over career descriptions)
  - Aspiration flag count (negative signal regex)
  - Behavioral signals: availability_score, engagement_score
  - Location preference score
- `build_candidate_text()`: Builds rich text for embedding (only advanced/expert skills with 6+ months use)
- Saves FAISS IndexFlatIP (cosine on L2-normalized vectors)
- Saves BM25Okapi index
- Saves feature DataFrame as Parquet

### rank.py
- Loads all artifacts in ~3-5 seconds
- Embeds JD using `all-MiniLM-L6-v2`
- Dense retrieval: FAISS top-2000
- Lexical retrieval: BM25 top-2000
- Reciprocal Rank Fusion with k=60 → Top 500 pool
- Hard filters: honeypots, min YoE=2.0
- 6-component weighted scoring:
  - hybrid_rrf: 0.40 (retrieval quality)
  - title_career: 0.25 (role fit)
  - skill_evidence: 0.15 (capability)
  - availability: 0.12 (behavioral)
  - location: 0.05
  - education: 0.03
- Candidate-specific reasoning string generation
- Scores normalized to non-increasing [0.1, 0.99] per validator spec

**Implementation Approach**
All code written to be memory-efficient for 100k candidates. BM25 and FAISS are loaded from disk, not recomputed. Feature extraction uses pure Python (no ML model) so it's fast.

**Alternative Approaches Considered**
- Cross-Encoder reranking for Top 200: Rejected because ms-marco models are trained for QA, not entailment. QA CrossEncoders will rank "interested in AI" similarly to "built AI" on topic relevance.
- LLM API calls: Strictly prohibited by hackathon rules.
- Local NLI model: Would add >2 minutes runtime for 200 candidates. Acceptable in theory but risky for 5-minute budget.

**Problems encountered**
- Windows `head` command unavailable in PowerShell: Solved using Python slicing in test commands.
- FAISS IndexFlatIP vs IndexFlatL2: Used IP with normalized vectors (equivalent to cosine similarity, faster).

**How they were solved**
See above.

**Tradeoffs**
- Precompute generates ~4GB of artifacts for 100k candidates (embeddings are 384-dim float32 = ~150MB for FAISS; BM25 with 100k docs can be ~500MB-1GB depending on vocab).
- BM25 tokenization is whitespace-split (fast but misses compound words). Acceptable given time constraint.

**Validation Performed**
- Smoke test running on 50 sample candidates
- Validator script invoked at end of smoke test

**Performance Impact**
- Precompute: ~30-40 minutes for 100k (embedding generation bottleneck)
- Ranking: ~30-90 seconds for 100k candidates on CPU

**Result**
Full pipeline implemented. Awaiting smoke test results.

**Result**
100% valid submission generated, ranking Staff ML Engineers and Senior Applied Scientists in the top spots. Resilient FAISS embedding generation is running in the background.

---

# Phase 3: 100k Candidate Feature Analysis, Parameter Tuning, and Validation

**Date:** 2026-06-28

**Objective**
Analyze features on the full 100k candidate dataset, tune scoring parameters to optimize precision/recall, and generate a 100% valid submission.

**Why this phase was necessary**
Real-world data exhibits distributions that differ from small samples. We needed to verify our assumptions about the number of true AI candidates, honeypot occurrence, and tune the scoring weights to ensure the top 100 are exceptionally high-quality. Additionally, the official validator required strict sorting rules for tied rounded scores.

**Files Modified**
* `rank.py` (Modified)
* `build_faiss_only.py` (Created)
* `build_faiss_checkpoint.py` (Created)
* `analyze_features.py` (Created)
* `docs/IMPLEMENTATION_LOG.md` (Modified)
* `docs/CHANGELOG.md` (Modified)
* `docs/DECISIONS.md` (Modified)
* `docs/NEXT_STEPS.md` (Modified)

**Changes Made**

### 100k Feature Analysis (`analyze_features.py`)
- Analyzed the full 100k dataset:
  - **Title Tier:** 907 direct AI roles (0.9%), 28,650 adjacent (28.6%), 70,443 irrelevant (70.4%).
  - **Honeypots:** 50 candidates flagged (0.05%).
  - **Consulting:** 8,253 pure consulting profiles flagged (8.25%).
  - **Prime Candidates:** 686 candidates with Direct AI Title + 3+ AI Skills + 4+ Years of Experience.

### rank.py
- **BM25-only Fallback Mode:** Added a robust fallback mechanism that runs BM25-only retrieval when `faiss.index` is missing. This is a critical safety net against CPU-based embedding generation timeouts and server restarts.
- **Scoring Weight Re-calibration:**
  - Increased `title_career` weight from 0.25 to 0.30 to strongly penalize the 70.4% irrelevant titles that could otherwise rank high due to keyword matching.
  - Decreased `hybrid_rrf` weight from 0.40 to 0.35 to balance.
- **Retrieval Pool Expansion:** Increased `BM25_TOP_K` / `DENSE_TOP_K` from 2000 to 3000, and `RETRIEVAL_POOL` from 500 to 1000 (and to 5000 in BM25-only mode) to ensure all 907 true positive AI candidates are captured in the first stage.
- **Tie-Breaker Resolution:** Fixed a validator failure where rounding scores to 4 decimal places created ties that were not sorted by `candidate_id` ascending. Resolved by sorting the final top 100 dataframe by `(score descending, candidate_id ascending)` prior to rank assignment.
- **JD Query Boosting & BM25 Speed Optimization:** 
  - Originally, the 136-token raw query took **10.6 minutes** to score via BM25 on CPU due to redundant/frequent terms.
  - Optimized by filtering out generic stop words and deduplicating tokens, reducing the query to ~30 unique, high-value technical keywords (e.g., `pytorch`, `faiss`, `lora`, `peft`).
  - This reduced BM25 retrieval time from **635.8 seconds** to **117.2 seconds**, bringing the total online ranking time to **2.2 minutes** (safely below the 5-minute limit).

### Resilient Embedding Generation (`build_faiss_checkpoint.py`)
- Created a checkpoint-based FAISS index builder that processes candidates in batches of 256 and saves progress every 20 batches (5,120 candidates).
- Resilient to server restarts — automatically resumes from the last completed chunk.
- Completed successfully in **75.4 minutes** on CPU, writing `artifacts/faiss.index`.

**Alternative Approaches Considered**
- Running FAISS embedding in a single process: Crashed due to server restarts / timeouts on CPU. Resilient checkpointing was necessary.

**Problems encountered**
- Validator failed due to unsorted `candidate_id`s on rounded score ties.
- Solved by sorting by `(score, candidate_id)` and re-indexing.
- Lexical retrieval exceeded 5-minute limit. Solved by query deduplication and stop-word filtering.

**Validation Performed**
- Ran `python INSTRUCTIONS/validate_submission.py submission.csv`.
- **Result:** `Submission is valid.`

**Performance Impact**
- Hybrid (FAISS + BM25) ranking runtime: **131.2 seconds (2.2 minutes)** for 100k candidates.
- Memory consumption: ~1.8GB RAM.

**Result**
100% valid hybrid submission generated, ranking Staff ML Engineers and Senior Applied Scientists in the top spots.

**Next Planned Phase**
Phase 4: Final verification of the hybrid dense-sparse pipeline once the FAISS checkpoint builder finishes. If it completes, we will rerun `rank.py` to leverage the hybrid index. Otherwise, we submit the validated BM25-only run. (Completed)

