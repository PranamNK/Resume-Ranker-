# Engineering Decisions

## Decision 1: Offline Pre-computation vs Online Ranking
* **Problem:** The ranking script must run in under 5 minutes on a CPU, no GPUs allowed. Generating embeddings for 100k candidates takes hours on CPU.
* **Options considered:**
  * Sample the dataset randomly to fit in 5 minutes (massive quality loss).
  * Use an extremely small embedding model online (still too slow for 100k, quality loss).
  * Do all heavy lifting offline and only run retrieval online.
* **Decision:** Offline Pre-computation. We will generate FAISS indexes, BM25 indexes, and structured features offline.
* **Reasoning:** The hackathon rules state *"Pre-computation may exceed the 5-minute window, but the ranking step that produces the CSV must complete within it."* This loophole allows us to use high-quality embeddings and complex feature extraction offline.
* **Pros:** Guarantees compliance with the 5-min CPU limit. Allows use of sophisticated embedding models and heuristics.
* **Cons:** Requires managing disk artifacts (indexes, feature files) and ensuring they load correctly in the sandbox.
* **Future reconsideration:** None, this is mathematically necessary given the constraints.

## Decision 2: Dropping LLM APIs for Ranking
* **Problem:** Cross-Encoders are vulnerable to QA-entailment traps, so an LLM-as-a-judge was proposed.
* **Options considered:**
  * Call OpenAI/Anthropic API for Top 100.
  * Use local Cross-Encoder.
* **Decision:** Drop hosted LLM APIs entirely.
* **Reasoning:** Section 3 of the hackathon spec strictly forbids calling hosted LLM APIs during the ranking step. We will instead rely on pre-computed regex-based "Evidence Extraction" (action verbs) combined with Dense + BM25 scores to simulate rigorous evaluation.
* **Pros:** 100% compliant with rules.
* **Cons:** Slightly lower reasoning quality than a frontier LLM.
* **Future reconsideration:** If we can find a local NLI model that runs under 1 minute for 100 candidates on CPU, we may swap it in for Stage 3.

## Decision 3: Reciprocal Rank Fusion over Score Fusion
* **Problem:** How to merge BM25 (scores in arbitrary absolute range) with FAISS (cosine similarity in [0,1])?
* **Options considered:**
  * Normalize each score to [0,1] and average.
  * Use a linear combination of normalized scores.
  * Reciprocal Rank Fusion (RRF) using only rank position.
* **Decision:** RRF.
* **Reasoning:** BM25 scores are not comparable across queries. Normalizing requires knowing the score distribution in advance. RRF is score-agnostic — it only uses rank position, making it robust to any score distribution. This is the industry standard approach (Cormack et al., 2009).
* **Pros:** No calibration needed, robust, proven in production.
* **Cons:** Loses absolute score magnitude — a very strong BM25 hit looks the same as a weak one if it's rank 1 in both lists. RRF k=60 is standard but may not be optimal for this domain.
* **Future reconsideration:** Could tune k constant empirically if we had ground truth labels.

## Decision 4: Final Score Weight Calibration
* **Problem:** How to weight the 6 scoring components?
* **Options considered:**
  * Equal weights (1/6 each).
  * Learned weights from ground truth (no ground truth available).
  * Expert-calibrated weights based on JD analysis.
* **Decision:** Expert calibration from JD analysis.
  * hybrid_rrf: 0.40 — Retrieval signal is the foundation.
  * title_career: 0.25 — JD explicitly disqualifies wrong-title candidates.
  * skill_evidence: 0.15 — Production evidence matters but is noisy.
  * availability: 0.12 — JD explicitly says behavioral signals matter.
  * location: 0.05 — JD prefers Pune/Noida but is flexible.
  * education: 0.03 — JD barely mentions education.
* **Reasoning:** The JD text explicitly tells us what the hiring manager cares about. We just read it.
* **Pros:** Directly grounded in the actual hiring criteria.
* **Cons:** Not optimized empirically. Could be over/under-weighting.
* **Future reconsideration:** If scores look off after seeing Top 10 candidates, can tune manually.

## Decision 5: Weight Re-Calibration After 100k Data Analysis
* **Problem:** Initial weights assumed balanced candidate distribution. Real data showed 68% disqualifying titles and only 907 (0.9%) true positive AI candidates.
* **Options considered:**
  * Keep original weights (0.40 hybrid, 0.25 title_career)
  * Increase title_career to discriminate harder against the 68% disqualifying mass
* **Decision:** Re-calibrated to `hybrid_rrf=0.35, title_career=0.30`.
* **Reasoning:** With 907 true positives in 100k, the title_career signal is the most discriminative feature. The hybrid retrieval already captures semantic intent; the title_career weight now pushes AI-titled candidates higher in the final score.
* **Pros:** Better discrimination against HR Managers, Accountants, etc. who may have high BM25 scores due to AI keyword exposure.
* **Cons:** Slightly lower weight on pure semantic similarity. Acceptable tradeoff.
* **Also:** Increased BM25_TOP_K and DENSE_TOP_K from 2000 to 3000, and RETRIEVAL_POOL from 500 to 1000 to maximize recall of the 907 true positives.
