# Known Issues

## Resolved
- ~~**pyarrow not installed:**~~ Fixed. Added pyarrow and fastparquet to requirements.txt.
- ~~**Unicode checkmark character (✓) fails on Windows cp1252:**~~ Fixed. Replaced with `[OK]` in both precompute.py and rank.py.
- ~~**AI_TITLES_TIER1 too narrow:**~~ Fixed. Added `recommendation systems engineer`, `junior ml engineer`, and 10+ other variants found in sample data.

## Active

* **BM25 memory on 100k candidates:** BM25 index with 100k documents and large vocabularies may consume 2-4GB RAM. Monitor during precompute.py run.

* **Honeypot detection may have false negatives:** The 3 honeypot detection rules cover the organizer's stated examples. But if honeypots are constructed differently (e.g., impossible skill combinations), they may leak through. Mitigation: the title_tier and skill_evidence scoring naturally deprioritizes them.

* **No validation that all 100k candidate_ids are in features.parquet:** If a candidate fails to parse, it will be silently skipped. The FAISS index order must match candidate_ids.json exactly — this is guaranteed by writing them in the same loop.

* **BM25 tokenization is whitespace-only:** Does not handle compound words (e.g., "machine-learning" vs "machine learning"). May cause minor recall issues on edge cases.

* **Score calibration is not empirically validated:** Weight values (0.40, 0.25, 0.15, 0.12, 0.05, 0.03) are expert-estimated from JD reading. May not be globally optimal.

* **Reasoning strings may sound templated:** The reasoning generator follows a consistent structure. Spec penalizes all-identical reasoning. Each candidate produces unique reasoning due to different values, but the sentence pattern is consistent. This is acceptable per spec ("try to be specific and honest").

* **Precompute runtime unknown for 100k:** Estimated 30-40 minutes for embedding generation on CPU. If longer, may exceed available time before submission deadline.
