# Next Steps

## Priority 1: Smoke Test Validation [DONE - in final iteration]
* **Estimated Time:** Done
* **Expected Impact:** Ensures no bugs in pipeline before running on 100k
* **Dependencies:** None
* **Status:** RUNNING (final iteration after pool-size bug fix)

## Priority 2: Precompute on 100k Candidates [IN PROGRESS]
* **Estimated Time:** ~30-40 mins total
* **Expected Impact:** CRITICAL — produces all artifacts needed for ranking
* **Dependencies:** None (running in background)
* **Status:** IN PROGRESS — Feature extraction ~90% complete. BM25 + embedding generation next.

## Priority 3: Run rank.py on Full Dataset
* **Estimated Time:** ~2-5 minutes
* **Expected Impact:** Produces the final submission.csv
* **Dependencies:** Priority 2 must complete
* **Status:** PENDING

## Priority 4: Validate Submission
* **Estimated Time:** 30 seconds
* **Expected Impact:** Catches format errors before submission
* **Dependencies:** Priority 3 must complete
* **Status:** PENDING — Command: `python INSTRUCTIONS/validate_submission.py submission.csv`

## Priority 5: Fill submission_metadata.yaml and Submit
* **Estimated Time:** 5 minutes
* **Expected Impact:** Required for submission
* **Dependencies:** Priority 4 must complete
* **Status:** PENDING — File created at `submission_metadata.yaml` (fill team name, GitHub repo, sandbox link)
