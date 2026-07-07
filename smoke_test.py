import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

def run_smoke_test():
    print("=" * 60)
    print("SMOKE TEST: Running pipeline on 50 sample candidates")
    print("=" * 60)

    import importlib.util
    spec = importlib.util.spec_from_file_location("precompute", "precompute.py")
    precompute = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(precompute)

    sample_path = Path("INSTRUCTIONS/sample_candidates.json")
    if not sample_path.exists():
        print("ERROR: sample_candidates.json not found in INSTRUCTIONS/")
        sys.exit(1)

    with open(sample_path) as f:
        candidates = json.load(f)

    print(f"Loaded {len(candidates)} test profiles")

    print("Testing extract_features...")
    features = [precompute.extract_features(candidate) for candidate in candidates]
    features_df = pd.DataFrame(features)

    print(f"  Honeypots: {features_df['is_honeypot'].sum()}")
    print(f"  Mismatched/disqualifying titles: {features_df['is_disqualifying_title'].sum()}")
    print(f"  Pure consulting count: {features_df['is_pure_consulting'].sum()}")

    print("\n  Sample titles:")
    title_counts = features_df["current_title"].value_counts().head(5)
    for title, count in title_counts.items():
        print(f"    {title}: {count}")

    print("\nTesting build_candidate_text...")
    candidate_texts = [precompute.build_candidate_text(candidate) for candidate in candidates]
    avg_len = sum(len(text) for text in candidate_texts) / len(candidate_texts)
    print(f"  Average candidate text block size: {avg_len:.0f} characters")

    print("\nRunning mini ranking test...")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)

        sample_jsonl = tmp_path / "sample.jsonl"
        with open(sample_jsonl, "w") as f:
            for candidate in candidates:
                f.write(json.dumps(candidate) + "\n")

        import sys
        orig_argv = sys.argv
        sys.argv = [
            "precompute.py",
            "--candidates", str(sample_jsonl),
            "--out", str(tmp_path / "artifacts")
        ]
        precompute.main()
        sys.argv = orig_argv

        spec2 = importlib.util.spec_from_file_location("rank", "rank.py")
        rank_module = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(rank_module)

        out_csv = tmp_path / "submission.csv"
        sys.argv = [
            "rank.py",
            "--candidates", str(sample_jsonl),
            "--out", str(out_csv),
            "--artifacts", str(tmp_path / "artifacts"),
            "--jd", "INSTRUCTIONS/job_description.txt"
        ]
        rank_module.main()
        sys.argv = orig_argv

        submission_df = pd.read_csv(out_csv)
        print("\n  Top candidates from test pool:")
        for _, row in submission_df.head(10).iterrows():
            print(f"    Rank {int(row['rank'])}: {row['candidate_id']} | Score: {row['score']:.4f}")
            print(f"      Reason: {row['reasoning'][:100]}...")

        print("\nRunning format validator check...")
        import subprocess
        validator_result = subprocess.run(
            [sys.executable, "INSTRUCTIONS/validate_submission.py", str(out_csv)],
            capture_output=True, text=True
        )
        
        if validator_result.returncode == 0:
            print("  [PASS] Test CSV format is fully VALID.")
        else:
            print("  [FAIL] Format check failed:")
            print(validator_result.stdout)
            print(validator_result.stderr)

    print("\n" + "=" * 60)
    print("SMOKE TEST DONE")
    print("=" * 60)


if __name__ == "__main__":
    run_smoke_test()
