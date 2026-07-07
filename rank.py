import argparse
import json
import pickle
import re
import time
from datetime import datetime, date
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
REFERENCE_DATE = date(2026, 6, 28)

JD_REQUIREMENTS_TEXT = """
Senior AI Engineer founding team machine learning embeddings retrieval ranking LLMs fine-tuning.
Production experience embeddings-based retrieval systems sentence-transformers deployed real users.
Vector databases hybrid search Pinecone Weaviate Qdrant Milvus OpenSearch Elasticsearch FAISS.
Evaluation frameworks ranking systems NDCG MRR MAP offline online A/B testing.
Strong Python production code quality.
Hybrid retrieval dense sparse BM25 semantic search candidate-JD matching at scale.
LLM fine-tuning LoRA QLoRA PEFT learning-to-rank XGBoost neural LLM large language model.
5-9 years applied ML product companies shipped end-to-end ranking search recommendation systems.
Retrieval augmented generation RAG NLP natural language processing information retrieval.
ML Engineer AI Engineer machine learning engineer data scientist recommendation systems engineer.
Search engineer ranking engineer NLP engineer embeddings retrieval production deployment.
embeddings retrieval ranking recommendation search machine learning NLP transformers PyTorch.
FAISS vector database retrieval evaluation A/B testing search relevance production ML systems.
"""

MIN_YOE = 3.0
HARD_MIN_YOE = 2.0
MAX_NOTICE_SOFT = 90
MAX_NOTICE_HARD = 150

BM25_TOP_K = 3000
DENSE_TOP_K = 3000
RRF_K_CONSTANT = 60
RETRIEVAL_POOL = 1000

WEIGHTS = {
    "hybrid_rrf": 0.35,
    "title_career": 0.30,
    "skill_evidence": 0.15,
    "availability": 0.12,
    "location": 0.05,
    "education": 0.03
}


def reciprocal_rank_fusion(ranked_lists: list, k: int = RRF_K_CONSTANT) -> dict:
    rrf_scores = {}
    for ranked_list in ranked_lists:
        for rank, candidate_id in enumerate(ranked_list):
            rrf_scores[candidate_id] = rrf_scores.get(candidate_id, 0.0) + 1.0 / (k + rank + 1)
    return rrf_scores


def min_max_normalize(series: pd.Series, clip_upper: float = None) -> pd.Series:
    s_min = series.min()
    s_max = series.max()
    if s_max == s_min:
        return pd.Series([0.5] * len(series), index=series.index)
    normalized = (series - s_min) / (s_max - s_min)
    if clip_upper:
        normalized = normalized.clip(upper=clip_upper)
    return normalized


def generate_reasoning(row: pd.Series, rank: int) -> str:
    parts = []

    title = row.get("current_title", "Unknown")
    years_of_experience = row.get("yoe", 0)
    ai_months = int(row.get("ai_months", 0))
    title_tier = int(row.get("title_tier", 0))

    ai_skills = int(row.get("ai_skill_count", 0))
    skill_quality = float(row.get("skill_quality_score", 0))
    production_verbs_count = int(row.get("production_verb_count", 0))

    days_inactive = int(row.get("days_since_active", 9999))
    recruiter_response_rate = float(row.get("recruiter_response_rate", 0))
    notice_period = int(row.get("notice_period", 90))
    open_to_work = bool(row.get("open_to_work", False))

    if title_tier == 2:
        parts.append(f"{title} with {years_of_experience:.1f} yrs experience")
    elif title_tier == 1:
        parts.append(f"{title} ({years_of_experience:.1f} yrs) with adjacent AI/ML background")
    else:
        parts.append(f"{title} with {years_of_experience:.1f} yrs experience (non-standard title path)")

    if ai_skills > 0:
        parts[-1] += f"; {ai_skills} core AI/ML skills"

    if skill_quality > 1.5:
        parts[-1] += f" at advanced/expert proficiency with meaningful tenure"

    if production_verbs_count > 5:
        parts[-1] += f"; strong production evidence ({production_verbs_count} action verbs in career descriptions)"

    concerns = []
    strengths = []

    if days_inactive < 30:
        strengths.append("active in last 30 days")
    elif days_inactive < 90:
        strengths.append(f"active {days_inactive}d ago")
    else:
        concerns.append(f"last active {days_inactive}d ago — may not be actively looking")

    if recruiter_response_rate >= 0.7:
        strengths.append(f"strong recruiter response rate ({recruiter_response_rate:.0%})")
    elif recruiter_response_rate < 0.3:
        concerns.append(f"low recruiter response rate ({recruiter_response_rate:.0%})")

    if notice_period <= 30:
        strengths.append(f"{notice_period}-day notice period")
    elif notice_period > 90:
        concerns.append(f"long notice period ({notice_period} days)")

    if not open_to_work and days_inactive > 60:
        concerns.append("not flagged open-to-work")

    second = ""
    if strengths:
        second += "Strengths: " + ", ".join(strengths) + "."
    if concerns:
        second += (" " if second else "") + "Concerns: " + "; ".join(concerns) + "."

    reasoning = " ".join(parts) + (". " + second if second else ".")
    if len(reasoning) > 300:
        reasoning = reasoning[:297] + "..."
    return reasoning.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--out", default="./submission.csv")
    parser.add_argument("--artifacts", default="./artifacts/")
    parser.add_argument("--jd", default="./INSTRUCTIONS/job_description.txt")
    args = parser.parse_args()

    t_total = time.time()
    artifacts_dir = Path(args.artifacts)

    print("Loading indexing files...")
    t0 = time.time()

    faiss_path = artifacts_dir / "faiss.index"
    is_vector_search_enabled = faiss_path.exists()
    if not is_vector_search_enabled:
        print("faiss.index not found. Running in BM25-only fallback mode.")

    index = None
    if is_vector_search_enabled:
        index = faiss.read_index(str(faiss_path))
        print(f"FAISS index loaded. Count: {index.ntotal:,}")

    bm25_path = artifacts_dir / "bm25.pkl"
    with open(bm25_path, "rb") as f:
        bm25 = pickle.load(f)
    print("BM25 lexical index loaded.")

    ids_path = artifacts_dir / "candidate_ids.json"
    with open(ids_path) as f:
        all_candidate_ids = json.load(f)

    features_path = artifacts_dir / "features.parquet"
    candidate_features_df = pd.read_parquet(features_path)
    candidate_features_df = candidate_features_df.set_index("candidate_id")

    print(f"Loaded all files in {time.time()-t0:.1f}s")
    print(f"Honeypots in parquet: {candidate_features_df['is_honeypot'].sum()}")

    print("Reading job description details...")
    t1 = time.time()
    jd_text = JD_REQUIREMENTS_TEXT
    jd_path = Path(args.jd)
    if jd_path.exists():
        jd_text = jd_path.read_text(encoding="utf-8") + "\n" + JD_REQUIREMENTS_TEXT

    jd_embedding = None
    if is_vector_search_enabled:
        print("Generating query embeddings...")
        model = SentenceTransformer(EMBEDDING_MODEL)
        jd_embedding = model.encode(
            [jd_text], convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")
        print(f"JD encoded in {time.time()-t1:.1f}s")

    print("Running initial candidate retrieval...")
    t2 = time.time()

    bm25_pool_size = BM25_TOP_K if is_vector_search_enabled else 5000
    raw_jd_tokens = jd_text.lower().split()
    
    stop_words = {
        "and", "or", "the", "with", "for", "in", "of", "to", "a", "an", "at", "by", "on",
        "engineer", "developer", "experience", "production", "companies", "applied", 
        "strong", "quality", "years", "team", "scale", "real", "users", "frameworks", 
        "testing", "code", "large", "senior", "staff", "lead", "principal", "founding",
        "systems", "system", "product", "shipped", "end-to-end", "augmented", "generation",
        "management", "professional", "building", "background"
    }
    filtered_jd_tokens = list({token for token in raw_jd_tokens if token not in stop_words and len(token) > 2})
    
    bm25_scores = bm25.get_scores(filtered_jd_tokens)
    top_bm25_indices = np.argsort(bm25_scores)[::-1][:bm25_pool_size]
    bm25_ranked_ids = [all_candidate_ids[i] for i in top_bm25_indices]
    print(f"BM25 retrieval candidate count: {len(bm25_ranked_ids)}")

    if is_vector_search_enabled and index is not None and jd_embedding is not None:
        distances, indices = index.search(jd_embedding, DENSE_TOP_K)
        dense_ranked_ids = [all_candidate_ids[i] for i in indices[0] if i >= 0]
        print(f"FAISS retrieval candidate count: {len(dense_ranked_ids)}")

        reciprocal_rank_scores = reciprocal_rank_fusion([dense_ranked_ids, bm25_ranked_ids])
        rrf_sorted = sorted(reciprocal_rank_scores.items(), key=lambda x: x[1], reverse=True)
        retrieved_candidate_ids = [candidate_id for candidate_id, _ in rrf_sorted[:RETRIEVAL_POOL]]
        print(f"Merged lists using RRF. Retained: {len(retrieved_candidate_ids)}")
    else:
        retrieved_candidate_ids = bm25_ranked_ids[:5000]
        reciprocal_rank_scores = {candidate_id: float(bm25_scores[top_bm25_indices[i]])
                      for i, candidate_id in enumerate(retrieved_candidate_ids)}
        print(f"BM25 fallback. Retained: {len(retrieved_candidate_ids)}")

    print(f"Retrieval complete in {time.time()-t2:.1f}s")

    print("Filtering candidates...")
    t3 = time.time()

    filtered_pool_df = candidate_features_df.loc[candidate_features_df.index.isin(retrieved_candidate_ids)].copy()
    filtered_pool_df["rrf_score"] = filtered_pool_df.index.map(reciprocal_rank_scores)
    initial_pool_size = len(filtered_pool_df)

    filtered_pool_df = filtered_pool_df[~filtered_pool_df["is_honeypot"]]
    removed_honeypots_count = initial_pool_size - len(filtered_pool_df)

    filtered_pool_df = filtered_pool_df[filtered_pool_df["yoe"] >= HARD_MIN_YOE]
    removed_junior_candidates_count = initial_pool_size - removed_honeypots_count - len(filtered_pool_df)

    print(f"Removed {removed_honeypots_count} honeypots, {removed_junior_candidates_count} junior candidates.")
    print(f"Pool count after filters: {len(filtered_pool_df)}")

    print("Scoring and reranking...")
    t4 = time.time()

    filtered_pool_df["rrf_norm"] = min_max_normalize(filtered_pool_df["rrf_score"])

    filtered_pool_df["title_score_raw"] = filtered_pool_df["title_tier"] / 2.0
    filtered_pool_df["ai_months_norm"] = min_max_normalize(filtered_pool_df["ai_months"].clip(upper=60))
    filtered_pool_df["title_career_norm"] = (
        filtered_pool_df["title_score_raw"] * 0.6
        + filtered_pool_df["ai_months_norm"] * 0.4
    )

    filtered_pool_df.loc[filtered_pool_df["is_disqualifying_title"] & (filtered_pool_df["title_tier"] == 0), "title_career_norm"] *= 0.3
    filtered_pool_df.loc[filtered_pool_df["is_pure_consulting"], "title_career_norm"] *= 0.7

    filtered_pool_df["ai_skill_norm"] = min_max_normalize(filtered_pool_df["ai_skill_count"])
    filtered_pool_df["skill_q_norm"] = min_max_normalize(filtered_pool_df["skill_quality_score"])
    filtered_pool_df["prod_verb_norm"] = min_max_normalize(filtered_pool_df["production_verb_count"])
    filtered_pool_df["asp_penalty"] = (
        1.0 - min_max_normalize(filtered_pool_df["aspiration_flag_count"]).clip(upper=0.5)
    )
    filtered_pool_df["skill_evidence_norm"] = (
        filtered_pool_df["ai_skill_norm"] * 0.3
        + filtered_pool_df["skill_q_norm"] * 0.4
        + filtered_pool_df["prod_verb_norm"] * 0.2
        + filtered_pool_df["asp_penalty"] * 0.1
    )

    def yoe_score(yoe):
        if yoe < HARD_MIN_YOE:
            return 0.0
        elif yoe < 4:
            return 0.4
        elif yoe <= 9:
            return 1.0
        else:
            return 0.85
    filtered_pool_df["yoe_score"] = filtered_pool_df["yoe"].apply(yoe_score)

    filtered_pool_df["availability_norm"] = min_max_normalize(
        filtered_pool_df["availability_score"] * 0.6 + filtered_pool_df["engagement_score"] * 0.4
    )
    filtered_pool_df.loc[filtered_pool_df["notice_period"] > MAX_NOTICE_HARD, "availability_norm"] *= 0.5

    filtered_pool_df["location_norm"] = filtered_pool_df["location_score"]
    filtered_pool_df["edu_norm"] = filtered_pool_df["edu_tier_score"]

    filtered_pool_df["final_score"] = (
        filtered_pool_df["rrf_norm"] * WEIGHTS["hybrid_rrf"]
        + filtered_pool_df["title_career_norm"] * WEIGHTS["title_career"]
        + filtered_pool_df["skill_evidence_norm"] * WEIGHTS["skill_evidence"]
        + filtered_pool_df["availability_norm"] * WEIGHTS["availability"]
        + filtered_pool_df["location_norm"] * WEIGHTS["location"]
        + filtered_pool_df["edu_norm"] * WEIGHTS["education"]
    )
    
    filtered_pool_df["final_score"] = filtered_pool_df["final_score"] * (0.7 + 0.3 * filtered_pool_df["yoe_score"])

    print(f"Reranking done in {time.time()-t4:.1f}s")

    print("Selecting top 100 candidates...")
    
    filtered_pool_df = filtered_pool_df.sort_values(
        by=["final_score", "candidate_id"],
        ascending=[False, True]
    )

    top_candidates_df = filtered_pool_df.head(100).copy()
    top_candidates_df = top_candidates_df.reset_index()

    raw_scores = top_candidates_df["final_score"].values
    s_min, s_max = raw_scores.min(), raw_scores.max()
    if s_max > s_min:
        normalized_output = 0.1 + 0.89 * (raw_scores - s_min) / (s_max - s_min)
        normalized_output = normalized_output[::-1][::-1]
    else:
        step = 0.89 / 99 if len(top_candidates_df) > 1 else 0.0
        normalized_output = [0.99 - i * step for i in range(len(top_candidates_df))]

    top_candidates_df["output_score"] = normalized_output

    for i in range(1, len(top_candidates_df)):
        if top_candidates_df.iloc[i]["output_score"] > top_candidates_df.iloc[i-1]["output_score"]:
            top_candidates_df.iloc[i, top_candidates_df.columns.get_loc("output_score")] = top_candidates_df.iloc[i-1]["output_score"]

    top_candidates_df["reasoning"] = top_candidates_df.apply(
        lambda row: generate_reasoning(row, int(row.name) + 1), axis=1
    )

    final_output_count = len(top_candidates_df)
    if final_output_count < 100:
         print(f"Warning: Only {final_output_count} candidates found. Validator expects exactly 100.")

    top_candidates_df["score"] = top_candidates_df["output_score"].round(4)

    top_candidates_df = top_candidates_df.sort_values(
        by=["score", "candidate_id"],
        ascending=[False, True]
    ).reset_index(drop=True)

    submission_df = pd.DataFrame({
        "candidate_id": top_candidates_df["candidate_id"].values,
        "rank": range(1, final_output_count + 1),
        "score": top_candidates_df["score"].values,
        "reasoning": top_candidates_df["reasoning"].values,
    })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    submission_df.to_csv(out_path, index=False)

    print(f"Output saved to {out_path.resolve()}")
    
    print("\nTop 10 candidates selected:")
    for _, row in submission_df.head(10).iterrows():
        title = top_candidates_df[top_candidates_df["candidate_id"] == row["candidate_id"]]["current_title"].values[0]
        yoe = top_candidates_df[top_candidates_df["candidate_id"] == row["candidate_id"]]["yoe"].values[0]
        print(f"  Rank {int(row['rank'])}: {row['candidate_id']} | {title} | {yoe:.1f} yrs | Score: {row['score']:.4f}")


if __name__ == "__main__":
    main()
