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
from tqdm import tqdm

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
BATCH_SIZE = 512
REFERENCE_DATE = date(2026, 6, 28)

AI_TITLES_TIER1 = {
    "ai engineer", "ml engineer", "machine learning engineer",
    "senior ai engineer", "staff ai engineer", "principal ai engineer",
    "senior ml engineer", "staff ml engineer", "principal ml engineer",
    "applied scientist", "applied ml scientist", "research engineer",
    "nlp engineer", "search engineer", "ranking engineer",
    "retrieval engineer", "recommendation engineer",
    "recommendation systems engineer", "search relevance engineer",
    "data scientist", "senior data scientist", "staff data scientist",
    "deep learning engineer", "llm engineer", "ai researcher",
    "generative ai engineer", "computer vision engineer",
    "junior ml engineer", "junior ai engineer",
    "senior machine learning engineer", "senior data scientist",
    "machine learning scientist", "applied ml engineer",
}

AI_TITLES_TIER2 = {
    "backend engineer", "software engineer", "data engineer",
    "platform engineer", "infrastructure engineer", "devops engineer",
    "senior software engineer", "senior backend engineer",
    "senior data engineer", "full stack engineer", "full stack developer",
    "cloud engineer", "cloud architect", "solutions architect",
    "java developer", "python developer", "mobile developer",
    "frontend engineer", "frontend developer", "ios developer",
    "android developer", "qa engineer", "sre", "site reliability engineer",
    ".net developer", "golang engineer", "rust engineer",
}

DISQUALIFYING_TITLES = {
    "hr manager", "marketing manager", "operations manager",
    "accountant", "sales executive", "content writer",
    "graphic designer", "civil engineer", "mechanical engineer",
    "customer support", "project manager", "business analyst",
    "product manager", "finance manager",
}

CORE_AI_SKILLS = {
    "embeddings", "vector database", "faiss", "pinecone", "weaviate", "qdrant",
    "milvus", "opensearch", "elasticsearch", "sentence-transformers",
    "hugging face", "transformers", "pytorch", "tensorflow",
    "scikit-learn", "sklearn", "xgboost", "lightgbm",
    "retrieval", "ranking", "reranking", "bm25", "hybrid search",
    "llm", "large language model", "gpt", "llama", "mistral", "bert",
    "fine-tuning", "finetuning", "lora", "qlora", "peft",
    "rag", "retrieval augmented generation",
    "ndcg", "mrr", "map", "evaluation", "a/b testing",
    "recommendation system", "search relevance",
    "natural language processing", "nlp",
    "machine learning", "deep learning", "neural network",
}

CONSULTING_FIRMS = {
    "tcs", "tata consultancy", "infosys", "wipro", "accenture",
    "cognizant", "capgemini", "hcl", "tech mahindra",
}

PRODUCTION_VERBS = re.compile(
    r"\b(built|designed|architected|deployed|shipped|owned|led|scaled|"
    r"developed|implemented|created|launched|migrated|optimized|improved|"
    r"reduced|increased|grew|delivered|managed|established|drove)\b",
    re.IGNORECASE,
)

ASPIRATION_PATTERNS = re.compile(
    r"\b(interested in|learning|exploring|experimenting|passionate about|"
    r"excited about|aspiring|hobby project|side project|kaggle|tutorial|"
    r"read about|studying|self-taught|bootcamp)\b",
    re.IGNORECASE,
)

def build_candidate_text(candidate: dict) -> str:
    parts = []
    profile = candidate.get("profile", {})
    
    title = profile.get("current_title", "")
    headline = profile.get("headline", "")
    if title:
        parts.append(f"Current Title: {title}.")
    if headline:
        parts.append(f"Headline: {headline}.")
        
    summary = profile.get("summary", "")
    if summary:
        parts.append(f"Summary: {summary}")
        
    for job in candidate.get("career_history", []):
        role = job.get("title", "")
        company = job.get("company", "")
        desc = job.get("description", "")
        duration_months = job.get("duration_months", 0)
        if role or desc:
            parts.append(f"Role: {role} at {company} ({duration_months}mo). {desc}")
            
    strong_skills = [
        skill["name"] for skill in candidate.get("skills", [])
        if skill.get("proficiency") in ("advanced", "expert")
        and skill.get("duration_months", 0) >= 6
    ]
    if strong_skills:
        parts.append(f"Core Skills: {', '.join(strong_skills)}.")
        
    certification_names = [cert.get("name", "") for cert in candidate.get("certifications", [])]
    if certification_names:
        parts.append(f"Certifications: {', '.join(certification_names)}.")
        
    return " ".join(parts).strip()


def extract_features(candidate: dict) -> dict:
    candidate_id = candidate["candidate_id"]
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    career = candidate.get("career_history", [])
    skills = candidate.get("skills", [])
    education = candidate.get("education", [])

    current_title = profile.get("current_title", "").lower().strip()
    title_tier = 0
    if any(t in current_title for t in AI_TITLES_TIER1):
        title_tier = 2
    elif any(t in current_title for t in AI_TITLES_TIER2):
        title_tier = 1

    is_disqualifying_title = any(t in current_title for t in DISQUALIFYING_TITLES)
    years_of_experience = float(profile.get("years_of_experience", 0))

    ai_months = 0
    total_production_verbs = 0
    total_aspiration_flags = 0
    all_companies_lower = []

    for job in career:
        desc = job.get("description", "")
        job_title = job.get("title", "").lower()
        company = job.get("company", "").lower()
        all_companies_lower.append(company)
        duration_months = job.get("duration_months", 0)

        total_production_verbs += len(PRODUCTION_VERBS.findall(desc))
        total_aspiration_flags += len(ASPIRATION_PATTERNS.findall(desc))

        if any(t in job_title for t in AI_TITLES_TIER1) or any(t in job_title for t in AI_TITLES_TIER2):
            ai_months += duration_months

    is_pure_consulting = all(
        any(cf in company for cf in CONSULTING_FIRMS)
        for company in all_companies_lower
    ) and len(all_companies_lower) > 0

    skill_names_lower = [skill["name"].lower() for skill in skills]

    ai_skill_count = sum(
        1 for skill in skill_names_lower
        if any(ai_kw in skill or skill in ai_kw for ai_kw in CORE_AI_SKILLS)
    )

    skill_quality_score = 0.0
    for skill in skills:
        name = skill["name"].lower()
        is_ai_skill = any(ai_kw in name or name in ai_kw for ai_kw in CORE_AI_SKILLS)
        if not is_ai_skill:
            continue
        proficiency = skill.get("proficiency", "beginner")
        duration_months = skill.get("duration_months", 0)
        endorsements = skill.get("endorsements", 0)
        
        proficiency_weight = {"beginner": 0.1, "intermediate": 0.4, "advanced": 0.75, "expert": 1.0}.get(proficiency, 0.0)
        duration_weight = min(duration_months / 36.0, 1.0)
        endorsement_weight = min(endorsements / 50.0, 1.0)
        skill_quality_score += proficiency_weight * 0.5 + duration_weight * 0.3 + endorsement_weight * 0.2

    is_honeypot = False

    for job in career:
        start_str = job.get("start_date", "")
        if start_str:
            try:
                start_dt = datetime.strptime(start_str, "%Y-%m-%d").date()
                company_years = (REFERENCE_DATE - start_dt).days / 365.25
                if job.get("duration_months", 0) > company_years * 12 + 6:
                    is_honeypot = True
            except ValueError:
                pass

    expert_zero_duration = sum(
        1 for skill in skills
        if skill.get("proficiency") == "expert" and skill.get("duration_months", 0) == 0
    )
    if expert_zero_duration >= 5:
        is_honeypot = True

    total_career_months = sum(job.get("duration_months", 0) for job in career)
    if years_of_experience > 0 and total_career_months > 0:
        implied_yoe_from_history = total_career_months / 12.0
        if years_of_experience > implied_yoe_from_history * 1.5 + 5:
            is_honeypot = True

    edu_tier_score = 0.0
    tier_weights = {"tier_1": 1.0, "tier_2": 0.75, "tier_3": 0.5, "tier_4": 0.25, "unknown": 0.3}
    for education_record in education:
        tier = education_record.get("tier", "unknown")
        edu_tier_score = max(edu_tier_score, tier_weights.get(tier, 0.3))

    last_active_str = signals.get("last_active_date", "")
    days_since_active = 9999
    if last_active_str:
        try:
            last_active = datetime.strptime(last_active_str, "%Y-%m-%d").date()
            days_since_active = (REFERENCE_DATE - last_active).days
        except ValueError:
            pass

    recruiter_response_rate = float(signals.get("recruiter_response_rate", 0))
    interview_completion_rate = float(signals.get("interview_completion_rate", 0))
    offer_acceptance_rate = float(signals.get("offer_acceptance_rate", -1))
    github_score = float(signals.get("github_activity_score", -1))
    open_to_work = bool(signals.get("open_to_work_flag", False))
    notice_period = int(signals.get("notice_period_days", 90))
    profile_completeness = float(signals.get("profile_completeness_score", 0))
    saved_by_recruiters = int(signals.get("saved_by_recruiters_30d", 0))
    willing_to_relocate = bool(signals.get("willing_to_relocate", False))

    recency_score = max(0.0, 1.0 - days_since_active / 180.0)
    notice_score = max(0.0, 1.0 - notice_period / 90.0)
    availability_score = (
        recency_score * 0.4
        + float(open_to_work) * 0.3
        + notice_score * 0.2
        + float(willing_to_relocate) * 0.1
    )

    github_normalized = max(0.0, github_score / 100.0) if github_score >= 0 else 0.0
    offer_normalized = max(0.0, offer_acceptance_rate) if offer_acceptance_rate >= 0 else 0.5
    
    engagement_score = (
        recruiter_response_rate * 0.35
        + interview_completion_rate * 0.25
        + github_normalized * 0.2
        + offer_normalized * 0.1
        + min(saved_by_recruiters / 10.0, 1.0) * 0.1
    )

    location = profile.get("location", "").lower()
    country = profile.get("country", "").lower()
    preferred_locations = {"pune", "noida", "delhi", "gurugram", "gurgaon", "hyderabad", "mumbai", "bangalore", "bengaluru"}
    in_preferred_location = any(loc in location for loc in preferred_locations) or country == "india"
    location_score = 1.0 if in_preferred_location else (0.5 if willing_to_relocate else 0.2)

    company_size = profile.get("current_company_size", "")
    company_size_score = {
        "1-10": 0.7, "11-50": 0.85, "51-200": 0.9, "201-500": 0.95,
        "501-1000": 1.0, "1001-5000": 1.0, "5001-10000": 0.8, "10001+": 0.6
    }.get(company_size, 0.7)

    return {
        "candidate_id": candidate_id,
        "current_title": profile.get("current_title", ""),
        "yoe": years_of_experience,
        "title_tier": title_tier,
        "is_disqualifying_title": is_disqualifying_title,
        "is_honeypot": is_honeypot,
        "is_pure_consulting": is_pure_consulting,
        "ai_skill_count": ai_skill_count,
        "skill_quality_score": skill_quality_score,
        "ai_months": ai_months,
        "production_verb_count": total_production_verbs,
        "aspiration_flag_count": total_aspiration_flags,
        "edu_tier_score": edu_tier_score,
        "days_since_active": days_since_active,
        "open_to_work": open_to_work,
        "notice_period": notice_period,
        "recruiter_response_rate": recruiter_response_rate,
        "interview_completion_rate": interview_completion_rate,
        "github_score": github_score,
        "availability_score": availability_score,
        "engagement_score": engagement_score,
        "location_score": location_score,
        "company_size_score": company_size_score,
        "profile_completeness": profile_completeness,
        "saved_by_recruiters": saved_by_recruiters,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--out", default="./artifacts/")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading candidates from {args.candidates}...")
    t0 = time.time()

    candidates = []
    with open(args.candidates, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))

    print(f"Loaded {len(candidates):,} candidates. Time: {time.time()-t0:.1f}s")

    print("Extracting features...")
    t1 = time.time()
    features = [extract_features(candidate) for candidate in tqdm(candidates, desc="Features")]
    features_df = pd.DataFrame(features)
    
    features_path = out_dir / "features.parquet"
    features_df.to_parquet(features_path, index=False)
    print(f"Features saved to {features_path}. Done in {time.time()-t1:.1f}s")
    print(f"Honeypots detected: {features_df['is_honeypot'].sum()}")
    print(f"Disqualifying titles: {features_df['is_disqualifying_title'].sum()}")

    print("Processing resume text...")
    t2 = time.time()
    texts = [build_candidate_text(candidate) for candidate in tqdm(candidates, desc="Texts")]
    candidate_ids = [candidate["candidate_id"] for candidate in candidates]

    ids_path = out_dir / "candidate_ids.json"
    with open(ids_path, "w") as f:
        json.dump(candidate_ids, f)
    print(f"IDs index saved to {ids_path} in {time.time()-t2:.1f}s")

    print("Building BM25 index...")
    t3 = time.time()
    tokenized_docs = [text.lower().split() for text in tqdm(texts, desc="Tokenizing Docs")]
    bm25 = BM25Okapi(tokenized_docs)
    
    bm25_path = out_dir / "bm25.pkl"
    with open(bm25_path, "wb") as f:
        pickle.dump(bm25, f)
    print(f"BM25 index saved to {bm25_path}. Done in {time.time()-t3:.1f}s")

    print(f"Encoding text using model: {EMBEDDING_MODEL}...")
    t4 = time.time()
    model = SentenceTransformer(EMBEDDING_MODEL)

    all_embeddings = []
    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Embedding Batches"):
        batch = texts[i : i + BATCH_SIZE]
        embeddings_batch = model.encode(batch, convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True)
        all_embeddings.append(embeddings_batch)

    embeddings = np.vstack(all_embeddings).astype("float32")
    print(f"Embeddings dimension: {embeddings.shape}. Done in {time.time()-t4:.1f}s")

    embedding_dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(embedding_dimension)
    index.add(embeddings)
    
    faiss_path = out_dir / "faiss.index"
    faiss.write_index(index, str(faiss_path))
    print(f"FAISS index saved to {faiss_path} (vector count: {index.ntotal})")

    print(f"Precompute complete. Total runtime: {(time.time()-t0)/60:.1f} minutes")


if __name__ == "__main__":
    main()
