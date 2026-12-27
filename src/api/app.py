"""
FastAPI Academic Performance Prediction REST API Application (v2.0).

Provides real-time inference across 9 trained ML models, 20 raw + 8 engineered features,
local per-student feature attribution, batch cohort scoring, intervention simulations,
live benchmark telemetry, and Hugging Face Hub pre-trained model search & comparison.
"""

import json
import os
from pathlib import Path
from typing import Dict, Any, Optional, List
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import (
    StudentInput,
    PredictionResponse,
    FactorContribution,
    BatchPredictionRequest,
    BatchPredictionResponse,
    BatchPredictionItem,
    SimulationResponse,
    SimulationStep,
)
from src.dataset import DEFAULT_STUDENT_PROFILE, load_data
from src.features import engineer_features
from src.explainability import simulate_what_if_trajectory
from src.pretrained_hub import (
    PRETRAINED_CATALOG,
    search_huggingface_models,
    search_huggingface_datasets,
    benchmark_pretrained_models,
    predict_with_shalan1,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "saved_models"
REGISTRY_DIR = MODELS_DIR / "registry"
REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_DIR = PROJECT_ROOT / "data"

app = FastAPI(
    title="Student Academic Performance Predictor API",
    description="Enterprise ML Studio REST API with 9-model tournament, 28 features, and Hugging Face Pre-trained Hub.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_pipeline_cache: Dict[str, Any] = {}


def get_pipeline(model_slug: Optional[str] = None):
    """Load and cache the requested model pipeline (or champion by default)."""
    key = model_slug or "best_model"
    if key in _pipeline_cache:
        return _pipeline_cache[key], key

    if model_slug:
        candidate_path = REGISTRY_DIR / f"{model_slug}.joblib"
        if not candidate_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Model '{model_slug}' not found in registry.",
            )
        model_path = candidate_path
    else:
        model_path = MODELS_DIR / "best_model.joblib"
        if not model_path.exists():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Trained model not found at {model_path}. Run train.py first.",
            )

    try:
        loaded = joblib.load(model_path)
    except ModuleNotFoundError:
        fallback_path = MODELS_DIR / "best_model.joblib"
        if not fallback_path.exists():
            raise
        loaded = joblib.load(fallback_path)
    _pipeline_cache[key] = loaded
    return loaded, key


def _read_benchmark_report() -> Dict[str, Any]:
    report_path = REPORTS_DIR / "benchmark_results.json"
    if not report_path.exists():
        return {}
    with open(report_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_tier_details(score: float):
    if score >= 90.0:
        return "Grade A", "Dean's Honors / Outstanding Mastery", "🌟"
    elif score >= 80.0:
        return "Grade B", "Very Good / Strong Conceptual Grasp", "📘"
    elif score >= 70.0:
        return "Grade C", "Good / Satisfactory Academic Standing", "📗"
    elif score >= 60.0:
        return "Grade D", "Passing / Needs Academic Reinforcement", "⚠️"
    else:
        return "Grade F", "Academic Risk / Intensive Intervention Required", "🚨"


ATTRIBUTION_FEATURES = [
    ("previous_score", "Prior Exam Score"),
    ("quiz_average", "Quiz Average"),
    ("hours_studied", "Weekly Study Hours"),
    ("attendance_percent", "Class Attendance"),
    ("assignment_completion_rate", "Assignment Completion"),
    ("practice_papers_solved", "Practice Papers"),
    ("sleep_hours", "Nightly Sleep"),
    ("tutoring_sessions", "Tutoring Sessions"),
    ("stress_level", "Stress Level"),
    ("screen_time_hours", "Recreational Screen Time"),
    ("parental_involvement", "Parental Involvement"),
    ("motivation_level", "Motivation Level"),
]


def _compute_local_contributions(pipeline, data_dict: Dict[str, Any]) -> List[FactorContribution]:
    """Estimate per-feature point contribution relative to the cohort average profile."""
    baseline = DEFAULT_STUDENT_PROFILE.copy()
    # Batch all perturbations in one DataFrame call for sub-5ms speed
    rows = [baseline]
    perturbed_meta = []
    for feat, label in ATTRIBUTION_FEATURES:
        row = baseline.copy()
        row[feat] = data_dict.get(feat, baseline[feat])
        rows.append(row)
        perturbed_meta.append((feat, label))

    batch_df = pd.DataFrame(rows)
    preds = pipeline.predict(batch_df)
    base_pred = float(preds[0])

    contributions: List[FactorContribution] = []
    for idx, (feat, label) in enumerate(perturbed_meta, start=1):
        delta = round(float(preds[idx]) - base_pred, 2)
        contributions.append(
            FactorContribution(
                feature=feat,
                label=label,
                impact=delta,
                direction="positive" if delta >= 0 else "negative",
            )
        )

    contributions.sort(key=lambda c: abs(c.impact), reverse=True)
    return contributions[:8]


@app.get("/health", tags=["System"])
def health_check():
    pipeline_loaded = False
    try:
        get_pipeline()
        pipeline_loaded = True
    except Exception:
        pass

    report = _read_benchmark_report()
    return {
        "status": "HEALTHY",
        "service": "Student Academic Performance Predictor",
        "version": "2.0.0",
        "model_loaded": pipeline_loaded,
        "champion_model": report.get("champion_model", "Champion Pipeline"),
        "dataset_rows": report.get("dataset_summary", {}).get("total_rows", 20000),
        "total_features": report.get("dataset_summary", {}).get("total_pipeline_features", 28),
        "models_available": len(report.get("models", [])),
    }


@app.get("/v1/models", tags=["Models"])
def list_models():
    """Return all trained models in the tournament registry with live metrics."""
    report = _read_benchmark_report()
    return {
        "champion_model": report.get("champion_model"),
        "champion_slug": report.get("champion_slug"),
        "models": report.get("models", []),
    }


@app.post("/v1/predict", response_model=PredictionResponse, tags=["Forecasting"])
def predict_performance(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None, description="Optional model slug from /v1/models"),
):
    pipeline, resolved_key = get_pipeline(model_slug)
    data_dict = student.model_dump()
    df_row = pd.DataFrame([data_dict])

    pred = float(pipeline.predict(df_row)[0])
    bounded_pred = round(max(0.0, min(100.0, pred)), 1)
    tier_name, tier_label, icon = get_tier_details(bounded_pred)

    # Confidence interval derived from model test RMSE
    report = _read_benchmark_report()
    rmse = float(report.get("test_metrics", {}).get("RMSE", 2.5))
    if model_slug:
        for m in report.get("models", []):
            if m.get("slug") == model_slug:
                rmse = float(m.get("test_rmse", rmse))
                break

    ci_low = round(max(0.0, bounded_pred - 1.28 * rmse), 1)
    ci_high = round(min(100.0, bounded_pred + 1.28 * rmse), 1)

    # Compute engineered features live
    eng_df = engineer_features(df_row)
    engineered_dict = {
        k: round(float(eng_df[k].iloc[0]), 3)
        for k in [
            "study_efficiency",
            "academic_momentum",
            "sleep_deficit",
            "engagement_score",
            "study_sleep_balance",
            "digital_distraction_ratio",
            "formative_delta",
            "wellbeing_index",
        ]
    }

    contributions = _compute_local_contributions(pipeline, data_dict)
    effort_density = round(student.hours_studied / (student.tutoring_sessions + 1), 2)
    delta_prev = round(bounded_pred - student.previous_score, 1)

    strengths = []
    if student.previous_score >= 75:
        strengths.append(f"Strong prior exam baseline ({student.previous_score:.0f} pts)")
    if student.quiz_average >= student.previous_score:
        strengths.append(f"Positive formative momentum (+{student.quiz_average - student.previous_score:.1f} pts quiz gain)")
    if student.attendance_percent >= 85:
        strengths.append(f"Consistent lecture attendance ({student.attendance_percent:.0f}%)")
    if student.assignment_completion_rate >= 85:
        strengths.append(f"High coursework completion ({student.assignment_completion_rate:.0f}%)")
    if not strengths:
        strengths.append(f"Current academic anchor at {student.previous_score:.0f} pts prior baseline")

    recommendations = []
    if student.hours_studied < 10.0:
        recommendations.append("Increasing weekly study by +3 hours yields strong marginal score gains.")
    if student.sleep_hours < 7.0 or student.sleep_hours > 9.5:
        recommendations.append("Optimize nightly sleep toward 7.5-8.5 hrs to minimize cognitive sleep deficit.")
    if student.attendance_percent < 82.0:
        recommendations.append("Attendance below 82% creates syllabus coverage gaps; target 90%+.")
    if student.stress_level >= 7.0:
        recommendations.append("Elevated stress index (>=7/10); incorporate physical activity or pacing breaks.")
    if student.screen_time_hours >= 5.0:
        recommendations.append("High recreational screen time (>5 hrs/day) correlates with lower study retention.")
    if student.assignment_completion_rate < 80.0:
        recommendations.append("Boosting assignment completion above 85% unlocks attendance-coursework synergy.")

    model_display = report.get("champion_model", "Champion Pipeline")
    if model_slug:
        for m in report.get("models", []):
            if m.get("slug") == model_slug:
                model_display = m.get("name", model_slug)
                break

    return PredictionResponse(
        predicted_score=bounded_pred,
        confidence_interval=[ci_low, ci_high],
        model_used=model_display,
        grade_tier=tier_name,
        tier_label=tier_label,
        status_icon=icon,
        delta_vs_previous=delta_prev,
        effort_density_hrs_per_session=effort_density,
        engineered_features=engineered_dict,
        feature_contributions=contributions,
        behavioral_diagnostics={
            "strengths": strengths,
            "recommendations": recommendations or ["Current academic and wellbeing habits are well-balanced."],
        },
        input_features=data_dict,
    )


@app.post("/v1/predict/batch", response_model=BatchPredictionResponse, tags=["Forecasting"])
def predict_batch(payload: BatchPredictionRequest):
    """Run real-time batch scoring across an entire cohort of student records."""
    if not payload.students:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Student list cannot be empty.")

    pipeline, key = get_pipeline(payload.model_slug)
    rows = [s.model_dump() for s in payload.students]
    df_batch = pd.DataFrame(rows)
    eng_batch = engineer_features(df_batch)
    preds = np.clip(pipeline.predict(df_batch), 0.0, 100.0)

    items: List[BatchPredictionItem] = []
    at_risk = 0
    for idx, p in enumerate(preds):
        score = round(float(p), 1)
        tier_name, _, _ = get_tier_details(score)
        if score < 65.0:
            at_risk += 1
        items.append(
            BatchPredictionItem(
                index=idx + 1,
                predicted_score=score,
                grade_tier=tier_name,
                academic_momentum=round(float(eng_batch["academic_momentum"].iloc[idx]), 1),
                engagement_score=round(float(eng_batch["engagement_score"].iloc[idx]), 3),
            )
        )

    report = _read_benchmark_report()
    model_display = report.get("champion_model", key)
    if payload.model_slug:
        for m in report.get("models", []):
            if m.get("slug") == payload.model_slug:
                model_display = m.get("name", payload.model_slug)
                break

    return BatchPredictionResponse(
        count=len(items),
        model_used=model_display,
        average_score=round(float(np.mean(preds)), 1),
        at_risk_count=at_risk,
        predictions=items,
    )


@app.post("/v1/simulate", response_model=SimulationResponse, tags=["Sensitivity"])
def simulate_intervention(
    student: StudentInput,
    feature_name: str = "hours_studied",
    min_val: float = 1.0,
    max_val: float = 25.0,
    steps: int = 15,
    model_slug: Optional[str] = Query(default=None),
):
    pipeline, key = get_pipeline(model_slug)
    data_dict = student.model_dump()

    if feature_name not in data_dict:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown feature: {feature_name}",
        )

    vals = np.linspace(min_val, max_val, steps).tolist()
    traj_df = simulate_what_if_trajectory(pipeline, data_dict, feature_name, vals)

    sim_steps = [
        SimulationStep(value=round(float(row[feature_name]), 2), predicted_score=round(float(row["predicted_score"]), 1))
        for _, row in traj_df.iterrows()
    ]

    curr_val = float(data_dict[feature_name])
    curr_score = round(float(np.clip(pipeline.predict(pd.DataFrame([data_dict]))[0], 0.0, 100.0)), 1)

    report = _read_benchmark_report()
    model_display = report.get("champion_model", key)
    if model_slug:
        for m in report.get("models", []):
            if m.get("slug") == model_slug:
                model_display = m.get("name", model_slug)
                break

    return SimulationResponse(
        feature_name=feature_name,
        model_used=model_display,
        trajectory=sim_steps,
        current_value=curr_val,
        current_score=curr_score,
    )


@app.get("/v1/benchmarks", tags=["Analytics"])
def get_benchmarks():
    """Return real computed benchmark tournament results, feature importances, and residual samples."""
    report = _read_benchmark_report()
    if not report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Benchmark report not found. Run 'python train.py' first.",
        )
    return report


@app.get("/v1/dataset/summary", tags=["Data"])
def get_dataset_summary(sample_limit: int = Query(default=12, ge=1, le=50)):
    """Return live stats and sample records from the primary 20k dataset and external UCI benchmark."""
    primary_path = DATA_DIR / "student_data.csv"
    uci_path = DATA_DIR / "external" / "uci_student_performance.csv"
    hf10k_path = DATA_DIR / "external" / "hf_student_performance_10k.csv"

    report = _read_benchmark_report()
    samples = []
    if primary_path.exists():
        df_head = pd.read_csv(primary_path, nrows=sample_limit).fillna("N/A")
        samples = df_head.to_dict(orient="records")

    external_sources = []
    if uci_path.exists():
        df_uci = pd.read_csv(uci_path)
        external_sources.append({
            "name": "UCI Student Performance (Math + Portuguese)",
            "source": "Hugging Face (DElmazi/Student_Performance)",
            "rows": int(len(df_uci)),
            "columns": int(df_uci.shape[1]),
        })
    if hf10k_path.exists():
        df_10k = pd.read_csv(hf10k_path)
        external_sources.append({
            "name": "10K Student Performance Index",
            "source": "Hugging Face (imranx654/Student-Performance-Predictor)",
            "rows": int(len(df_10k)),
            "columns": int(df_10k.shape[1]),
        })

    return {
        "dataset_summary": report.get("dataset_summary", {}),
        "sample_records": samples,
        "external_sources": external_sources,
    }


@app.get("/v1/pretrained/catalog", tags=["Hugging Face Hub"])
def get_pretrained_catalog():
    """Return curated community pretrained models on Hugging Face Hub."""
    return {"catalog": PRETRAINED_CATALOG}


@app.get("/v1/pretrained/search", tags=["Hugging Face Hub"])
def search_pretrained_hub(
    query: str = Query(default="student performance", min_length=2),
    kind: str = Query(default="models", pattern="^(models|datasets)$"),
    limit: int = Query(default=10, ge=1, le=25),
):
    """Live-search Hugging Face Hub for pretrained models or datasets."""
    try:
        if kind == "datasets":
            items = search_huggingface_datasets(query=query, limit=limit)
        else:
            items = search_huggingface_models(query=query, limit=limit)
        return {"query": query, "kind": kind, "count": len(items), "results": items}
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"HF Hub query failed: {exc}")


@app.post("/v1/pretrained/benchmark", tags=["Hugging Face Hub"])
def run_pretrained_benchmark(refresh: bool = Query(default=False)):
    """Download and evaluate real Hugging Face pretrained models on benchmark datasets."""
    cache_path = REPORTS_DIR / "pretrained_benchmarks.json"
    if cache_path.exists() and not refresh:
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    results = benchmark_pretrained_models(DATA_DIR / "external")
    payload = {"benchmarks": results}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


@app.post("/v1/pretrained/predict", tags=["Hugging Face Hub"])
def run_pretrained_prediction(student: StudentInput):
    """Run live inference with the community Hugging Face Shalan1 RandomForest model."""
    try:
        pred = predict_with_shalan1(
            hours_studied=student.hours_studied,
            previous_score=student.previous_score,
            extracurricular=student.extracurricular,
            sleep_hours=student.sleep_hours,
            practice_papers_solved=student.practice_papers_solved,
        )
        tier_name, tier_label, icon = get_tier_details(pred)
        return {
            "repo_id": "Shalan1/student-performance-predictor-models",
            "predicted_score": pred,
            "grade_tier": tier_name,
            "tier_label": tier_label,
            "status_icon": icon,
        }
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"Pretrained inference failed: {exc}")


@app.get("/v1/system/registry-diagnostics", tags=["System"])
def get_registry_diagnostics():
    """Audit all trained model artifacts in the registry and dataset files on disk."""
    artifacts = []
    if REGISTRY_DIR.exists():
        for p in sorted(REGISTRY_DIR.glob("*.joblib")):
            artifacts.append({
                "slug": p.stem,
                "path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "size_kb": round(p.stat().st_size / 1024.0, 2),
                "available": True,
            })

    champion_exists = (MODELS_DIR / "best_model.joblib").exists()
    datasets = {}
    for name, path in [
        ("primary_20k", DATA_DIR / "student_data.csv"),
        ("uci_benchmark", DATA_DIR / "external" / "uci_student_performance.csv"),
        ("hf_10k_benchmark", DATA_DIR / "external" / "hf_student_performance_10k.csv"),
    ]:
        datasets[name] = {
            "available": path.exists(),
            "size_kb": round(path.stat().st_size / 1024.0, 2) if path.exists() else 0.0,
        }

    return {
        "status": "READY" if champion_exists and len(artifacts) > 0 else "DEGRADED",
        "champion_artifact_available": champion_exists,
        "registry_count": len(artifacts),
        "registry_artifacts": artifacts,
        "datasets": datasets,
    }


@app.post("/v1/predict/intervention-plan", tags=["Sensitivity"])
def generate_intervention_plan(
    student: StudentInput,
    target_score: float = Query(default=85.0, ge=50.0, le=100.0),
    model_slug: Optional[str] = Query(default=None),
):
    """Evaluate actionable academic levers and rank concrete interventions by projected score gain."""
    pipeline, _ = get_pipeline(model_slug)
    base_dict = student.model_dump()
    base_score = round(float(np.clip(pipeline.predict(pd.DataFrame([base_dict]))[0], 0.0, 100.0)), 1)

    candidate_levers = [
        ("hours_studied", "Increase weekly study time", min(25.0, round(student.hours_studied + 4.0, 1))),
        ("attendance_percent", "Raise lecture attendance", min(100.0, max(student.attendance_percent, 95.0))),
        ("assignment_completion_rate", "Boost assignment completion", min(100.0, max(student.assignment_completion_rate, 95.0))),
        ("practice_papers_solved", "Solve additional past papers", min(15, student.practice_papers_solved + 3)),
        ("tutoring_sessions", "Add weekly tutoring sessions", min(8, student.tutoring_sessions + 2)),
        ("sleep_hours", "Optimize nightly sleep schedule", 8.0),
    ]

    rows = []
    meta = []
    for feat, label, proposed_val in candidate_levers:
        row = base_dict.copy()
        row[feat] = proposed_val
        rows.append(row)
        meta.append((feat, label, base_dict[feat], proposed_val))

    # Also evaluate combined intervention across all levers
    combined_row = base_dict.copy()
    for feat, _, proposed_val in candidate_levers:
        combined_row[feat] = proposed_val
    rows.append(combined_row)

    preds = np.clip(pipeline.predict(pd.DataFrame(rows)), 0.0, 100.0)
    interventions = []
    for idx, (feat, label, curr_val, prop_val) in enumerate(meta):
        proj = round(float(preds[idx]), 1)
        gain = round(proj - base_score, 1)
        interventions.append({
            "feature": feat,
            "action": label,
            "current_value": curr_val,
            "recommended_value": prop_val,
            "projected_score": proj,
            "score_gain": gain,
            "meets_target": proj >= target_score,
        })

    interventions.sort(key=lambda item: item["score_gain"], reverse=True)
    combined_score = round(float(preds[-1]), 1)
    return {
        "current_score": base_score,
        "target_score": target_score,
        "combined_projected_score": combined_score,
        "combined_score_gain": round(combined_score - base_score, 1),
        "target_achievable": combined_score >= target_score,
        "ranked_interventions": interventions,
    }


@app.post("/v1/predict/model-consensus", tags=["Forecasting"])
def predict_model_consensus(student: StudentInput):
    """Run inference across all trained models in the tournament registry to quantify epistemic model agreement."""
    report = _read_benchmark_report()
    models_meta = report.get("models", [])
    df_row = pd.DataFrame([student.model_dump()])

    per_model = []
    scores: List[float] = []
    for m in models_meta:
        slug = m.get("slug")
        if not slug:
            continue
        try:
            pipeline, _ = get_pipeline(slug)
            raw_pred = float(pipeline.predict(df_row)[0])
            bounded = round(max(0.0, min(100.0, raw_pred)), 1)
            tier_name, _, _ = get_tier_details(bounded)
            scores.append(bounded)
            per_model.append({
                "slug": slug,
                "model_name": m.get("name", slug),
                "predicted_score": bounded,
                "grade_tier": tier_name,
            })
        except HTTPException:
            continue

    if not scores:
        pipeline, key = get_pipeline()
        bounded = round(float(np.clip(pipeline.predict(df_row)[0], 0.0, 100.0)), 1)
        tier_name, _, _ = get_tier_details(bounded)
        scores.append(bounded)
        per_model.append({
            "slug": key,
            "model_name": report.get("champion_model", "Champion Pipeline"),
            "predicted_score": bounded,
            "grade_tier": tier_name,
        })

    per_model.sort(key=lambda item: item["predicted_score"], reverse=True)
    mean_score = round(float(np.mean(scores)), 1)
    median_score = round(float(np.median(scores)), 1)
    std_dev = round(float(np.std(scores)), 2)
    min_score = round(float(np.min(scores)), 1)
    max_score = round(float(np.max(scores)), 1)

    if std_dev < 1.5:
        agreement = "HIGH"
    elif std_dev < 3.0:
        agreement = "MODERATE"
    else:
        agreement = "DIVERGENT"

    consensus_tier, consensus_label, icon = get_tier_details(mean_score)
    return {
        "models_evaluated": len(per_model),
        "consensus_mean_score": mean_score,
        "consensus_median_score": median_score,
        "score_std_dev": std_dev,
        "prediction_range": [min_score, max_score],
        "agreement_level": agreement,
        "grade_tier": consensus_tier,
        "tier_label": consensus_label,
        "status_icon": icon,
        "per_model_predictions": per_model,
    }


@app.post("/v1/predict/cohort-percentile", tags=["Forecasting"])
def predict_cohort_percentile(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Benchmark a student's predicted exam score and study habits against the 20,000-student cohort distribution."""
    pipeline, _ = get_pipeline(model_slug)
    data_dict = student.model_dump()
    df_row = pd.DataFrame([data_dict])
    pred = float(pipeline.predict(df_row)[0])
    bounded_score = round(max(0.0, min(100.0, pred)), 1)

    report = _read_benchmark_report()
    ds_summary = report.get("dataset_summary", {})
    cohort_mean = float(ds_summary.get("target_mean", 73.5))
    cohort_std = max(float(ds_summary.get("target_std", 12.2)), 1.0)

    # Smooth logistic CDF approximation to normal percentile
    z_score = (bounded_score - cohort_mean) / cohort_std
    percentile = round(float(np.clip(100.0 / (1.0 + np.exp(-1.702 * z_score)), 0.5, 99.9)), 1)

    if percentile >= 90.0:
        standing = "Top 10% (Dean's Honors)"
    elif percentile >= 75.0:
        standing = "Top 25% (Upper Quartile)"
    elif percentile >= 50.0:
        standing = "Above Cohort Median"
    else:
        standing = "Below Cohort Median"

    tracked_keys = [
        "hours_studied",
        "attendance_percent",
        "previous_score",
        "quiz_average",
        "assignment_completion_rate",
        "sleep_hours",
    ]
    deltas = {
        k: round(float(data_dict[k]) - float(DEFAULT_STUDENT_PROFILE[k]), 2)
        for k in tracked_keys
        if k in data_dict and k in DEFAULT_STUDENT_PROFILE
    }

    tier_name, _, _ = get_tier_details(bounded_score)
    return {
        "predicted_score": bounded_score,
        "grade_tier": tier_name,
        "cohort_mean_score": round(cohort_mean, 2),
        "cohort_std_dev": round(cohort_std, 2),
        "z_score": round(z_score, 3),
        "estimated_percentile": percentile,
        "cohort_standing": standing,
        "feature_vs_cohort_deltas": deltas,
    }



@app.post("/v1/predict/cohort-benchmark", tags=["Analytics"])
def predict_cohort_benchmark(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Compare a student's predicted performance and behavioral habits against the cohort median baseline."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    baseline_dict = DEFAULT_STUDENT_PROFILE.copy()

    batch_df = pd.DataFrame([student_dict, baseline_dict])
    preds = np.clip(pipeline.predict(batch_df), 0.0, 100.0)
    student_score = round(float(preds[0]), 1)
    cohort_baseline_score = round(float(preds[1]), 1)
    score_delta = round(student_score - cohort_baseline_score, 1)

    # Normal-approximation percentile estimate relative to cohort distribution (std ~ 11.5 pts)
    z_score = (student_score - cohort_baseline_score) / 11.5
    estimated_percentile = round(float(np.clip(50.0 + 34.0 * np.tanh(0.85 * z_score), 1.0, 99.0)), 1)

    habit_deltas = {
        "hours_studied_delta": round(student.hours_studied - float(baseline_dict["hours_studied"]), 2),
        "attendance_percent_delta": round(student.attendance_percent - float(baseline_dict["attendance_percent"]), 2),
        "previous_score_delta": round(student.previous_score - float(baseline_dict["previous_score"]), 2),
        "sleep_hours_delta": round(student.sleep_hours - float(baseline_dict["sleep_hours"]), 2),
        "assignment_completion_delta": round(
            student.assignment_completion_rate - float(baseline_dict["assignment_completion_rate"]), 2
        ),
    }

    tier_name, _, _ = get_tier_details(student_score)
    return {
        "student_predicted_score": student_score,
        "cohort_baseline_score": cohort_baseline_score,
        "score_delta_vs_cohort": score_delta,
        "estimated_percentile": estimated_percentile,
        "standing_vs_cohort": "ABOVE_MEDIAN" if score_delta >= 0 else "BELOW_MEDIAN",
        "grade_tier": tier_name,
        "habit_deltas": habit_deltas,
    }


@app.post("/v1/predict/study-efficiency-audit", tags=["Analytics"])
def predict_study_efficiency_audit(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Audit a student's cognitive study yield, sleep-recovery ratio, distraction drag, and burnout risk tier."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    pred_score = round(float(np.clip(pipeline.predict(pd.DataFrame([student_dict]))[0], 0.0, 100.0)), 1)

    effective_study_hours = max(student.hours_studied, 0.5)
    score_per_study_hour = round(pred_score / effective_study_hours, 2)
    sleep_deficit_hours = round(max(0.0, 7.5 - student.sleep_hours), 2)
    sleep_recovery_ratio = round(student.sleep_hours / 8.0, 2)
    engagement_composite = round(
        0.5 * student.attendance_percent + 0.5 * student.assignment_completion_rate,
        1,
    )
    distraction_drag_pts = round(max(0.0, (student.screen_time_hours - 1.5) * 1.35), 2)

    if student.sleep_hours < 6.0 and (student.hours_studied >= 16.0 or student.stress_level >= 8):
        burnout_risk = "HIGH"
    elif student.sleep_hours < 6.8 or student.stress_level >= 7:
        burnout_risk = "MODERATE"
    else:
        burnout_risk = "LOW"

    tier_name, _, _ = get_tier_details(pred_score)
    return {
        "predicted_score": pred_score,
        "grade_tier": tier_name,
        "score_per_study_hour": score_per_study_hour,
        "sleep_deficit_hours": sleep_deficit_hours,
        "sleep_recovery_ratio": sleep_recovery_ratio,
        "engagement_composite": engagement_composite,
        "estimated_distraction_drag_pts": distraction_drag_pts,
        "burnout_risk_tier": burnout_risk,
    }


@app.post("/v1/predict/grade-tier-readiness", tags=["Analytics"])
def predict_grade_tier_readiness(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Quantify a student's proximity to the next higher academic grade tier and current tier safety buffer."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    pred_score = round(float(np.clip(pipeline.predict(pd.DataFrame([student_dict]))[0], 0.0, 100.0)), 1)

    tier_thresholds = [
        (90.0, "A+ (Distinction)"),
        (80.0, "A (First-Class Honors)"),
        (70.0, "B (Proficient)"),
        (60.0, "C (Satisfactory)"),
        (0.0, "D/F (At-Risk Intervention)"),
    ]

    current_floor = 0.0
    next_tier_name = "Maximum Tier Achieved"
    next_tier_threshold = 100.0
    for idx, (floor, label) in enumerate(tier_thresholds):
        if pred_score >= floor:
            current_floor = floor
            if idx > 0:
                next_tier_threshold, next_tier_name = tier_thresholds[idx - 1]
            break

    points_to_next_tier = round(max(0.0, next_tier_threshold - pred_score), 1) if pred_score < 90.0 else 0.0
    buffer_above_floor = round(max(0.0, pred_score - current_floor), 1)
    # Approximate marginal gain ~ 1.45 score pts per additional study hour
    est_extra_study_hours = round(points_to_next_tier / 1.45, 1) if points_to_next_tier > 0 else 0.0

    tier_name, tier_label, _ = get_tier_details(pred_score)
    return {
        "predicted_score": pred_score,
        "current_grade_tier": tier_name,
        "current_tier_label": tier_label,
        "current_tier_floor": current_floor,
        "buffer_above_tier_floor": buffer_above_floor,
        "next_grade_tier": next_tier_name,
        "next_tier_threshold": next_tier_threshold,
        "points_to_next_tier": points_to_next_tier,
        "estimated_additional_study_hours": est_extra_study_hours,
        "at_top_tier": pred_score >= 90.0,
    }


@app.post("/v1/predict/attendance-coursework-synergy", tags=["Analytics"])
def predict_attendance_coursework_synergy(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Quantify the harmonic synergy between lecture attendance and assignment completion and project 95%+ mastery gains."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    pred_score = round(float(np.clip(pipeline.predict(pd.DataFrame([student_dict]))[0], 0.0, 100.0)), 1)

    att = max(float(student.attendance_percent), 1.0)
    comp = max(float(student.assignment_completion_rate), 1.0)
    harmonic_synergy = round((2.0 * att * comp) / (att + comp), 2)
    formative_momentum = round(float(student.quiz_average) - float(student.previous_score), 1)

    optimized_dict = student_dict.copy()
    optimized_dict["attendance_percent"] = max(att, 95.0)
    optimized_dict["assignment_completion_rate"] = max(comp, 95.0)
    projected_95 = round(float(np.clip(pipeline.predict(pd.DataFrame([optimized_dict]))[0], 0.0, 100.0)), 1)
    synergy_unlock_gain = round(max(0.0, projected_95 - pred_score), 1)

    if harmonic_synergy < 75.0:
        coverage_risk = "HIGH"
    elif harmonic_synergy < 86.0:
        coverage_risk = "MODERATE"
    else:
        coverage_risk = "LOW"

    tier_name, _, _ = get_tier_details(pred_score)
    return {
        "predicted_score": pred_score,
        "grade_tier": tier_name,
        "attendance_completion_synergy_index": harmonic_synergy,
        "formative_momentum_delta": formative_momentum,
        "syllabus_coverage_risk": coverage_risk,
        "projected_score_at_95_synergy": projected_95,
        "synergy_unlock_gain_pts": synergy_unlock_gain,
    }


@app.post("/v1/predict/sleep-cognitive-recovery", tags=["Analytics"])
def predict_sleep_cognitive_recovery(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Quantify sleep-study cognitive equilibrium and project exam score gain under an optimal 8.0-hour sleep schedule with reduced screen fatigue."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    pred_score = round(float(np.clip(pipeline.predict(pd.DataFrame([student_dict]))[0], 0.0, 100.0)), 1)

    sleep_hrs = float(student.sleep_hours)
    study_hrs = max(0.5, float(student.hours_studied))
    screen_hrs = float(student.screen_time_hours)

    sleep_deficit = round(max(0.0, 8.0 - sleep_hrs), 2)
    cognitive_retention_multiplier = round(
        float(np.clip(1.0 - 0.06 * sleep_deficit - 0.02 * max(0.0, screen_hrs - 2.0), 0.65, 1.05)),
        3,
    )
    sleep_to_study_ratio = round(sleep_hrs / study_hrs, 2)

    restored_dict = student_dict.copy()
    restored_dict["sleep_hours"] = 8.0
    restored_dict["screen_time_hours"] = min(screen_hrs, 2.0)
    restored_dict["stress_level"] = min(int(student.stress_level), 4)
    projected_restored = round(float(np.clip(pipeline.predict(pd.DataFrame([restored_dict]))[0], 0.0, 100.0)), 1)
    recovery_gain = round(max(0.0, projected_restored - pred_score), 1)

    if sleep_deficit >= 2.0 or screen_hrs >= 5.0:
        fatigue_tier = "HIGH_COGNITIVE_FATIGUE"
    elif sleep_deficit >= 1.0 or screen_hrs >= 3.5:
        fatigue_tier = "MODERATE_SLEEP_DEBT"
    else:
        fatigue_tier = "OPTIMAL_RECOVERY_BALANCE"

    tier_name, _, _ = get_tier_details(pred_score)
    return {
        "predicted_score": pred_score,
        "grade_tier": tier_name,
        "sleep_deficit_hours": sleep_deficit,
        "sleep_to_study_ratio": sleep_to_study_ratio,
        "cognitive_retention_multiplier": cognitive_retention_multiplier,
        "cognitive_fatigue_tier": fatigue_tier,
        "projected_score_with_optimal_recovery": projected_restored,
        "sleep_recovery_gain_pts": recovery_gain,
    }


@app.post("/v1/predict/practice-mastery-roi", tags=["Analytics"])
def predict_practice_mastery_roi(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Quantify active-recall practice paper efficiency and tutoring ROI, projecting score gains at high-mastery practice volume."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    pred_score = round(float(np.clip(pipeline.predict(pd.DataFrame([student_dict]))[0], 0.0, 100.0)), 1)

    papers = int(student.practice_papers_solved)
    tutoring = int(student.tutoring_sessions)
    study_hrs = max(0.5, float(student.hours_studied))

    active_recall_density = round((papers + 1.5 * tutoring) / study_hrs, 3)

    mastery_dict = student_dict.copy()
    mastery_dict["practice_papers_solved"] = max(papers, 10)
    mastery_dict["tutoring_sessions"] = max(tutoring, 3)
    mastery_dict["quiz_average"] = min(100.0, max(float(student.quiz_average), float(student.previous_score) + 6.0))
    projected_mastery = round(float(np.clip(pipeline.predict(pd.DataFrame([mastery_dict]))[0], 0.0, 100.0)), 1)
    mastery_gain_pts = round(max(0.0, projected_mastery - pred_score), 1)

    if papers >= 7 and active_recall_density >= 0.65:
        practice_tier = "HIGH_ACTIVE_RECALL_MASTERY"
    elif papers >= 4:
        practice_tier = "MODERATE_PRACTICE_EXPOSURE"
    else:
        practice_tier = "LOW_PRACTICE_VOLUME"

    tier_name, _, _ = get_tier_details(pred_score)
    return {
        "predicted_score": pred_score,
        "grade_tier": tier_name,
        "practice_papers_solved": papers,
        "tutoring_sessions": tutoring,
        "active_recall_density": active_recall_density,
        "practice_mastery_tier": practice_tier,
        "projected_score_at_full_practice": projected_mastery,
        "practice_mastery_gain_pts": mastery_gain_pts,
    }


@app.post("/v1/predict/time-budget-allocation", tags=["Analytics"])
def predict_time_budget_allocation(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Audit a student's weekly time budget across study, sleep, screen time, physical activity, and commute, projecting score gains from reallocating screen/commute overhead."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    pred_score = round(float(np.clip(pipeline.predict(pd.DataFrame([student_dict]))[0], 0.0, 100.0)), 1)

    weekly_study_hrs = round(float(student.hours_studied), 2)
    weekly_sleep_hrs = round(float(student.sleep_hours) * 7.0, 2)
    weekly_screen_hrs = round(float(student.screen_time_hours) * 7.0, 2)
    weekly_activity_hrs = round(float(student.physical_activity_hours), 2)
    weekly_commute_hrs = round((float(student.commute_minutes) * 10.0) / 60.0, 2)
    productive_study_vs_screen_ratio = round(weekly_study_hrs / max(1.0, weekly_screen_hrs), 3)

    reallocated_dict = student_dict.copy()
    reclaimed_daily_screen = max(0.0, float(student.screen_time_hours) - 2.0)
    reallocated_dict["screen_time_hours"] = min(float(student.screen_time_hours), 2.0)
    reallocated_dict["hours_studied"] = min(25.0, round(weekly_study_hrs + min(6.0, reclaimed_daily_screen * 2.0 + 2.0), 1))
    reallocated_dict["physical_activity_hours"] = max(weekly_activity_hrs, 4.0)
    projected_reallocated = round(float(np.clip(pipeline.predict(pd.DataFrame([reallocated_dict]))[0], 0.0, 100.0)), 1)
    reallocation_gain_pts = round(max(0.0, projected_reallocated - pred_score), 1)

    if productive_study_vs_screen_ratio < 0.45 or weekly_commute_hrs >= 10.0:
        allocation_tier = "HIGH_TIME_FRAGMENTATION"
    elif productive_study_vs_screen_ratio < 0.85:
        allocation_tier = "MODERATE_SCREEN_OVERHEAD"
    else:
        allocation_tier = "BALANCED_WEEKLY_SCHEDULE"

    tier_name, _, _ = get_tier_details(pred_score)
    return {
        "predicted_score": pred_score,
        "grade_tier": tier_name,
        "weekly_study_hours": weekly_study_hrs,
        "weekly_sleep_hours": weekly_sleep_hrs,
        "weekly_screen_hours": weekly_screen_hrs,
        "weekly_physical_activity_hours": weekly_activity_hrs,
        "weekly_commute_hours": weekly_commute_hrs,
        "study_to_screen_ratio": productive_study_vs_screen_ratio,
        "time_allocation_tier": allocation_tier,
        "projected_score_after_reallocation": projected_reallocated,
        "reallocation_score_gain_pts": reallocation_gain_pts,
    }


@app.post("/v1/predict/exam-readiness-velocity", tags=["Analytics"])
def predict_exam_readiness_velocity(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Evaluate formative learning velocity across quiz momentum, assignment completion, and practice volume, projecting score gain at target exam readiness."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    pred_score = round(float(np.clip(pipeline.predict(pd.DataFrame([student_dict]))[0], 0.0, 100.0)), 1)

    quiz_momentum = round(float(student.quiz_average) - float(student.previous_score), 2)
    completion_ratio = float(student.assignment_completion_rate) / 100.0
    practice_factor = min(1.0, float(student.practice_papers_solved) / 8.0)
    velocity_index = round(
        0.45 * quiz_momentum + 10.0 * completion_ratio + 6.0 * practice_factor,
        2,
    )

    if velocity_index >= 13.0 and quiz_momentum >= 2.0:
        velocity_tier = "ACCELERATING_MASTERY"
    elif velocity_index >= 8.5 and quiz_momentum >= -1.0:
        velocity_tier = "STEADY_PROGRESSION"
    else:
        velocity_tier = "AT_RISK_DECELERATION"

    target_dict = student_dict.copy()
    target_dict["quiz_average"] = min(100.0, max(float(student.quiz_average), float(student.previous_score) + 5.0))
    target_dict["assignment_completion_rate"] = max(float(student.assignment_completion_rate), 95.0)
    target_dict["practice_papers_solved"] = max(int(student.practice_papers_solved), 8)
    projected_target = round(float(np.clip(pipeline.predict(pd.DataFrame([target_dict]))[0], 0.0, 100.0)), 1)
    velocity_gain_pts = round(max(0.0, projected_target - pred_score), 1)

    tier_name, _, _ = get_tier_details(pred_score)
    return {
        "predicted_score": pred_score,
        "grade_tier": tier_name,
        "formative_quiz_momentum": quiz_momentum,
        "practice_readiness_ratio": round(practice_factor, 3),
        "readiness_velocity_index": velocity_index,
        "velocity_tier": velocity_tier,
        "projected_score_at_target_velocity": projected_target,
        "velocity_unlock_gain_pts": velocity_gain_pts,
    }


@app.post("/v1/predict/academic-resilience", tags=["Analytics"])
def predict_academic_resilience(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Quantify a student's stressor load vs. protective behavioral buffer and project score gain under reinforced support."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    pred_score = round(float(np.clip(pipeline.predict(pd.DataFrame([student_dict]))[0], 0.0, 100.0)), 1)

    stress_pct = min(100.0, float(student.stress_level) * 10.0)
    commute_pct = min(100.0, (float(student.commute_minutes) / 90.0) * 100.0)
    screen_pct = min(100.0, (float(student.screen_time_hours) / 8.0) * 100.0)
    stressor_load_index = round(0.45 * stress_pct + 0.30 * commute_pct + 0.25 * screen_pct, 2)

    tutoring_pct = min(100.0, (float(student.tutoring_sessions) / 5.0) * 100.0)
    activity_pct = min(100.0, (float(student.physical_activity_hours) / 8.0) * 100.0)
    protective_buffer_index = round(
        0.40 * float(student.attendance_percent)
        + 0.35 * float(student.assignment_completion_rate)
        + 0.15 * tutoring_pct
        + 0.10 * activity_pct,
        2,
    )
    net_resilience_score = round(protective_buffer_index - 0.55 * stressor_load_index, 2)

    if net_resilience_score >= 45.0 and stressor_load_index < 45.0:
        resilience_tier = "HIGH_ACADEMIC_RESILIENCE"
    elif net_resilience_score >= 22.0:
        resilience_tier = "MODERATE_ADAPTIVE_BUFFER"
    else:
        resilience_tier = "VULNERABLE_STRESSOR_OVERLOAD"

    buffered_dict = student_dict.copy()
    buffered_dict["tutoring_sessions"] = max(int(student.tutoring_sessions), 3)
    buffered_dict["stress_level"] = min(float(student.stress_level), 4.0)
    buffered_dict["assignment_completion_rate"] = max(float(student.assignment_completion_rate), 92.0)
    buffered_dict["physical_activity_hours"] = max(float(student.physical_activity_hours), 5.0)
    projected_buffered = round(float(np.clip(pipeline.predict(pd.DataFrame([buffered_dict]))[0], 0.0, 100.0)), 1)
    buffer_gain_pts = round(max(0.0, projected_buffered - pred_score), 1)

    tier_name, _, _ = get_tier_details(pred_score)
    return {
        "predicted_score": pred_score,
        "grade_tier": tier_name,
        "stressor_load_index": stressor_load_index,
        "protective_buffer_index": protective_buffer_index,
        "net_resilience_score": net_resilience_score,
        "resilience_tier": resilience_tier,
        "projected_buffered_score": projected_buffered,
        "resilience_buffer_gain_pts": buffer_gain_pts,
    }


@app.post("/v1/predict/consistency-momentum", tags=["Analytics"])
def predict_consistency_momentum(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Evaluate longitudinal study habit consistency and formative quiz trend, projecting gains at target consistency."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    pred_score = round(float(np.clip(pipeline.predict(pd.DataFrame([student_dict]))[0], 0.0, 100.0)), 1)

    sleep_consistency_pct = round(min(100.0, (float(student.sleep_hours) / 8.0) * 100.0), 2)
    habit_consistency_score = round(
        0.40 * float(student.attendance_percent)
        + 0.40 * float(student.assignment_completion_rate)
        + 0.20 * sleep_consistency_pct,
        2,
    )
    quiz_trend_delta = round(float(student.quiz_average) - float(student.previous_score), 2)
    combined_momentum_index = round(habit_consistency_score + 1.5 * quiz_trend_delta, 2)

    if habit_consistency_score >= 86.0 and quiz_trend_delta >= 0.0:
        consistency_tier = "HIGH_CONSISTENCY_MOMENTUM"
    elif habit_consistency_score >= 70.0:
        consistency_tier = "STEADY_HABIT_BASELINE"
    else:
        consistency_tier = "FRAGMENTED_STUDY_CONSISTENCY"

    target_dict = student_dict.copy()
    target_dict["attendance_percent"] = max(float(student.attendance_percent), 92.0)
    target_dict["assignment_completion_rate"] = max(float(student.assignment_completion_rate), 92.0)
    target_dict["sleep_hours"] = max(float(student.sleep_hours), 7.5)
    projected_consistent = round(float(np.clip(pipeline.predict(pd.DataFrame([target_dict]))[0], 0.0, 100.0)), 1)
    consistency_gain_pts = round(max(0.0, projected_consistent - pred_score), 1)

    tier_name, _, _ = get_tier_details(pred_score)
    return {
        "predicted_score": pred_score,
        "grade_tier": tier_name,
        "habit_consistency_score": habit_consistency_score,
        "quiz_trend_delta": quiz_trend_delta,
        "combined_momentum_index": combined_momentum_index,
        "consistency_tier": consistency_tier,
        "projected_consistent_score": projected_consistent,
        "consistency_unlock_gain_pts": consistency_gain_pts,
    }


@app.post("/v1/predict/digital-wellness-focus", tags=["Analytics"])
def predict_digital_wellness_focus(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Evaluate digital distraction exposure vs. deep-work focus ratio and project gains from screen-time reduction."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    pred_score = round(float(np.clip(pipeline.predict(pd.DataFrame([student_dict]))[0], 0.0, 100.0)), 1)

    daily_study_hours = round(float(student.hours_studied) / 7.0, 2)
    daily_screen_hours = round(float(student.screen_time_hours), 2)
    deep_work_focus_ratio = round(
        daily_study_hours / max(0.25, daily_study_hours + daily_screen_hours),
        3,
    )
    sleep_penalty = max(0.0, 8.0 - float(student.sleep_hours)) * 8.0
    digital_overload_index = round(
        max(
            0.0,
            min(
                100.0,
                (daily_screen_hours / 8.0) * 55.0
                + sleep_penalty
                + (float(student.stress_level) / 10.0) * 20.0
                - daily_study_hours * 4.0,
            ),
        ),
        1,
    )

    if digital_overload_index >= 55.0 or deep_work_focus_ratio < 0.22:
        focus_wellness_tier = "HIGH_DIGITAL_FRAGMENTATION"
    elif digital_overload_index >= 30.0 or deep_work_focus_ratio < 0.35:
        focus_wellness_tier = "MODERATE_SCREEN_COMPETITION"
    else:
        focus_wellness_tier = "DEEP_WORK_ALIGNED"

    focused_dict = student_dict.copy()
    focused_dict["screen_time_hours"] = min(float(student.screen_time_hours), 2.0)
    focused_dict["hours_studied"] = max(float(student.hours_studied), 14.0)
    focused_dict["sleep_hours"] = max(float(student.sleep_hours), 7.5)
    projected_focused = round(float(np.clip(pipeline.predict(pd.DataFrame([focused_dict]))[0], 0.0, 100.0)), 1)
    focus_gain_pts = round(max(0.0, projected_focused - pred_score), 1)

    tier_name, _, _ = get_tier_details(pred_score)
    return {
        "predicted_score": pred_score,
        "grade_tier": tier_name,
        "daily_study_hours": daily_study_hours,
        "daily_screen_hours": daily_screen_hours,
        "deep_work_focus_ratio": deep_work_focus_ratio,
        "digital_overload_index": digital_overload_index,
        "focus_wellness_tier": focus_wellness_tier,
        "projected_focused_score": projected_focused,
        "focus_unlock_gain_pts": focus_gain_pts,
    }


@app.post("/v1/predict/tutoring-intervention-lift", tags=["Analytics"])
def predict_tutoring_intervention_lift(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Estimate academic score lift from structured tutoring and expanded practice-paper volume."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    baseline_score = round(float(np.clip(pipeline.predict(pd.DataFrame([student_dict]))[0], 0.0, 100.0)), 1)

    tutoring = int(student.tutoring_sessions)
    papers = int(student.practice_papers_solved)
    support_utilization_index = round(
        min(100.0, (min(tutoring, 5) / 5.0) * 55.0 + (min(papers, 10) / 10.0) * 45.0),
        1,
    )

    if support_utilization_index < 35.0 or (tutoring <= 1 and baseline_score < 75.0):
        priority_tier = "HIGH_PRIORITY_SUPPORT"
    elif support_utilization_index < 70.0:
        priority_tier = "MODERATE_SUPPORT_OPPORTUNITY"
    else:
        priority_tier = "WELL_SUPPORTED_LEARNER"

    supported_dict = student_dict.copy()
    supported_dict["tutoring_sessions"] = max(tutoring, 4)
    supported_dict["practice_papers_solved"] = max(papers, 8)
    supported_dict["hours_studied"] = min(25.0, round(float(student.hours_studied) + 2.0, 1))
    projected_supported = round(float(np.clip(pipeline.predict(pd.DataFrame([supported_dict]))[0], 0.0, 100.0)), 1)
    lift_pts = round(max(0.0, projected_supported - baseline_score), 1)

    tier_name, _, _ = get_tier_details(baseline_score)
    return {
        "baseline_predicted_score": baseline_score,
        "grade_tier": tier_name,
        "current_tutoring_sessions": tutoring,
        "current_practice_papers": papers,
        "support_utilization_index": support_utilization_index,
        "intervention_priority_tier": priority_tier,
        "projected_supported_score": projected_supported,
        "projected_tutoring_lift_pts": lift_pts,
    }


@app.post("/v1/predict/attendance-recovery-sensitivity", tags=["Analytics"])
def predict_attendance_recovery_sensitivity(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Evaluate predicted score sensitivity across attendance levels (75%, 85%, 95%, 100%) and quantify recovery gains."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    baseline_att = round(float(student.attendance_percent), 1)
    baseline_score = round(float(np.clip(pipeline.predict(pd.DataFrame([student_dict]))[0], 0.0, 100.0)), 1)

    targets = [75.0, 85.0, 95.0, 100.0]
    batch_rows = []
    for att in targets:
        row = student_dict.copy()
        row["attendance_percent"] = att
        batch_rows.append(row)
    preds = np.clip(pipeline.predict(pd.DataFrame(batch_rows)), 0.0, 100.0)

    scenario_curve = [
        {
            "attendance_percent": att,
            "projected_score": round(float(p), 1),
            "delta_vs_baseline": round(float(p) - baseline_score, 1),
        }
        for att, p in zip(targets, preds)
    ]

    projected_95 = scenario_curve[2]["projected_score"]
    recovery_gain = round(max(0.0, projected_95 - baseline_score), 1)
    gap_to_95 = round(max(0.0, 95.0 - baseline_att), 1)

    if baseline_att < 75.0:
        risk_tier = "CRITICAL_ABSENTEEISM"
    elif baseline_att < 88.0:
        risk_tier = "MODERATE_ATTENDANCE_DRAG"
    else:
        risk_tier = "STRONG_ATTENDANCE_HABIT"

    tier_name, _, _ = get_tier_details(baseline_score)
    return {
        "baseline_predicted_score": baseline_score,
        "grade_tier": tier_name,
        "baseline_attendance_percent": baseline_att,
        "attendance_gap_to_95": gap_to_95,
        "attendance_risk_tier": risk_tier,
        "projected_score_at_95_attendance": projected_95,
        "attendance_recovery_gain_pts": recovery_gain,
        "scenario_curve": scenario_curve,
    }


@app.post("/v1/predict/commute-fatigue-impact", tags=["Analytics"])
def predict_commute_fatigue_impact(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Quantify weekly commute overhead vs. study hours and project gains if transit drops to <= 20 min."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    baseline_score = round(float(np.clip(pipeline.predict(pd.DataFrame([student_dict]))[0], 0.0, 100.0)), 1)

    commute_min = int(student.commute_minutes)
    weekly_commute_hrs = round((commute_min * 10.0) / 60.0, 2)
    study_hrs = max(0.5, float(student.hours_studied))
    commute_to_study_ratio = round(weekly_commute_hrs / study_hrs, 3)

    if commute_min >= 60 or commute_to_study_ratio >= 0.8:
        fatigue_tier = "HIGH_TRANSIT_DRAIN"
    elif commute_min >= 35 or commute_to_study_ratio >= 0.45:
        fatigue_tier = "MODERATE_COMMUTE_LOAD"
    else:
        fatigue_tier = "LOW_COMMUTE_FRICTION"

    reclaimed_weekly_hrs = max(0.0, weekly_commute_hrs - round((20.0 * 10.0) / 60.0, 2))
    reduced_dict = student_dict.copy()
    reduced_dict["commute_minutes"] = min(commute_min, 20)
    reduced_dict["hours_studied"] = min(25.0, round(float(student.hours_studied) + reclaimed_weekly_hrs * 0.5, 1))
    reduced_dict["sleep_hours"] = min(9.0, round(float(student.sleep_hours) + min(1.0, reclaimed_weekly_hrs / 10.0), 1))
    projected_reduced = round(float(np.clip(pipeline.predict(pd.DataFrame([reduced_dict]))[0], 0.0, 100.0)), 1)
    commute_gain = round(max(0.0, projected_reduced - baseline_score), 1)

    tier_name, _, _ = get_tier_details(baseline_score)
    return {
        "baseline_predicted_score": baseline_score,
        "grade_tier": tier_name,
        "daily_one_way_commute_minutes": commute_min,
        "weekly_commute_hours": weekly_commute_hrs,
        "commute_to_study_ratio": commute_to_study_ratio,
        "commute_fatigue_tier": fatigue_tier,
        "projected_score_with_short_commute": projected_reduced,
        "commute_recovery_gain_pts": commute_gain,
    }


@app.post("/v1/predict/extracurricular-wellness-balance", tags=["Analytics"])
def predict_extracurricular_wellness_balance(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Evaluate physical activity, extracurricular participation, sleep, and stress balance and project recovery gains."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    baseline_score = round(float(np.clip(pipeline.predict(pd.DataFrame([student_dict]))[0], 0.0, 100.0)), 1)

    activity_hrs = round(float(student.physical_activity_hours), 1)
    extracurricular_active = str(student.extracurricular).strip().lower() in {"yes", "true", "1"}
    sleep_hrs = float(student.sleep_hours)
    stress = float(student.stress_level)

    if activity_hrs <= 14.0:
        activity_pts = max(0.0, 35.0 - abs(activity_hrs - 5.5) * 4.5)
    else:
        activity_pts = max(5.0, 20.0 - (activity_hrs - 14.0) * 2.0)
    extracurricular_pts = 20.0 if extracurricular_active else 6.0
    sleep_pts = max(0.0, min(25.0, (sleep_hrs - 5.0) * 8.33))
    stress_pts = max(0.0, min(20.0, (10.0 - stress) * 2.5))
    balance_index = round(min(100.0, activity_pts + extracurricular_pts + sleep_pts + stress_pts), 1)

    if balance_index < 45.0 or (activity_hrs < 1.5 and stress >= 7.0):
        balance_tier = "SEDENTARY_STRESS_IMBALANCE"
    elif balance_index < 75.0:
        balance_tier = "MODERATE_ACTIVITY_BALANCE"
    else:
        balance_tier = "OPTIMAL_HOLISTIC_BALANCE"

    balanced_dict = student_dict.copy()
    balanced_dict["physical_activity_hours"] = min(8.0, max(5.0, activity_hrs)) if activity_hrs <= 12.0 else 7.0
    balanced_dict["extracurricular"] = "Yes"
    balanced_dict["sleep_hours"] = max(7.5, sleep_hrs)
    balanced_dict["stress_level"] = max(2.0, round(stress - 1.5, 1))
    projected_balanced = round(float(np.clip(pipeline.predict(pd.DataFrame([balanced_dict]))[0], 0.0, 100.0)), 1)
    balance_gain = round(max(0.0, projected_balanced - baseline_score), 1)

    tier_name, _, _ = get_tier_details(baseline_score)
    return {
        "baseline_predicted_score": baseline_score,
        "grade_tier": tier_name,
        "weekly_physical_activity_hours": activity_hrs,
        "extracurricular_active": extracurricular_active,
        "active_recovery_balance_index": balance_index,
        "wellness_balance_tier": balance_tier,
        "projected_balanced_score": projected_balanced,
        "wellness_balance_gain_pts": balance_gain,
    }


@app.post("/v1/predict/support-ecosystem-readiness", tags=["Analytics"])
def predict_support_ecosystem_readiness(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Audit home, digital, and academic support ecosystem factors and project gains from full support alignment."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    baseline_score = round(float(np.clip(pipeline.predict(pd.DataFrame([student_dict]))[0], 0.0, 100.0)), 1)

    level_weights = {"low": 0.25, "medium": 0.65, "high": 1.0}
    parental_inv = str(student.parental_involvement).strip().lower()
    resources = str(student.access_to_resources).strip().lower()
    motivation = str(student.motivation_level).strip().lower()
    internet_ok = str(student.internet_access).strip().lower() in {"yes", "true", "1"}
    tutoring = int(student.tutoring_sessions)

    parental_pts = level_weights.get(parental_inv, 0.65) * 25.0
    resource_pts = level_weights.get(resources, 0.65) * 25.0
    motivation_pts = level_weights.get(motivation, 0.65) * 20.0
    internet_pts = 15.0 if internet_ok else 0.0
    tutoring_pts = min(15.0, max(0, tutoring) * 3.75)

    ecosystem_index = round(
        min(100.0, parental_pts + resource_pts + motivation_pts + internet_pts + tutoring_pts),
        1,
    )
    resource_equity_gap = (not internet_ok) or (resources == "low") or (parental_inv == "low")

    if ecosystem_index < 45.0:
        support_tier = "UNDER_SUPPORTED_ECOSYSTEM"
    elif ecosystem_index < 75.0:
        support_tier = "MODERATE_SUPPORT_ECOSYSTEM"
    else:
        support_tier = "STRONG_SUPPORT_ECOSYSTEM"

    supported_dict = student_dict.copy()
    supported_dict["parental_involvement"] = "High"
    supported_dict["access_to_resources"] = "High"
    supported_dict["internet_access"] = "Yes"
    supported_dict["motivation_level"] = "High"
    supported_dict["tutoring_sessions"] = max(3, tutoring)
    projected_supported = round(float(np.clip(pipeline.predict(pd.DataFrame([supported_dict]))[0], 0.0, 100.0)), 1)
    support_gain = round(max(0.0, projected_supported - baseline_score), 1)

    tier_name, _, _ = get_tier_details(baseline_score)
    return {
        "baseline_predicted_score": baseline_score,
        "grade_tier": tier_name,
        "internet_access_active": internet_ok,
        "resource_equity_gap": resource_equity_gap,
        "support_ecosystem_index": ecosystem_index,
        "support_ecosystem_tier": support_tier,
        "projected_supported_score": projected_supported,
        "support_ecosystem_gain_pts": support_gain,
    }


@app.post("/v1/predict/stress-burnout-risk", tags=["Analytics"])
def predict_stress_burnout_risk(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Evaluate academic stress and burnout strain and project score recovery under a sustainable workload."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    baseline_score = round(float(np.clip(pipeline.predict(pd.DataFrame([student_dict]))[0], 0.0, 100.0)), 1)

    stress = float(student.stress_level)
    sleep = float(student.sleep_hours)
    hours_studied = float(student.hours_studied)
    screen_time = float(student.screen_time_hours)
    commute = float(student.commute_minutes)
    physical_act = float(student.physical_activity_hours)
    motivation = str(student.motivation_level).strip().lower()

    stress_pts = max(0.0, (stress - 2.0) / 8.0) * 38.0
    sleep_deficit_pts = max(0.0, 8.0 - sleep) * 7.5
    overwork_pts = max(0.0, hours_studied - 20.0) * 1.1
    screen_fatigue_pts = max(0.0, screen_time - 3.0) * 2.5
    commute_pts = max(0.0, commute - 30.0) * 0.12
    inactivity_pts = max(0.0, 3.0 - physical_act) * 3.0
    motivation_penalty = 8.0 if motivation == "low" else (0.0 if motivation == "high" else 3.0)

    burnout_risk_index = round(
        min(
            100.0,
            max(
                0.0,
                stress_pts
                + sleep_deficit_pts
                + overwork_pts
                + screen_fatigue_pts
                + commute_pts
                + inactivity_pts
                + motivation_penalty,
            ),
        ),
        1,
    )
    recovery_deficit_flag = (sleep < 6.5) or (stress >= 7.5)

    if burnout_risk_index >= 65.0:
        burnout_tier = "HIGH_BURNOUT_RISK"
    elif burnout_risk_index >= 35.0:
        burnout_tier = "MODERATE_STRAIN"
    else:
        burnout_tier = "SUSTAINABLE_WORKLOAD"

    recovered_dict = student_dict.copy()
    recovered_dict["stress_level"] = min(stress, 3.0)
    recovered_dict["sleep_hours"] = max(sleep, 8.0)
    recovered_dict["screen_time_hours"] = min(screen_time, 2.0)
    recovered_dict["physical_activity_hours"] = max(physical_act, 5.0)
    projected_recovered = round(float(np.clip(pipeline.predict(pd.DataFrame([recovered_dict]))[0], 0.0, 100.0)), 1)
    recovery_gain = round(max(0.0, projected_recovered - baseline_score), 1)

    tier_name, _, _ = get_tier_details(baseline_score)
    return {
        "baseline_predicted_score": baseline_score,
        "grade_tier": tier_name,
        "recovery_deficit_flag": recovery_deficit_flag,
        "burnout_risk_index": burnout_risk_index,
        "burnout_risk_tier": burnout_tier,
        "projected_recovered_score": projected_recovered,
        "burnout_recovery_gain_pts": recovery_gain,
    }


@app.post("/v1/predict/assignment-pacing-discipline", tags=["Analytics"])
def predict_assignment_pacing_discipline(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Evaluate coursework execution pacing, cramming/procrastination risk, and projected lift from disciplined pacing."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    baseline_score = round(float(np.clip(pipeline.predict(pd.DataFrame([student_dict]))[0], 0.0, 100.0)), 1)

    assignment_rate = float(student.assignment_completion_rate)
    quiz_avg = float(student.quiz_average)
    prev_score = float(student.previous_score)
    hours_studied = float(student.hours_studied)
    attendance = float(student.attendance_percent)
    sleep = float(student.sleep_hours)
    stress = float(student.stress_level)

    pacing_discipline_score = round(
        min(
            100.0,
            max(
                0.0,
                assignment_rate * 0.40
                + quiz_avg * 0.25
                + attendance * 0.20
                + min(100.0, hours_studied * 5.0) * 0.15
                - max(0.0, 6.5 - sleep) * 4.0
                - max(0.0, stress - 6.0) * 3.0,
            ),
        ),
        1,
    )
    cramming_risk_flag = (
        (assignment_rate < 75.0)
        or (quiz_avg + 10.0 < prev_score)
        or (sleep < 6.0 and stress >= 7.0)
    )

    if pacing_discipline_score < 45.0:
        pacing_tier = "HIGH_PROCRASTINATION_RISK"
    elif pacing_discipline_score < 75.0:
        pacing_tier = "INCONSISTENT_PACING"
    else:
        pacing_tier = "DISCIPLINED_PACING"

    disciplined_dict = student_dict.copy()
    disciplined_dict["assignment_completion_rate"] = max(assignment_rate, 95.0)
    disciplined_dict["quiz_average"] = max(quiz_avg, 88.0)
    disciplined_dict["attendance_percent"] = max(attendance, 94.0)
    disciplined_dict["sleep_hours"] = max(sleep, 7.5)
    projected_disciplined = round(
        float(np.clip(pipeline.predict(pd.DataFrame([disciplined_dict]))[0], 0.0, 100.0)),
        1,
    )
    pacing_lift = round(max(0.0, projected_disciplined - baseline_score), 1)

    tier_name, _, _ = get_tier_details(baseline_score)
    return {
        "baseline_predicted_score": baseline_score,
        "grade_tier": tier_name,
        "cramming_risk_flag": cramming_risk_flag,
        "pacing_discipline_score": pacing_discipline_score,
        "pacing_discipline_tier": pacing_tier,
        "projected_disciplined_score": projected_disciplined,
        "pacing_lift_pts": pacing_lift,
    }


@app.post("/v1/predict/learning-modality-alignment", tags=["Analytics"])
def predict_learning_modality_alignment(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Evaluate alignment between declared learning style and active study habits, plus projected score lift."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    baseline_score = round(float(np.clip(pipeline.predict(pd.DataFrame([student_dict]))[0], 0.0, 100.0)), 1)

    raw_style = (student.learning_style or "Visual").strip()
    style_key = raw_style.lower()
    hours_studied = float(student.hours_studied)
    practice_papers = float(student.practice_papers_solved)
    tutoring = float(student.tutoring_sessions)
    attendance = float(student.attendance_percent)
    assignment_rate = float(student.assignment_completion_rate)
    screen_time = float(student.screen_time_hours)
    physical_act = float(student.physical_activity_hours)

    resource_bonus_map = {"high": 12.0, "medium": 6.0, "low": 0.0}
    resource_bonus = resource_bonus_map.get((student.access_to_resources or "Medium").strip().lower(), 6.0)
    internet_bonus = 8.0 if (student.internet_access or "Yes").strip().lower() == "yes" else 0.0

    if style_key == "auditory":
        habit_fit = (
            min(35.0, attendance * 0.35)
            + min(25.0, tutoring * 6.0)
            + min(20.0, hours_studied * 1.2)
        )
        tactic = "Pair high-attendance lectures with active tutoring discussions and verbal recall sessions."
    elif style_key == "kinesthetic":
        habit_fit = (
            min(35.0, practice_papers * 3.5)
            + min(25.0, physical_act * 4.0)
            + min(20.0, assignment_rate * 0.20)
        )
        tactic = "Emphasize timed practice papers, hands-on problem sets, and structured active study breaks."
    elif style_key in {"reading/writing", "reading", "writing"}:
        habit_fit = (
            min(35.0, hours_studied * 1.8)
            + min(25.0, assignment_rate * 0.25)
            + min(20.0, practice_papers * 2.0)
        )
        tactic = "Synthesize written summaries, complete structured assignments early, and drill written mock exams."
    else:
        habit_fit = (
            min(30.0, hours_studied * 1.6)
            + min(25.0, practice_papers * 2.5)
            + max(0.0, 25.0 - max(0.0, screen_time - 3.5) * 4.5)
        )
        tactic = "Use concept maps and visual diagrams while curbing off-task screen fatigue during study blocks."

    alignment_score = round(min(100.0, max(0.0, resource_bonus + internet_bonus + habit_fit)), 1)
    modality_gap_flag = alignment_score < 60.0

    if alignment_score < 45.0:
        alignment_tier = "MISALIGNED_STUDY_HABITS"
    elif alignment_score < 75.0:
        alignment_tier = "PARTIAL_MODALITY_FIT"
    else:
        alignment_tier = "OPTIMAL_MODALITY_ALIGNMENT"

    aligned_dict = student_dict.copy()
    aligned_dict["hours_studied"] = max(hours_studied, 16.0)
    aligned_dict["practice_papers_solved"] = max(practice_papers, 9.0)
    aligned_dict["assignment_completion_rate"] = max(assignment_rate, 94.0)
    aligned_dict["attendance_percent"] = max(attendance, 94.0)
    aligned_dict["screen_time_hours"] = min(screen_time, 2.5)
    aligned_dict["access_to_resources"] = "High"
    projected_aligned = round(
        float(np.clip(pipeline.predict(pd.DataFrame([aligned_dict]))[0], 0.0, 100.0)),
        1,
    )
    alignment_lift = round(max(0.0, projected_aligned - baseline_score), 1)

    tier_name, _, _ = get_tier_details(baseline_score)
    return {
        "baseline_predicted_score": baseline_score,
        "grade_tier": tier_name,
        "learning_style": raw_style,
        "recommended_study_tactic": tactic,
        "modality_gap_flag": modality_gap_flag,
        "modality_alignment_score": alignment_score,
        "modality_alignment_tier": alignment_tier,
        "projected_aligned_score": projected_aligned,
        "modality_alignment_lift_pts": alignment_lift,
    }


@app.post("/v1/predict/exam-readiness-trajectory", tags=["Analytics"])
def predict_exam_readiness_trajectory(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Assess pre-exam trajectory momentum from prior scores, quizzes, assignments, and practice volume."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    baseline_score = round(float(np.clip(pipeline.predict(pd.DataFrame([student_dict]))[0], 0.0, 100.0)), 1)

    prev = float(student.previous_score)
    quiz = float(student.quiz_average)
    assign_rate = float(student.assignment_completion_rate)
    papers = float(student.practice_papers_solved)
    attendance = float(student.attendance_percent)

    assessment_delta = round(quiz - prev, 1)
    execution_score = min(35.0, assign_rate * 0.35) + min(25.0, papers * 2.5) + min(20.0, attendance * 0.20)
    momentum_adjustment = max(-15.0, min(20.0, 10.0 + assessment_delta * 0.8))
    readiness_index = round(min(100.0, max(0.0, execution_score + momentum_adjustment)), 1)
    momentum_warning_flag = assessment_delta < -5.0 or readiness_index < 55.0

    if readiness_index < 50.0 or assessment_delta <= -8.0:
        trajectory_tier = "DECLINING_TRAJECTORY"
    elif readiness_index < 78.0:
        trajectory_tier = "STEADY_PROGRESSION"
    else:
        trajectory_tier = "ACCELERATING_MOMENTUM"

    boosted_dict = student_dict.copy()
    boosted_dict["quiz_average"] = max(quiz, prev + 4.0, 86.0)
    boosted_dict["assignment_completion_rate"] = max(assign_rate, 95.0)
    boosted_dict["practice_papers_solved"] = max(papers, 10.0)
    boosted_dict["attendance_percent"] = max(attendance, 95.0)
    projected_boosted = round(
        float(np.clip(pipeline.predict(pd.DataFrame([boosted_dict]))[0], 0.0, 100.0)),
        1,
    )
    trajectory_lift = round(max(0.0, projected_boosted - baseline_score), 1)

    tier_name, _, _ = get_tier_details(baseline_score)
    return {
        "baseline_predicted_score": baseline_score,
        "grade_tier": tier_name,
        "quiz_vs_previous_delta": assessment_delta,
        "momentum_warning_flag": momentum_warning_flag,
        "exam_readiness_index": readiness_index,
        "trajectory_tier": trajectory_tier,
        "projected_ready_score": projected_boosted,
        "trajectory_lift_pts": trajectory_lift,
    }


@app.post("/v1/predict/cognitive-load-balance", tags=["Analytics"])
def predict_cognitive_load_balance(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Evaluate intrinsic study load vs. extraneous distraction/stress drag and project gains under balanced cognitive bandwidth."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    baseline_score = round(float(np.clip(pipeline.predict(pd.DataFrame([student_dict]))[0], 0.0, 100.0)), 1)

    study_hrs = float(student.hours_studied)
    assign_rate = float(student.assignment_completion_rate)
    tutoring = float(student.tutoring_sessions)
    screen_hrs = float(student.screen_time_hours)
    stress = float(student.stress_level)
    commute = float(student.commute_minutes)
    sleep_hrs = float(student.sleep_hours)

    intrinsic_load = round(
        min(100.0, (study_hrs / 20.0) * 50.0 + (assign_rate / 100.0) * 30.0 + min(tutoring, 4.0) * 5.0),
        1,
    )
    extraneous_drag = round(
        min(100.0, (screen_hrs / 8.0) * 40.0 + (stress / 10.0) * 35.0 + (commute / 90.0) * 25.0),
        1,
    )
    sleep_recovery = min(25.0, (sleep_hrs / 8.0) * 25.0)
    bandwidth_index = round(
        max(0.0, min(100.0, 0.55 * intrinsic_load + sleep_recovery - 0.45 * extraneous_drag + 15.0)),
        1,
    )
    overload_risk_flag = extraneous_drag >= 55.0 or bandwidth_index < 45.0

    if bandwidth_index < 45.0 or extraneous_drag >= 60.0:
        load_tier = "COGNITIVE_OVERLOAD_DRAG"
    elif bandwidth_index < 72.0:
        load_tier = "MODERATE_LOAD_FRICTION"
    else:
        load_tier = "OPTIMAL_COGNITIVE_BANDWIDTH"

    balanced_dict = student_dict.copy()
    balanced_dict["screen_time_hours"] = min(screen_hrs, 2.0)
    balanced_dict["stress_level"] = min(stress, 4.0)
    balanced_dict["sleep_hours"] = max(sleep_hrs, 8.0)
    balanced_dict["hours_studied"] = max(study_hrs, 15.0)
    balanced_dict["assignment_completion_rate"] = max(assign_rate, 92.0)
    projected_balanced = round(
        float(np.clip(pipeline.predict(pd.DataFrame([balanced_dict]))[0], 0.0, 100.0)),
        1,
    )
    bandwidth_lift = round(max(0.0, projected_balanced - baseline_score), 1)

    tier_name, _, _ = get_tier_details(baseline_score)
    return {
        "baseline_predicted_score": baseline_score,
        "grade_tier": tier_name,
        "intrinsic_study_load": intrinsic_load,
        "extraneous_drag_load": extraneous_drag,
        "cognitive_bandwidth_index": bandwidth_index,
        "overload_risk_flag": overload_risk_flag,
        "cognitive_load_tier": load_tier,
        "projected_balanced_score": projected_balanced,
        "cognitive_balance_lift_pts": bandwidth_lift,
    }


@app.post("/v1/predict/retention-consolidation-index", tags=["Analytics"])
def predict_retention_consolidation_index(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Evaluate long-term memory retention and spaced-repetition consolidation durability against sleep and screen interference."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    baseline_score = round(float(np.clip(pipeline.predict(pd.DataFrame([student_dict]))[0], 0.0, 100.0)), 1)

    sleep_hrs = float(student.sleep_hours)
    papers = float(student.practice_papers_solved)
    quiz = float(student.quiz_average)
    study_hrs = float(student.hours_studied)
    screen_hrs = float(student.screen_time_hours)
    stress = float(student.stress_level)

    sleep_consolidation_pts = min(30.0, max(0.0, (sleep_hrs - 4.5) * 7.5))
    spaced_practice_pts = min(25.0, max(0.0, papers * 2.5))
    retrieval_quiz_pts = min(25.0, max(0.0, quiz * 0.25))
    study_depth_pts = min(20.0, max(0.0, study_hrs * 1.1))
    interference_drag = max(0.0, (screen_hrs - 3.0) * 3.5) + max(0.0, (stress - 5.5) * 3.0)

    readiness_score = round(
        max(0.0, min(100.0, sleep_consolidation_pts + spaced_practice_pts + retrieval_quiz_pts + study_depth_pts - interference_drag)),
        1,
    )
    forgetting_curve_risk_flag = (sleep_hrs < 6.5) or (papers < 3.0) or (readiness_score < 50.0)

    if readiness_score < 45.0:
        retention_tier = "FRAGILE_MEMORY_CONSOLIDATION"
    elif readiness_score < 72.0:
        retention_tier = "MODERATE_RETENTION_STABILITY"
    else:
        retention_tier = "HIGH_DURABILITY_RETENTION"

    consolidated_dict = student_dict.copy()
    consolidated_dict["sleep_hours"] = max(sleep_hrs, 8.0)
    consolidated_dict["practice_papers_solved"] = max(papers, 9.0)
    consolidated_dict["quiz_average"] = max(quiz, 88.0)
    consolidated_dict["hours_studied"] = max(study_hrs, 16.0)
    consolidated_dict["screen_time_hours"] = min(screen_hrs, 2.0)
    consolidated_dict["stress_level"] = min(stress, 4.0)
    projected_consolidated = round(
        float(np.clip(pipeline.predict(pd.DataFrame([consolidated_dict]))[0], 0.0, 100.0)),
        1,
    )
    retention_lift = round(max(0.0, projected_consolidated - baseline_score), 1)

    tier_name, _, _ = get_tier_details(baseline_score)
    return {
        "baseline_predicted_score": baseline_score,
        "grade_tier": tier_name,
        "spaced_repetition_readiness_score": readiness_score,
        "interference_drag_pts": round(interference_drag, 1),
        "forgetting_curve_risk_flag": forgetting_curve_risk_flag,
        "retention_consolidation_tier": retention_tier,
        "projected_consolidated_score": projected_consolidated,
        "retention_lift_pts": retention_lift,
    }


@app.post("/v1/predict/test-anxiety-resilience", tags=["Analytics"])
def predict_test_anxiety_resilience(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Evaluate exam-day test-anxiety buffering capacity from mock practice volume, sleep adequacy, and stress load."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    baseline_score = round(float(np.clip(pipeline.predict(pd.DataFrame([student_dict]))[0], 0.0, 100.0)), 1)

    papers = float(student.practice_papers_solved)
    sleep_hrs = float(student.sleep_hours)
    stress = float(student.stress_level)
    quiz = float(student.quiz_average)
    screen_hrs = float(student.screen_time_hours)

    timed_mock_buffer = min(35.0, max(0.0, papers * 3.5))
    sleep_recovery_buffer = min(30.0, max(0.0, (sleep_hrs - 4.5) * 7.5))
    confidence_base = min(35.0, max(0.0, quiz * 0.35))
    cortisol_drag = round(
        max(0.0, (stress - 4.0) * 5.0) + max(0.0, (screen_hrs - 4.0) * 2.5),
        1,
    )

    resilience_score = round(
        max(0.0, min(100.0, timed_mock_buffer + sleep_recovery_buffer + confidence_base - cortisol_drag)),
        1,
    )
    anxiety_vulnerability_flag = (stress >= 7.0) or (papers < 3.0 and sleep_hrs < 6.5) or (resilience_score < 45.0)

    if resilience_score < 45.0:
        resilience_tier = "HIGH_ANXIETY_VULNERABILITY"
    elif resilience_score < 72.0:
        resilience_tier = "MODERATE_EXAM_COMPOSURE"
    else:
        resilience_tier = "HIGH_EXAM_COMPOSURE"

    composed_dict = student_dict.copy()
    composed_dict["practice_papers_solved"] = max(papers, 8.0)
    composed_dict["sleep_hours"] = max(sleep_hrs, 8.0)
    composed_dict["stress_level"] = min(stress, 3.0)
    composed_dict["screen_time_hours"] = min(screen_hrs, 2.0)
    projected_composed = round(
        float(np.clip(pipeline.predict(pd.DataFrame([composed_dict]))[0], 0.0, 100.0)),
        1,
    )
    mitigation_lift = round(max(0.0, projected_composed - baseline_score), 1)

    tier_name, _, _ = get_tier_details(baseline_score)
    return {
        "baseline_predicted_score": baseline_score,
        "grade_tier": tier_name,
        "anxiety_resilience_score": resilience_score,
        "timed_mock_buffer_pts": round(timed_mock_buffer, 1),
        "cortisol_drag_pts": cortisol_drag,
        "anxiety_vulnerability_flag": anxiety_vulnerability_flag,
        "resilience_tier": resilience_tier,
        "projected_composed_score": projected_composed,
        "anxiety_mitigation_lift_pts": mitigation_lift,
    }


@app.post("/v1/predict/metacognitive-study-calibration", tags=["Analytics"])
def predict_metacognitive_study_calibration(
    student: StudentInput,
    model_slug: Optional[str] = Query(default=None),
):
    """Evaluate self-monitoring calibration alignment across practice testing, assignment completion, and study hours."""
    pipeline, _ = get_pipeline(model_slug)
    student_dict = student.model_dump()
    baseline_score = round(float(np.clip(pipeline.predict(pd.DataFrame([student_dict]))[0], 0.0, 100.0)), 1)

    hours = float(student.hours_studied)
    quiz = float(student.quiz_average)
    assign = float(student.assignment_completion_rate)
    papers = float(student.practice_papers_solved)
    prev = float(student.previous_score)

    retrieval_rigor = min(45.0, max(0.0, papers * 4.5))
    execution_consistency = min(35.0, max(0.0, assign * 0.35))
    study_feedback_alignment = min(20.0, max(0.0, min(hours, 18.0) * 1.11))
    calibration_gap_pts = round(abs(quiz - prev), 1)
    illusion_of_competence_penalty = round(max(0.0, (10.0 - papers) * 1.5) if hours >= 12.0 and papers < 3.0 else 0.0, 1)

    calibration_score = round(
        max(
            0.0,
            min(
                100.0,
                retrieval_rigor + execution_consistency + study_feedback_alignment - illusion_of_competence_penalty,
            ),
        ),
        1,
    )
    overconfidence_risk_flag = (papers < 3.0 and hours >= 10.0) or calibration_score < 48.0

    if calibration_score < 48.0:
        calibration_tier = "UNDER_CALIBRATED"
    elif calibration_score < 76.0:
        calibration_tier = "DEVELOPING_CALIBRATION"
    else:
        calibration_tier = "WELL_CALIBRATED"

    calibrated_dict = student_dict.copy()
    calibrated_dict["practice_papers_solved"] = max(papers, 8.0)
    calibrated_dict["assignment_completion_rate"] = max(assign, 90.0)
    calibrated_dict["hours_studied"] = max(hours, 14.0)
    projected_calibrated = round(
        float(np.clip(pipeline.predict(pd.DataFrame([calibrated_dict]))[0], 0.0, 100.0)),
        1,
    )
    calibration_lift = round(max(0.0, projected_calibrated - baseline_score), 1)

    tier_name, _, _ = get_tier_details(baseline_score)
    return {
        "baseline_predicted_score": baseline_score,
        "grade_tier": tier_name,
        "metacognitive_calibration_score": calibration_score,
        "calibration_gap_pts": calibration_gap_pts,
        "illusion_of_competence_penalty": illusion_of_competence_penalty,
        "overconfidence_risk_flag": overconfidence_risk_flag,
        "calibration_tier": calibration_tier,
        "projected_calibrated_score": projected_calibrated,
        "calibration_lift_pts": calibration_lift,
    }









# Mount Production React Frontend if built
frontend_dist = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "dist"))
if os.path.exists(frontend_dist):
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
