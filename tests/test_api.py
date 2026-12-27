"""
Integration tests for Student Performance Predictor v2.0 FastAPI REST endpoints.
"""

from fastapi.testclient import TestClient
from src.api.app import app

client = TestClient(app)


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "HEALTHY"
    assert data["version"] == "2.0.0"
    assert data["models_available"] >= 9


def test_list_models_endpoint():
    res = client.get("/v1/models")
    assert res.status_code == 200
    data = res.json()
    assert len(data["models"]) == 9
    assert data["champion_model"]


def test_predict_endpoint_full_and_model_switch():
    payload = {
        "hours_studied": 14.0,
        "attendance_percent": 92.0,
        "previous_score": 82.0,
        "quiz_average": 85.0,
        "assignment_completion_rate": 90.0,
        "practice_papers_solved": 6,
        "sleep_hours": 7.5,
        "tutoring_sessions": 2,
        "physical_activity_hours": 5.0,
        "screen_time_hours": 2.5,
        "stress_level": 3,
        "commute_minutes": 20,
        "parental_involvement": "High",
        "motivation_level": "High",
        "access_to_resources": "High",
        "parental_education": "Master+",
        "extracurricular": "Yes",
        "internet_access": "Yes",
        "school_type": "Private",
        "learning_style": "Visual",
    }
    res = client.post("/v1/predict?model_slug=lightgbm", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert 0.0 <= data["predicted_score"] <= 100.0
    assert data["model_used"] == "LightGBM"
    assert len(data["confidence_interval"]) == 2
    assert len(data["engineered_features"]) == 8
    assert len(data["feature_contributions"]) > 0


def test_predict_batch_endpoint():
    payload = {
        "students": [
            {"hours_studied": 5.0, "previous_score": 55.0, "attendance_percent": 65.0},
            {"hours_studied": 16.0, "previous_score": 88.0, "attendance_percent": 95.0},
        ]
    }
    res = client.post("/v1/predict/batch", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["count"] == 2
    assert len(data["predictions"]) == 2
    assert data["predictions"][1]["predicted_score"] > data["predictions"][0]["predicted_score"]


def test_simulate_endpoint():
    payload = {
        "hours_studied": 5.0,
        "attendance_percent": 85.0,
        "previous_score": 75.0,
    }
    res = client.post(
        "/v1/simulate?feature_name=hours_studied&min_val=2.0&max_val=18.0&steps=5",
        json=payload,
    )
    assert res.status_code == 200
    data = res.json()
    assert data["feature_name"] == "hours_studied"
    assert len(data["trajectory"]) == 5
    assert data["trajectory"][-1]["predicted_score"] >= data["trajectory"][0]["predicted_score"]


def test_benchmarks_and_dataset_and_catalog_endpoints():
    bench = client.get("/v1/benchmarks")
    assert bench.status_code == 200
    assert bench.json()["dataset_summary"]["total_rows"] >= 20000

    ds = client.get("/v1/dataset/summary?sample_limit=5")
    assert ds.status_code == 200
    assert len(ds.json()["sample_records"]) == 5

    cat = client.get("/v1/pretrained/catalog")
    assert cat.status_code == 200
    assert len(cat.json()["catalog"]) >= 5


def test_registry_diagnostics_endpoint():
    res = client.get("/v1/system/registry-diagnostics")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "READY"
    assert data["champion_artifact_available"] is True
    assert data["registry_count"] >= 9
    assert data["datasets"]["primary_20k"]["available"] is True


def test_intervention_plan_endpoint():
    payload = {
        "hours_studied": 6.0,
        "attendance_percent": 74.0,
        "previous_score": 68.0,
        "assignment_completion_rate": 72.0,
        "practice_papers_solved": 2,
        "tutoring_sessions": 0,
        "sleep_hours": 5.5,
    }
    res = client.post("/v1/predict/intervention-plan?target_score=80.0", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["combined_projected_score"] >= data["current_score"]
    assert len(data["ranked_interventions"]) == 6
    assert data["ranked_interventions"][0]["score_gain"] >= data["ranked_interventions"][-1]["score_gain"]


def test_model_consensus_endpoint():
    payload = {
        "hours_studied": 12.0,
        "attendance_percent": 90.0,
        "previous_score": 80.0,
        "quiz_average": 82.0,
        "assignment_completion_rate": 88.0,
        "practice_papers_solved": 5,
        "sleep_hours": 7.5,
    }
    res = client.post("/v1/predict/model-consensus", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["models_evaluated"] >= 9
    assert 0.0 <= data["consensus_mean_score"] <= 100.0
    assert data["agreement_level"] in ("HIGH", "MODERATE", "DIVERGENT")
    assert len(data["prediction_range"]) == 2
    assert data["prediction_range"][0] <= data["consensus_mean_score"] <= data["prediction_range"][1]
    assert len(data["per_model_predictions"]) == data["models_evaluated"]


def test_cohort_percentile_endpoint():
    payload = {
        "hours_studied": 16.0,
        "attendance_percent": 95.0,
        "previous_score": 88.0,
        "quiz_average": 90.0,
        "assignment_completion_rate": 94.0,
        "practice_papers_solved": 8,
        "sleep_hours": 8.0,
    }
    res = client.post("/v1/predict/cohort-percentile", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert 0.5 <= data["estimated_percentile"] <= 99.9
    assert data["estimated_percentile"] > 50.0
    assert "cohort_standing" in data
    assert data["feature_vs_cohort_deltas"]["hours_studied"] > 0



def test_cohort_benchmark_endpoint():
    payload = {
        "hours_studied": 15.0,
        "attendance_percent": 94.0,
        "previous_score": 84.0,
        "quiz_average": 86.0,
        "assignment_completion_rate": 92.0,
        "practice_papers_solved": 6,
        "sleep_hours": 7.8,
    }
    res = client.post("/v1/predict/cohort-benchmark", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert 0.0 <= data["student_predicted_score"] <= 100.0
    assert 1.0 <= data["estimated_percentile"] <= 99.0
    assert data["standing_vs_cohort"] in ("ABOVE_MEDIAN", "BELOW_MEDIAN")
    assert "hours_studied_delta" in data["habit_deltas"]


def test_study_efficiency_audit_endpoint():
    payload = {
        "hours_studied": 18.0,
        "attendance_percent": 92.0,
        "previous_score": 81.0,
        "quiz_average": 84.0,
        "assignment_completion_rate": 90.0,
        "practice_papers_solved": 6,
        "sleep_hours": 5.5,
        "screen_time_hours": 3.5,
        "stress_level": 8,
    }
    res = client.post("/v1/predict/study-efficiency-audit", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert 0.0 <= data["predicted_score"] <= 100.0
    assert data["score_per_study_hour"] > 0.0
    assert data["sleep_deficit_hours"] == 2.0
    assert data["engagement_composite"] == 91.0
    assert data["estimated_distraction_drag_pts"] == 2.7
    assert data["burnout_risk_tier"] == "HIGH"


def test_grade_tier_readiness_endpoint():
    payload = {
        "hours_studied": 11.0,
        "attendance_percent": 86.0,
        "previous_score": 76.0,
        "quiz_average": 78.0,
        "assignment_completion_rate": 84.0,
        "practice_papers_solved": 4,
        "sleep_hours": 7.5,
    }
    res = client.post("/v1/predict/grade-tier-readiness", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert 0.0 <= data["predicted_score"] <= 100.0
    assert data["buffer_above_tier_floor"] >= 0.0
    assert data["points_to_next_tier"] >= 0.0
    assert data["estimated_additional_study_hours"] >= 0.0
    assert isinstance(data["at_top_tier"], bool)


def test_attendance_coursework_synergy_endpoint():
    payload = {
        "hours_studied": 10.0,
        "attendance_percent": 72.0,
        "previous_score": 74.0,
        "quiz_average": 78.5,
        "assignment_completion_rate": 70.0,
        "practice_papers_solved": 4,
        "sleep_hours": 7.5,
    }
    res = client.post("/v1/predict/attendance-coursework-synergy", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert 0.0 <= data["predicted_score"] <= 100.0
    assert data["attendance_completion_synergy_index"] == 70.99
    assert data["formative_momentum_delta"] == 4.5
    assert data["syllabus_coverage_risk"] == "HIGH"
    assert data["projected_score_at_95_synergy"] >= data["predicted_score"]
    assert data["synergy_unlock_gain_pts"] >= 0.0


def test_sleep_cognitive_recovery_endpoint():
    payload = {
        "hours_studied": 12.0,
        "attendance_percent": 88.0,
        "previous_score": 76.0,
        "quiz_average": 78.0,
        "assignment_completion_rate": 85.0,
        "practice_papers_solved": 4,
        "sleep_hours": 5.5,
        "screen_time_hours": 5.5,
        "stress_level": 8,
    }
    res = client.post("/v1/predict/sleep-cognitive-recovery", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert 0.0 <= data["predicted_score"] <= 100.0
    assert data["sleep_deficit_hours"] == 2.5
    assert data["cognitive_fatigue_tier"] == "HIGH_COGNITIVE_FATIGUE"
    assert 0.65 <= data["cognitive_retention_multiplier"] <= 1.0
    assert data["projected_score_with_optimal_recovery"] >= data["predicted_score"]
    assert data["sleep_recovery_gain_pts"] >= 0.0


def test_practice_mastery_roi_endpoint():
    payload = {
        "hours_studied": 10.0,
        "attendance_percent": 85.0,
        "previous_score": 72.0,
        "quiz_average": 73.0,
        "assignment_completion_rate": 82.0,
        "practice_papers_solved": 2,
        "tutoring_sessions": 0,
        "sleep_hours": 7.5,
    }
    res = client.post("/v1/predict/practice-mastery-roi", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert 0.0 <= data["predicted_score"] <= 100.0
    assert data["practice_mastery_tier"] == "LOW_PRACTICE_VOLUME"
    assert data["projected_score_at_full_practice"] >= data["predicted_score"]
    assert data["practice_mastery_gain_pts"] >= 0.0


def test_time_budget_allocation_endpoint():
    payload = {
        "hours_studied": 7.0,
        "attendance_percent": 85.0,
        "previous_score": 72.0,
        "quiz_average": 74.0,
        "assignment_completion_rate": 82.0,
        "practice_papers_solved": 3,
        "sleep_hours": 7.0,
        "screen_time_hours": 5.0,
        "physical_activity_hours": 2.0,
        "commute_minutes": 45,
    }
    res = client.post("/v1/predict/time-budget-allocation", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert 0.0 <= data["predicted_score"] <= 100.0
    assert data["weekly_screen_hours"] == 35.0
    assert data["study_to_screen_ratio"] == 0.2
    assert data["time_allocation_tier"] == "HIGH_TIME_FRAGMENTATION"
    assert data["projected_score_after_reallocation"] >= data["predicted_score"]
    assert data["reallocation_score_gain_pts"] >= 0.0


def test_exam_readiness_velocity_endpoint():
    decel_payload = {
        "hours_studied": 7.0,
        "attendance_percent": 78.0,
        "previous_score": 76.0,
        "quiz_average": 71.0,
        "assignment_completion_rate": 70.0,
        "practice_papers_solved": 2,
        "sleep_hours": 7.0,
    }
    res_decel = client.post("/v1/predict/exam-readiness-velocity", json=decel_payload)
    assert res_decel.status_code == 200
    d1 = res_decel.json()
    assert 0.0 <= d1["predicted_score"] <= 100.0
    assert d1["formative_quiz_momentum"] == -5.0
    assert d1["velocity_tier"] == "AT_RISK_DECELERATION"
    assert d1["projected_score_at_target_velocity"] >= d1["predicted_score"]

    accel_payload = {
        "hours_studied": 14.0,
        "attendance_percent": 94.0,
        "previous_score": 78.0,
        "quiz_average": 86.0,
        "assignment_completion_rate": 96.0,
        "practice_papers_solved": 8,
        "sleep_hours": 8.0,
    }
    res_accel = client.post("/v1/predict/exam-readiness-velocity", json=accel_payload)
    assert res_accel.status_code == 200
    d2 = res_accel.json()
    assert d2["formative_quiz_momentum"] == 8.0
    assert d2["velocity_tier"] == "ACCELERATING_MASTERY"


def test_academic_resilience_endpoint():
    overloaded_payload = {
        "hours_studied": 7.0,
        "attendance_percent": 65.0,
        "previous_score": 68.0,
        "quiz_average": 66.0,
        "assignment_completion_rate": 60.0,
        "practice_papers_solved": 2,
        "tutoring_sessions": 0,
        "physical_activity_hours": 1.0,
        "screen_time_hours": 7.0,
        "stress_level": 9,
        "commute_minutes": 80,
    }
    res_vuln = client.post("/v1/predict/academic-resilience", json=overloaded_payload)
    assert res_vuln.status_code == 200
    d1 = res_vuln.json()
    assert 0.0 <= d1["predicted_score"] <= 100.0
    assert d1["stressor_load_index"] > 60.0
    assert d1["resilience_tier"] == "VULNERABLE_STRESSOR_OVERLOAD"
    assert d1["projected_buffered_score"] >= d1["predicted_score"]
    assert d1["resilience_buffer_gain_pts"] >= 0.0

    resilient_payload = {
        "hours_studied": 14.0,
        "attendance_percent": 96.0,
        "previous_score": 84.0,
        "quiz_average": 88.0,
        "assignment_completion_rate": 95.0,
        "practice_papers_solved": 8,
        "tutoring_sessions": 4,
        "physical_activity_hours": 6.0,
        "screen_time_hours": 2.0,
        "stress_level": 3,
        "commute_minutes": 15,
    }
    res_high = client.post("/v1/predict/academic-resilience", json=resilient_payload)
    assert res_high.status_code == 200
    d2 = res_high.json()
    assert d2["net_resilience_score"] >= 45.0
    assert d2["resilience_tier"] == "HIGH_ACADEMIC_RESILIENCE"


def test_consistency_momentum_endpoint():
    fragmented_payload = {
        "hours_studied": 6.0,
        "attendance_percent": 62.0,
        "previous_score": 74.0,
        "quiz_average": 68.0,
        "assignment_completion_rate": 58.0,
        "sleep_hours": 5.5,
    }
    res_frag = client.post("/v1/predict/consistency-momentum", json=fragmented_payload)
    assert res_frag.status_code == 200
    d1 = res_frag.json()
    assert 0.0 <= d1["predicted_score"] <= 100.0
    assert d1["habit_consistency_score"] < 70.0
    assert d1["quiz_trend_delta"] == -6.0
    assert d1["consistency_tier"] == "FRAGMENTED_STUDY_CONSISTENCY"
    assert d1["projected_consistent_score"] >= d1["predicted_score"]

    high_payload = {
        "hours_studied": 15.0,
        "attendance_percent": 95.0,
        "previous_score": 82.0,
        "quiz_average": 87.0,
        "assignment_completion_rate": 96.0,
        "sleep_hours": 8.0,
    }
    res_high = client.post("/v1/predict/consistency-momentum", json=high_payload)
    assert res_high.status_code == 200
    d2 = res_high.json()
    assert d2["habit_consistency_score"] >= 86.0
    assert d2["quiz_trend_delta"] == 5.0
    assert d2["consistency_tier"] == "HIGH_CONSISTENCY_MOMENTUM"


def test_digital_wellness_focus_endpoint():
    fragmented_payload = {
        "hours_studied": 7.0,
        "attendance_percent": 82.0,
        "previous_score": 72.0,
        "quiz_average": 73.0,
        "assignment_completion_rate": 78.0,
        "sleep_hours": 5.5,
        "screen_time_hours": 6.5,
        "stress_level": 8,
    }
    res_frag = client.post("/v1/predict/digital-wellness-focus", json=fragmented_payload)
    assert res_frag.status_code == 200
    d1 = res_frag.json()
    assert 0.0 <= d1["predicted_score"] <= 100.0
    assert d1["daily_study_hours"] == 1.0
    assert d1["daily_screen_hours"] == 6.5
    assert d1["deep_work_focus_ratio"] < 0.22
    assert d1["digital_overload_index"] >= 55.0
    assert d1["focus_wellness_tier"] == "HIGH_DIGITAL_FRAGMENTATION"
    assert d1["projected_focused_score"] >= d1["predicted_score"]

    aligned_payload = {
        "hours_studied": 17.5,
        "attendance_percent": 94.0,
        "previous_score": 84.0,
        "quiz_average": 88.0,
        "assignment_completion_rate": 95.0,
        "sleep_hours": 8.0,
        "screen_time_hours": 1.5,
        "stress_level": 2,
    }
    res_aligned = client.post("/v1/predict/digital-wellness-focus", json=aligned_payload)
    assert res_aligned.status_code == 200
    d2 = res_aligned.json()
    assert d2["deep_work_focus_ratio"] >= 0.35
    assert d2["digital_overload_index"] < 30.0
    assert d2["focus_wellness_tier"] == "DEEP_WORK_ALIGNED"


def test_tutoring_intervention_lift_endpoint():
    unsupported_payload = {
        "hours_studied": 6.5,
        "attendance_percent": 74.0,
        "previous_score": 66.0,
        "quiz_average": 65.0,
        "assignment_completion_rate": 72.0,
        "practice_papers_solved": 1,
        "tutoring_sessions": 0,
        "sleep_hours": 6.8,
    }
    res_low = client.post("/v1/predict/tutoring-intervention-lift", json=unsupported_payload)
    assert res_low.status_code == 200
    d1 = res_low.json()
    assert 0.0 <= d1["baseline_predicted_score"] <= 100.0
    assert d1["support_utilization_index"] < 35.0
    assert d1["intervention_priority_tier"] == "HIGH_PRIORITY_SUPPORT"
    assert d1["projected_supported_score"] >= d1["baseline_predicted_score"]
    assert d1["projected_tutoring_lift_pts"] >= 0.0

    supported_payload = {
        "hours_studied": 15.0,
        "attendance_percent": 95.0,
        "previous_score": 86.0,
        "quiz_average": 89.0,
        "assignment_completion_rate": 96.0,
        "practice_papers_solved": 9,
        "tutoring_sessions": 4,
        "sleep_hours": 8.0,
    }
    res_high = client.post("/v1/predict/tutoring-intervention-lift", json=supported_payload)
    assert res_high.status_code == 200
    d2 = res_high.json()
    assert d2["support_utilization_index"] >= 70.0
    assert d2["intervention_priority_tier"] == "WELL_SUPPORTED_LEARNER"


def test_attendance_recovery_sensitivity_endpoint():
    absent_payload = {
        "hours_studied": 9.0,
        "attendance_percent": 62.0,
        "previous_score": 70.0,
        "quiz_average": 69.0,
        "assignment_completion_rate": 75.0,
        "sleep_hours": 7.0,
    }
    res_low = client.post("/v1/predict/attendance-recovery-sensitivity", json=absent_payload)
    assert res_low.status_code == 200
    d1 = res_low.json()
    assert 0.0 <= d1["baseline_predicted_score"] <= 100.0
    assert d1["attendance_gap_to_95"] == 33.0
    assert d1["attendance_risk_tier"] == "CRITICAL_ABSENTEEISM"
    assert len(d1["scenario_curve"]) == 4
    assert d1["projected_score_at_95_attendance"] >= d1["baseline_predicted_score"]

    strong_payload = {
        "hours_studied": 15.0,
        "attendance_percent": 96.0,
        "previous_score": 85.0,
        "quiz_average": 88.0,
        "assignment_completion_rate": 95.0,
        "sleep_hours": 8.0,
    }
    res_high = client.post("/v1/predict/attendance-recovery-sensitivity", json=strong_payload)
    assert res_high.status_code == 200
    d2 = res_high.json()
    assert d2["attendance_gap_to_95"] == 0.0
    assert d2["attendance_risk_tier"] == "STRONG_ATTENDANCE_HABIT"


def test_commute_fatigue_impact_endpoint():
    long_commute = {
        "hours_studied": 8.0,
        "attendance_percent": 80.0,
        "previous_score": 72.0,
        "quiz_average": 73.0,
        "assignment_completion_rate": 78.0,
        "sleep_hours": 6.2,
        "commute_minutes": 75,
    }
    res_high = client.post("/v1/predict/commute-fatigue-impact", json=long_commute)
    assert res_high.status_code == 200
    d1 = res_high.json()
    assert 0.0 <= d1["baseline_predicted_score"] <= 100.0
    assert d1["weekly_commute_hours"] == 12.5
    assert d1["commute_fatigue_tier"] == "HIGH_TRANSIT_DRAIN"
    assert d1["projected_score_with_short_commute"] >= d1["baseline_predicted_score"]

    short_commute = {
        "hours_studied": 14.0,
        "attendance_percent": 94.0,
        "previous_score": 84.0,
        "quiz_average": 87.0,
        "assignment_completion_rate": 95.0,
        "sleep_hours": 8.0,
        "commute_minutes": 15,
    }
    res_low = client.post("/v1/predict/commute-fatigue-impact", json=short_commute)
    assert res_low.status_code == 200
    d2 = res_low.json()
    assert d2["weekly_commute_hours"] == 2.5
    assert d2["commute_fatigue_tier"] == "LOW_COMMUTE_FRICTION"


def test_extracurricular_wellness_balance_endpoint():
    sedentary_payload = {
        "hours_studied": 10.0,
        "attendance_percent": 82.0,
        "previous_score": 71.0,
        "quiz_average": 72.0,
        "assignment_completion_rate": 78.0,
        "physical_activity_hours": 0.5,
        "extracurricular": "No",
        "sleep_hours": 5.5,
        "stress_level": 8.5,
    }
    res_low = client.post("/v1/predict/extracurricular-wellness-balance", json=sedentary_payload)
    assert res_low.status_code == 200
    d1 = res_low.json()
    assert 0.0 <= d1["baseline_predicted_score"] <= 100.0
    assert d1["extracurricular_active"] is False
    assert d1["active_recovery_balance_index"] < 45.0
    assert d1["wellness_balance_tier"] == "SEDENTARY_STRESS_IMBALANCE"
    assert d1["projected_balanced_score"] >= d1["baseline_predicted_score"]

    balanced_payload = {
        "hours_studied": 14.0,
        "attendance_percent": 94.0,
        "previous_score": 85.0,
        "quiz_average": 88.0,
        "assignment_completion_rate": 95.0,
        "physical_activity_hours": 5.5,
        "extracurricular": "Yes",
        "sleep_hours": 8.0,
        "stress_level": 3.0,
    }
    res_high = client.post("/v1/predict/extracurricular-wellness-balance", json=balanced_payload)
    assert res_high.status_code == 200
    d2 = res_high.json()
    assert d2["extracurricular_active"] is True
    assert d2["active_recovery_balance_index"] >= 75.0
    assert d2["wellness_balance_tier"] == "OPTIMAL_HOLISTIC_BALANCE"


def test_support_ecosystem_readiness_endpoint():
    undersupported_payload = {
        "hours_studied": 10.0,
        "attendance_percent": 82.0,
        "previous_score": 68.0,
        "quiz_average": 70.0,
        "assignment_completion_rate": 75.0,
        "parental_involvement": "Low",
        "access_to_resources": "Low",
        "motivation_level": "Low",
        "internet_access": "No",
        "tutoring_sessions": 0,
    }
    res_low = client.post("/v1/predict/support-ecosystem-readiness", json=undersupported_payload)
    assert res_low.status_code == 200
    d1 = res_low.json()
    assert 0.0 <= d1["baseline_predicted_score"] <= 100.0
    assert d1["internet_access_active"] is False
    assert d1["resource_equity_gap"] is True
    assert d1["support_ecosystem_index"] < 45.0
    assert d1["support_ecosystem_tier"] == "UNDER_SUPPORTED_ECOSYSTEM"
    assert d1["projected_supported_score"] >= d1["baseline_predicted_score"]

    strong_payload = {
        "hours_studied": 14.0,
        "attendance_percent": 94.0,
        "previous_score": 85.0,
        "quiz_average": 88.0,
        "assignment_completion_rate": 95.0,
        "parental_involvement": "High",
        "access_to_resources": "High",
        "motivation_level": "High",
        "internet_access": "Yes",
        "tutoring_sessions": 3,
    }
    res_high = client.post("/v1/predict/support-ecosystem-readiness", json=strong_payload)
    assert res_high.status_code == 200
    d2 = res_high.json()
    assert d2["internet_access_active"] is True
    assert d2["resource_equity_gap"] is False
    assert d2["support_ecosystem_index"] >= 75.0
    assert d2["support_ecosystem_tier"] == "STRONG_SUPPORT_ECOSYSTEM"


def test_stress_burnout_risk_endpoint():
    burnout_payload = {
        "hours_studied": 28.0,
        "attendance_percent": 80.0,
        "previous_score": 72.0,
        "quiz_average": 74.0,
        "assignment_completion_rate": 78.0,
        "sleep_hours": 4.5,
        "stress_level": 9.5,
        "screen_time_hours": 7.5,
        "commute_minutes": 95.0,
        "physical_activity_hours": 0.5,
        "motivation_level": "Low",
    }
    res_high = client.post("/v1/predict/stress-burnout-risk", json=burnout_payload)
    assert res_high.status_code == 200
    b1 = res_high.json()
    assert 0.0 <= b1["baseline_predicted_score"] <= 100.0
    assert b1["recovery_deficit_flag"] is True
    assert b1["burnout_risk_index"] >= 65.0
    assert b1["burnout_risk_tier"] == "HIGH_BURNOUT_RISK"
    assert b1["projected_recovered_score"] >= b1["baseline_predicted_score"]

    sustainable_payload = {
        "hours_studied": 12.0,
        "attendance_percent": 94.0,
        "previous_score": 86.0,
        "quiz_average": 88.0,
        "assignment_completion_rate": 95.0,
        "sleep_hours": 8.5,
        "stress_level": 2.5,
        "screen_time_hours": 2.0,
        "commute_minutes": 15.0,
        "physical_activity_hours": 6.0,
        "motivation_level": "High",
    }
    res_low = client.post("/v1/predict/stress-burnout-risk", json=sustainable_payload)
    assert res_low.status_code == 200
    b2 = res_low.json()
    assert b2["recovery_deficit_flag"] is False
    assert b2["burnout_risk_index"] < 35.0
    assert b2["burnout_risk_tier"] == "SUSTAINABLE_WORKLOAD"


def test_assignment_pacing_discipline_endpoint():
    procrastinating_payload = {
        "hours_studied": 6.0,
        "attendance_percent": 65.0,
        "previous_score": 68.0,
        "quiz_average": 52.0,
        "assignment_completion_rate": 45.0,
        "sleep_hours": 5.0,
        "stress_level": 8.5,
        "screen_time_hours": 6.0,
        "commute_minutes": 30.0,
        "physical_activity_hours": 2.0,
        "motivation_level": "Low",
    }
    res_risk = client.post("/v1/predict/assignment-pacing-discipline", json=procrastinating_payload)
    assert res_risk.status_code == 200
    p1 = res_risk.json()
    assert 0.0 <= p1["baseline_predicted_score"] <= 100.0
    assert p1["cramming_risk_flag"] is True
    assert p1["pacing_discipline_score"] < 45.0
    assert p1["pacing_discipline_tier"] == "HIGH_PROCRASTINATION_RISK"
    assert p1["projected_disciplined_score"] >= p1["baseline_predicted_score"]

    disciplined_payload = {
        "hours_studied": 18.0,
        "attendance_percent": 95.0,
        "previous_score": 88.0,
        "quiz_average": 90.0,
        "assignment_completion_rate": 96.0,
        "sleep_hours": 8.0,
        "stress_level": 3.0,
        "screen_time_hours": 2.0,
        "commute_minutes": 15.0,
        "physical_activity_hours": 5.0,
        "motivation_level": "High",
    }
    res_disc = client.post("/v1/predict/assignment-pacing-discipline", json=disciplined_payload)
    assert res_disc.status_code == 200
    p2 = res_disc.json()
    assert p2["cramming_risk_flag"] is False
    assert p2["pacing_discipline_score"] >= 75.0
    assert p2["pacing_discipline_tier"] == "DISCIPLINED_PACING"


def test_learning_modality_alignment_endpoint():
    misaligned_payload = {
        "hours_studied": 4.0,
        "attendance_percent": 65.0,
        "previous_score": 66.0,
        "quiz_average": 58.0,
        "assignment_completion_rate": 50.0,
        "practice_papers_solved": 1.0,
        "tutoring_sessions": 0,
        "physical_activity_hours": 1.0,
        "screen_time_hours": 8.0,
        "access_to_resources": "Low",
        "internet_access": "No",
        "learning_style": "Kinesthetic",
    }
    res_low = client.post("/v1/predict/learning-modality-alignment", json=misaligned_payload)
    assert res_low.status_code == 200
    m1 = res_low.json()
    assert 0.0 <= m1["baseline_predicted_score"] <= 100.0
    assert m1["learning_style"] == "Kinesthetic"
    assert m1["modality_gap_flag"] is True
    assert m1["modality_alignment_score"] < 45.0
    assert m1["modality_alignment_tier"] == "MISALIGNED_STUDY_HABITS"
    assert m1["projected_aligned_score"] >= m1["baseline_predicted_score"]

    aligned_payload = {
        "hours_studied": 18.0,
        "attendance_percent": 95.0,
        "previous_score": 88.0,
        "quiz_average": 90.0,
        "assignment_completion_rate": 96.0,
        "practice_papers_solved": 10.0,
        "tutoring_sessions": 3,
        "physical_activity_hours": 5.0,
        "screen_time_hours": 2.0,
        "access_to_resources": "High",
        "internet_access": "Yes",
        "learning_style": "Visual",
    }
    res_high = client.post("/v1/predict/learning-modality-alignment", json=aligned_payload)
    assert res_high.status_code == 200
    m2 = res_high.json()
    assert m2["learning_style"] == "Visual"
    assert m2["modality_gap_flag"] is False
    assert m2["modality_alignment_score"] >= 75.0
    assert m2["modality_alignment_tier"] == "OPTIMAL_MODALITY_ALIGNMENT"


def test_exam_readiness_trajectory_endpoint():
    declining_payload = {
        "hours_studied": 5.0,
        "attendance_percent": 62.0,
        "previous_score": 78.0,
        "quiz_average": 58.0,
        "assignment_completion_rate": 48.0,
        "practice_papers_solved": 1.0,
    }
    res_low = client.post("/v1/predict/exam-readiness-trajectory", json=declining_payload)
    assert res_low.status_code == 200
    t1 = res_low.json()
    assert 0.0 <= t1["baseline_predicted_score"] <= 100.0
    assert t1["quiz_vs_previous_delta"] == -20.0
    assert t1["momentum_warning_flag"] is True
    assert t1["exam_readiness_index"] < 50.0
    assert t1["trajectory_tier"] == "DECLINING_TRAJECTORY"
    assert t1["projected_ready_score"] >= t1["baseline_predicted_score"]

    accelerating_payload = {
        "hours_studied": 18.0,
        "attendance_percent": 96.0,
        "previous_score": 82.0,
        "quiz_average": 91.0,
        "assignment_completion_rate": 96.0,
        "practice_papers_solved": 10.0,
    }
    res_high = client.post("/v1/predict/exam-readiness-trajectory", json=accelerating_payload)
    assert res_high.status_code == 200
    t2 = res_high.json()
    assert t2["quiz_vs_previous_delta"] == 9.0
    assert t2["momentum_warning_flag"] is False
    assert t2["exam_readiness_index"] >= 78.0
    assert t2["trajectory_tier"] == "ACCELERATING_MOMENTUM"


def test_cognitive_load_balance_endpoint():
    overloaded_payload = {
        "hours_studied": 6.0,
        "attendance_percent": 75.0,
        "previous_score": 68.0,
        "quiz_average": 65.0,
        "assignment_completion_rate": 50.0,
        "tutoring_sessions": 0,
        "screen_time_hours": 7.5,
        "stress_level": 9.0,
        "commute_minutes": 80.0,
        "sleep_hours": 5.0,
    }
    res_low = client.post("/v1/predict/cognitive-load-balance", json=overloaded_payload)
    assert res_low.status_code == 200
    c1 = res_low.json()
    assert 0.0 <= c1["baseline_predicted_score"] <= 100.0
    assert c1["extraneous_drag_load"] >= 60.0
    assert c1["overload_risk_flag"] is True
    assert c1["cognitive_load_tier"] == "COGNITIVE_OVERLOAD_DRAG"
    assert c1["projected_balanced_score"] >= c1["baseline_predicted_score"]

    balanced_payload = {
        "hours_studied": 18.0,
        "attendance_percent": 95.0,
        "previous_score": 85.0,
        "quiz_average": 89.0,
        "assignment_completion_rate": 96.0,
        "tutoring_sessions": 3,
        "screen_time_hours": 1.5,
        "stress_level": 2.5,
        "commute_minutes": 15.0,
        "sleep_hours": 8.0,
    }
    res_high = client.post("/v1/predict/cognitive-load-balance", json=balanced_payload)
    assert res_high.status_code == 200
    c2 = res_high.json()
    assert c2["extraneous_drag_load"] < 30.0
    assert c2["cognitive_bandwidth_index"] >= 72.0
    assert c2["overload_risk_flag"] is False
    assert c2["cognitive_load_tier"] == "OPTIMAL_COGNITIVE_BANDWIDTH"


def test_retention_consolidation_index_endpoint():
    fragile_payload = {
        "hours_studied": 4.0,
        "attendance_percent": 68.0,
        "previous_score": 70.0,
        "quiz_average": 55.0,
        "assignment_completion_rate": 52.0,
        "practice_papers_solved": 1.0,
        "sleep_hours": 5.0,
        "screen_time_hours": 7.5,
        "stress_level": 8.5,
    }
    res_low = client.post("/v1/predict/retention-consolidation-index", json=fragile_payload)
    assert res_low.status_code == 200
    r1 = res_low.json()
    assert 0.0 <= r1["baseline_predicted_score"] <= 100.0
    assert r1["forgetting_curve_risk_flag"] is True
    assert r1["spaced_repetition_readiness_score"] < 45.0
    assert r1["retention_consolidation_tier"] == "FRAGILE_MEMORY_CONSOLIDATION"
    assert r1["projected_consolidated_score"] >= r1["baseline_predicted_score"]

    durable_payload = {
        "hours_studied": 18.0,
        "attendance_percent": 95.0,
        "previous_score": 86.0,
        "quiz_average": 90.0,
        "assignment_completion_rate": 96.0,
        "practice_papers_solved": 10.0,
        "sleep_hours": 8.0,
        "screen_time_hours": 2.0,
        "stress_level": 2.5,
    }
    res_high = client.post("/v1/predict/retention-consolidation-index", json=durable_payload)
    assert res_high.status_code == 200
    r2 = res_high.json()
    assert r2["forgetting_curve_risk_flag"] is False
    assert r2["spaced_repetition_readiness_score"] >= 72.0
    assert r2["retention_consolidation_tier"] == "HIGH_DURABILITY_RETENTION"


def test_test_anxiety_resilience_endpoint():
    anxious_payload = {
        "hours_studied": 5.0,
        "attendance_percent": 72.0,
        "previous_score": 68.0,
        "quiz_average": 58.0,
        "assignment_completion_rate": 60.0,
        "practice_papers_solved": 1.0,
        "sleep_hours": 5.0,
        "screen_time_hours": 7.0,
        "stress_level": 9.0,
    }
    res_low = client.post("/v1/predict/test-anxiety-resilience", json=anxious_payload)
    assert res_low.status_code == 200
    a1 = res_low.json()
    assert 0.0 <= a1["baseline_predicted_score"] <= 100.0
    assert a1["cortisol_drag_pts"] > 25.0
    assert a1["anxiety_vulnerability_flag"] is True
    assert a1["anxiety_resilience_score"] < 45.0
    assert a1["resilience_tier"] == "HIGH_ANXIETY_VULNERABILITY"
    assert a1["projected_composed_score"] >= a1["baseline_predicted_score"]

    composed_payload = {
        "hours_studied": 17.0,
        "attendance_percent": 94.0,
        "previous_score": 88.0,
        "quiz_average": 90.0,
        "assignment_completion_rate": 95.0,
        "practice_papers_solved": 9.0,
        "sleep_hours": 8.0,
        "screen_time_hours": 2.0,
        "stress_level": 2.5,
    }
    res_high = client.post("/v1/predict/test-anxiety-resilience", json=composed_payload)
    assert res_high.status_code == 200
    a2 = res_high.json()
    assert a2["anxiety_vulnerability_flag"] is False
    assert a2["anxiety_resilience_score"] >= 72.0
    assert a2["resilience_tier"] == "HIGH_EXAM_COMPOSURE"


def test_metacognitive_study_calibration_endpoint():
    uncalibrated_payload = {
        "hours_studied": 14.0,
        "attendance_percent": 78.0,
        "previous_score": 76.0,
        "quiz_average": 58.0,
        "assignment_completion_rate": 52.0,
        "practice_papers_solved": 1.0,
        "sleep_hours": 6.5,
        "screen_time_hours": 4.5,
        "stress_level": 6.0,
    }
    res_low = client.post("/v1/predict/metacognitive-study-calibration", json=uncalibrated_payload)
    assert res_low.status_code == 200
    c1 = res_low.json()
    assert 0.0 <= c1["baseline_predicted_score"] <= 100.0
    assert c1["illusion_of_competence_penalty"] > 0.0
    assert c1["overconfidence_risk_flag"] is True
    assert c1["metacognitive_calibration_score"] < 48.0
    assert c1["calibration_tier"] == "UNDER_CALIBRATED"
    assert c1["projected_calibrated_score"] >= c1["baseline_predicted_score"]

    calibrated_payload = {
        "hours_studied": 16.0,
        "attendance_percent": 94.0,
        "previous_score": 87.0,
        "quiz_average": 89.0,
        "assignment_completion_rate": 95.0,
        "practice_papers_solved": 9.0,
        "sleep_hours": 8.0,
        "screen_time_hours": 2.0,
        "stress_level": 3.0,
    }
    res_high = client.post("/v1/predict/metacognitive-study-calibration", json=calibrated_payload)
    assert res_high.status_code == 200
    c2 = res_high.json()
    assert c2["illusion_of_competence_penalty"] == 0.0
    assert c2["overconfidence_risk_flag"] is False
    assert c2["metacognitive_calibration_score"] >= 76.0
    assert c2["calibration_tier"] == "WELL_CALIBRATED"









