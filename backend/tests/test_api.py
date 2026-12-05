from io import BytesIO
import math
import sys
from pathlib import Path
from PIL import Image
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


class TestHealthAndModels:
    def test_health_endpoint(self, client: TestClient):
        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["total_models"] == 9
        assert data["total_patients"] == 986
        assert data["default_model_id"] == "dinov2_attn_v3"
        assert data["cohort_counts"] == {
            "test": 130,
            "val": 100,
            "train": 756,
            "all": 986,
        }

    def test_list_models_and_benchmark_alignment(self, client: TestClient):
        resp = client.get("/api/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["default_model_id"] == "dinov2_attn_v3"
        assert "autonomous radiological diagnosis" in data["disclaimer"].lower()
        models = data["models"]
        assert len(models) == 9

        by_id = {m["id"]: m for m in models}
        assert by_id["dinov2_attn_v3"]["is_default"] is True
        assert by_id["dinov2_attn_v3"]["details"]["supports_attention"] is True
        assert by_id["dinov2_max_v2"]["details"]["supports_attention"] is False
        assert by_id["dinov2_mean_v2"]["details"]["supports_attention"] is False
        assert by_id["resnet18_pos_attn_v2"]["details"]["embedding_dim"] == 512

        # Exact metric alignment with CODE/outputs/ablation_comparison_v2.csv
        v3 = by_id["dinov2_attn_v3"]["metrics_at_default"]
        assert v3["roc_auc"] == pytest.approx(0.9496, abs=1e-4)
        assert v3["accuracy"] == pytest.approx(89.23, abs=0.02)

        v2_ind = by_id["dinov2_pos_attn_v2_age_ind"]["metrics_at_default"]
        assert v2_ind["roc_auc"] == pytest.approx(0.9297, abs=1e-4)
        assert v2_ind["accuracy"] == pytest.approx(83.85, abs=0.02)
        assert v2_ind["sensitivity"] == pytest.approx(90.67, abs=0.02)
        assert v2_ind["specificity"] == pytest.approx(74.55, abs=0.02)

        v2_aware = by_id["dinov2_pos_attn_v2_age_aware"]["metrics_at_default"]
        assert v2_aware["roc_auc"] == pytest.approx(0.9183, abs=1e-4)
        assert v2_aware["accuracy"] == pytest.approx(82.31, abs=0.02)
        assert v2_aware["balanced_accuracy"] == pytest.approx(83.21, abs=0.02)
        assert v2_aware["sensitivity"] == pytest.approx(77.33, abs=0.02)
        assert v2_aware["specificity"] == pytest.approx(89.09, abs=0.02)
        assert v2_aware["f1_score"] == pytest.approx(0.8345, abs=1e-4)

    def test_model_performance_roc_and_threshold_shift(self, client: TestClient):
        resp_default = client.get("/api/models/dinov2_pos_attn_v2_age_aware/performance?threshold=0.50")
        assert resp_default.status_code == 200
        perf = resp_default.json()
        assert perf["cohort_size"] == 130

        cm = perf["confusion_matrix"]
        assert cm["total"] == 130
        assert cm["tp"] + cm["tn"] + cm["fp"] + cm["fn"] == 130
        assert cm["matrix"] == [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]

        roc = perf["roc_curve"]
        assert len(roc["fpr"]) == len(roc["tpr"]) == len(roc["thresholds"])
        assert len(roc["fpr"]) > 10
        assert all(math.isfinite(x) for x in roc["thresholds"])
        expected_fpr = cm["fp"] / (cm["fp"] + cm["tn"])
        expected_tpr = cm["tp"] / (cm["tp"] + cm["fn"])
        assert roc["operating_point"]["fpr"] == pytest.approx(expected_fpr, abs=1e-4)
        assert roc["operating_point"]["tpr"] == pytest.approx(expected_tpr, abs=1e-4)

        resp_low = client.get("/api/models/dinov2_attn_v3/performance?threshold=0.25")
        resp_high = client.get("/api/models/dinov2_attn_v3/performance?threshold=0.75")
        assert resp_low.status_code == 200
        assert resp_high.status_code == 200
        assert resp_low.json()["metrics"]["sensitivity"] >= resp_high.json()["metrics"]["sensitivity"]
        assert resp_high.json()["metrics"]["specificity"] >= resp_low.json()["metrics"]["specificity"]

    def test_model_performance_errors(self, client: TestClient):
        assert client.get("/api/models/nonexistent_model/performance").status_code == 404
        assert client.get("/api/models/dinov2_attn_v3/performance?threshold=0.0").status_code == 422
        assert client.get("/api/models/dinov2_attn_v3/performance?threshold=1.5").status_code == 422


class TestPatientsAndSlices:
    def test_patient_cohort_counts_and_pagination(self, client: TestClient):
        for cohort, expected_total in [("test", 130), ("val", 100), ("train", 756), ("all", 986)]:
            resp = client.get(f"/api/patients?cohort={cohort}&limit=20&offset=0")
            assert resp.status_code == 200
            data = resp.json()
            assert data["total"] == expected_total
            assert len(data["patients"]) == 20

        # Offset check
        p1 = client.get("/api/patients?cohort=test&limit=5&offset=0").json()["patients"]
        p2 = client.get("/api/patients?cohort=test&limit=5&offset=5").json()["patients"]
        assert p1[0]["patient_id"] != p2[0]["patient_id"]

    def test_patient_search_and_detail(self, client: TestClient):
        resp = client.get("/api/patients?cohort=test&search=996299-000085")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        pid = data["patients"][0]["patient_id"]
        assert pid == "996299-000085"

        detail_resp = client.get(f"/api/patients/{pid}")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["patient_id"] == pid
        assert detail["mri_sequence"] == "Coronal T2-FLAIR"
        assert isinstance(detail["clinical_age"], int)
        assert detail["original_slice_count"] >= detail["retained_slice_count"] > 0
        assert detail["ground_truth"]["classification"] in ("NORMAL", "ABNORMAL")

        assert client.get("/api/patients/000000-000000").status_code == 404

    def test_dicom_slice_png_modes_and_errors(self, client: TestClient):
        pid = "996299-000085"
        detail = client.get(f"/api/patients/{pid}").json()
        n_retained = detail["retained_slice_count"]

        orig_resp = client.get(f"/api/patients/{pid}/slices/0?mode=original")
        assert orig_resp.status_code == 200
        assert orig_resp.headers["content-type"] == "image/png"
        assert "max-age=" in orig_resp.headers.get("cache-control", "")
        orig_img = Image.open(BytesIO(orig_resp.content))
        assert orig_img.width > 0 and orig_img.height > 0

        prep_resp = client.get(f"/api/patients/{pid}/slices/{n_retained - 1}?mode=preprocessed")
        assert prep_resp.status_code == 200
        assert prep_resp.headers["content-type"] == "image/png"
        prep_img = Image.open(BytesIO(prep_resp.content))
        assert prep_img.size == (224, 224)

        assert client.get(f"/api/patients/{pid}/slices/-1").status_code == 404
        assert client.get(f"/api/patients/{pid}/slices/{n_retained}").status_code == 404
        assert client.get(f"/api/patients/{pid}/slices/0?mode=invalid").status_code == 422
        assert client.get("/api/patients/000000-000000/slices/0").status_code == 404


class TestInference:
    def test_inference_default_age_independent_v3(self, client: TestClient):
        pid = "996299-000085"
        resp = client.post(
            "/api/inference",
            json={"patient_id": pid, "model_id": "dinov2_attn_v3", "threshold": 0.50},
        )
        assert resp.status_code == 200
        data = resp.json()

        assert data["patient_id"] == pid
        assert data["model_id"] == "dinov2_attn_v3"
        assert data["is_age_aware"] is False
        assert data["age_used"] is None
        assert data["prediction"] in ("NORMAL", "ABNORMAL")
        assert 0.0 <= data["abnormality_probability"] <= 1.0
        assert data["confidence"] >= 0.50
        assert data["supports_attention"] is True
        assert len(data["slices"]) == data["retained_slice_count"]

        weights = [s["attention_weight"] for s in data["slices"]]
        assert all(w is not None for w in weights)
        assert sum(weights) == pytest.approx(1.0, abs=1e-3)

        top = data["top_contributing_slices"]
        assert len(top) == min(3, data["retained_slice_count"])
        assert [t["top_rank"] for t in top] == [1, 2, 3]
        assert top[0]["attention_weight"] >= top[1]["attention_weight"] >= top[2]["attention_weight"]

        if data["prediction"] == "ABNORMAL":
            assert data["triage_recommendation"]["level"] == "urgent"
            assert "prioritised" in data["triage_recommendation"]["label"].lower()
        else:
            assert data["triage_recommendation"]["level"] == "routine"
            assert "routine" in data["triage_recommendation"]["label"].lower()

    def test_inference_age_aware_default_and_override(self, client: TestClient):
        pid = "996299-000085"
        resp_default_age = client.post(
            "/api/inference",
            json={"patient_id": pid, "model_id": "dinov2_pos_attn_v2_age_aware"},
        )
        assert resp_default_age.status_code == 200
        d1 = resp_default_age.json()
        assert d1["is_age_aware"] is True
        assert isinstance(d1["age_used"], int)
        assert d1["age_used"] == d1["clinical_age"]

        resp_young = client.post(
            "/api/inference",
            json={"patient_id": pid, "model_id": "dinov2_pos_attn_v2_age_aware", "age": 20},
        )
        resp_old = client.post(
            "/api/inference",
            json={"patient_id": pid, "model_id": "dinov2_pos_attn_v2_age_aware", "age": 85},
        )
        assert resp_young.status_code == 200
        assert resp_old.status_code == 200
        assert resp_young.json()["age_used"] == 20
        assert resp_old.json()["age_used"] == 85
        assert resp_young.json()["abnormality_probability"] != resp_old.json()["abnormality_probability"]

    def test_inference_threshold_override_changes_decision(self, client: TestClient):
        pid = "996299-000085"
        low_t = client.post(
            "/api/inference",
            json={"patient_id": pid, "model_id": "dinov2_attn_v3", "threshold": 0.01},
        ).json()
        high_t = client.post(
            "/api/inference",
            json={"patient_id": pid, "model_id": "dinov2_attn_v3", "threshold": 0.99},
        ).json()
        # Same probability, threshold boundary flips NORMAL vs ABNORMAL unless prob is <0.01 or >=0.99
        assert low_t["abnormality_probability"] == pytest.approx(
            high_t["abnormality_probability"], abs=1e-6
        )
        if 0.01 <= low_t["abnormality_probability"] < 0.99:
            assert low_t["prediction"] == "ABNORMAL"
            assert low_t["triage_recommendation"]["level"] == "urgent"
            assert high_t["prediction"] == "NORMAL"
            assert high_t["triage_recommendation"]["level"] == "routine"

    def test_inference_max_and_resnet_models(self, client: TestClient):
        pid = "996299-000085"
        max_resp = client.post(
            "/api/inference",
            json={"patient_id": pid, "model_id": "dinov2_max_v2"},
        )
        assert max_resp.status_code == 200
        max_data = max_resp.json()
        assert max_data["supports_attention"] is False
        assert max_data["top_contributing_slices"] == []
        assert all(s["attention_weight"] is None for s in max_data["slices"])

        res_resp = client.post(
            "/api/inference",
            json={"patient_id": pid, "model_id": "resnet18_pos_attn_v2"},
        )
        assert res_resp.status_code == 200
        res_data = res_resp.json()
        assert res_data["model_details"]["embedding_dim"] == 512
        assert res_data["supports_attention"] is True
        assert len(res_data["top_contributing_slices"]) == 3

    def test_inference_error_cases(self, client: TestClient):
        assert client.post("/api/inference", json={"patient_id": "000000-000000"}).status_code == 404
        assert client.post(
            "/api/inference",
            json={"patient_id": "996299-000085", "model_id": "bad_model"},
        ).status_code == 404
        assert client.post(
            "/api/inference",
            json={"patient_id": "996299-000085", "threshold": 1.2},
        ).status_code == 422
        assert client.post(
            "/api/inference",
            json={"patient_id": "996299-000085", "age": 0},
        ).status_code == 422
