import io
import pytest
from app import create_app
from app.config import BaseConfig
from app.services.seeder import run_full_seed
from app.services import dosage_model, adr_model, disease_model


class PhaseTestConfig(BaseConfig):
    TESTING = True
    ENABLE_DEMO_MODE = True
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"


@pytest.fixture()
def client():
    app = create_app(PhaseTestConfig)
    with app.app_context():
        run_full_seed()
    with app.test_client() as c:
        yield c


def test_six_ml_algorithms_registered():
    for algo in ("ridge", "rf", "gb", "dt", "knn"):
        assert algo in dosage_model.DOSAGE_ZOO
    for algo in ("logreg", "rf", "gb", "dt", "knn"):
        assert algo in adr_model.ADR_ZOO
    for algo in ("logreg", "rf", "gb", "dt", "knn"):
        assert algo in disease_model.DISEASE_ZOO


def test_master_phases_end_to_end(client):
    # Login as admin and user
    a_tok = client.post("/api/auth/demo-login", json={"role": "admin"}).get_json()["data"]["access_token"]
    u_tok = client.post("/api/auth/demo-login", json={"role": "user"}).get_json()["data"]["access_token"]
    a_hdr = {"Authorization": f"Bearer {a_tok}"}
    u_hdr = {"Authorization": f"Bearer {u_tok}"}

    # 1. Preprocess dataset and train DT + KNN + Disease Classifier
    ds_id = client.get("/api/admin/datasets", headers=a_hdr).get_json()["data"]["items"][-1]["id"]
    assert client.post(f"/api/admin/datasets/{ds_id}/preprocess", headers=a_hdr, json={"cohort_key": "all"}).status_code == 200

    r_dt = client.post("/api/admin/models/train", headers=a_hdr, json={
        "dataset_id": ds_id, "model_type": "dosage_regressor", "algorithm": "dt", "sync": True
    })
    assert r_dt.status_code == 200
    assert "rmse" in r_dt.get_json()["data"]["metrics"]

    r_knn = client.post("/api/admin/models/train", headers=a_hdr, json={
        "dataset_id": ds_id, "model_type": "adr_classifier", "algorithm": "knn", "sync": True
    })
    assert r_knn.status_code == 200

    r_dis = client.post("/api/admin/models/train", headers=a_hdr, json={
        "dataset_id": ds_id, "model_type": "disease_classifier", "algorithm": "rf", "sync": True
    })
    assert r_dis.status_code == 200
    dis_id = r_dis.get_json()["data"]["id"]

    # Activate all three
    assert client.post(f"/api/admin/models/{r_dt.get_json()['data']['id']}/activate", headers=a_hdr).status_code == 200
    assert client.post(f"/api/admin/models/{r_knn.get_json()['data']['id']}/activate", headers=a_hdr).status_code == 200
    assert client.post(f"/api/admin/models/{dis_id}/activate", headers=a_hdr).status_code == 200

    # 2. Patient profile + Digital Twin sync
    r_prof = client.put("/api/user/patient-profile", headers=u_hdr, json={
        "age": 66, "sex": "M", "height_cm": 175, "weight_kg": 84,
        "egfr": 42, "systolic": 154, "diastolic": 92,
        "allergies": ["penicillin"], "current_medications": ["ibuprofen"]
    })
    assert r_prof.status_code == 200
    assert r_prof.get_json()["data"]["profile"]["bmi"] == 27.43
    assert client.get("/api/user/digital-twin", headers=u_hdr).status_code == 200

    # 3. Medical report upload + verification
    csv_bytes = io.BytesIO(b"egfr,creatinine,hba1c\n38.5,1.9,6.8\n")
    r_rep = client.post("/api/user/reports", headers=u_hdr, data={
        "file": (csv_bytes, "labs.csv"), "report_date": "2026-12-30", "category": "renal"
    })
    assert r_rep.status_code == 201
    rep_id = r_rep.get_json()["data"]["id"]
    assert r_rep.get_json()["data"]["extracted_values"]["values"]["egfr"] == 38.5
    r_ver = client.post(f"/api/user/reports/{rep_id}/verify", headers=u_hdr, json={"sync_to_profile": True})
    assert r_ver.status_code == 200
    assert r_ver.get_json()["data"]["verified"] is True

    # 4. Predict with disease classifier + safety screening + what-if simulation
    r_pred = client.post("/api/predict", headers=u_hdr, json={
        "cohort_key": "hypertension",
        "patient": {
            "age": 66, "sex": "M", "height_cm": 175, "weight_kg": 84,
            "egfr": 38.5, "systolic": 154, "current_medications": ["ibuprofen"],
            "allergies": ["ace inhibitor"]
        }
    })
    assert r_pred.status_code == 200
    pdata = r_pred.get_json()["data"]
    assert pdata["disease_prediction"]["predicted_disease"] in ("hypertension", "diabetes", "oncology", "renal_impairment")
    assert len(pdata["screening"]["allergy_alerts"]) > 0
    assert len(pdata["screening"]["interaction_alerts"]) > 0
    rec_id = pdata["recommendations"][0]["id"]

    r_sim = client.post("/api/predict/what-if", headers=u_hdr, json={
        "cohort_key": "hypertension",
        "patient": {"age": 66, "sex": "M", "bmi": 27.4, "egfr": 38.5, "systolic": 154},
        "changes": {"egfr": 75.0, "systolic": 125}
    })
    assert r_sim.status_code == 200
    assert "simulated" in r_sim.get_json()["data"]

    # 5. Feedback submission + Admin review
    r_fb = client.post("/api/user/feedback", headers=u_hdr, json={
        "recommendation_id": rec_id, "rating": 5, "clarity_rating": 5, "comment": "Very clear SHAP output."
    })
    assert r_fb.status_code == 201
    fb_id = r_fb.get_json()["data"]["id"]
    assert client.get("/api/admin/feedback", headers=a_hdr).status_code == 200
    assert client.put(f"/api/admin/feedback/{fb_id}", headers=a_hdr, json={
        "status": "reviewed", "admin_notes": "Verified"
    }).status_code == 200

    # 6. Verify 10-chart visualization endpoints for both User and Admin
    u_vis = client.get("/api/user/visualizations", headers=u_hdr)
    a_vis = client.get("/api/admin/visualizations", headers=a_hdr)
    assert u_vis.status_code == 200 and len(u_vis.get_json()["data"]) == 10
    assert a_vis.status_code == 200 and len(a_vis.get_json()["data"]) == 10
