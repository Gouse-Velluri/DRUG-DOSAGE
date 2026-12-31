import pytest
from app import create_app
from app.config import BaseConfig
from app.extensions import db
from app.models import User, Dataset, TrainedModel, Recommendation
from app.services.seeder import run_full_seed, DEMO_ADMIN_EMAIL, DEMO_USER_EMAIL


class TestConfig(BaseConfig):
    TESTING = True
    ENABLE_DEMO_MODE = True
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"


class ProdConfig(BaseConfig):
    TESTING = True
    ENABLE_DEMO_MODE = False
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"


@pytest.fixture()
def client():
    app = create_app(TestConfig)
    with app.app_context():
        run_full_seed()
    with app.test_client() as c:
        yield c


def test_production_disables_demo_login():
    app = create_app(ProdConfig)
    with app.test_client() as c:
        r = c.post("/api/auth/demo-login", json={"role": "admin"})
        assert r.status_code == 403


def test_role_separation_and_demo_workflows(client):
    # 1. Landing page
    assert client.get("/").status_code == 200
    assert client.get("/login").status_code == 200

    # 2. User demo login & strict admin URL isolation
    r_user = client.post("/api/auth/demo-login", json={"role": "user"})
    assert r_user.status_code == 200
    u_token = r_user.get_json()["data"]["access_token"]
    u_hdr = {"Authorization": f"Bearer {u_token}"}

    # User cannot access admin API or admin HTML
    assert client.get("/api/admin/dashboard", headers=u_hdr).status_code == 403
    assert client.get("/admin", headers=u_hdr).status_code == 403

    # User dashboard has seeded demo predictions
    r_udash = client.get("/api/user/dashboard", headers=u_hdr)
    assert r_udash.status_code == 200
    assert r_udash.get_json()["data"]["total_recommendations"] >= 3

    # 3. Admin demo login & full ML workflow
    r_admin = client.post("/api/auth/demo-login", json={"role": "admin"})
    assert r_admin.status_code == 200
    a_token = r_admin.get_json()["data"]["access_token"]
    a_hdr = {"Authorization": f"Bearer {a_token}"}

    assert client.get("/api/admin/dashboard", headers=a_hdr).status_code == 200
    ds_list = client.get("/api/admin/datasets", headers=a_hdr).get_json()["data"]["items"]
    assert len(ds_list) >= 3
    ds1_id = ds_list[-1]["id"]
    ds2_id = ds_list[0]["id"]

    # Preview & preprocess dataset 1
    assert client.get(f"/api/admin/datasets/{ds1_id}", headers=a_hdr).status_code == 200
    assert client.post(f"/api/admin/datasets/{ds1_id}/preprocess", headers=a_hdr, json={"cohort_key": "all"}).status_code == 200

    # Train dosage regressor + ADR classifier synchronously
    r_m1 = client.post("/api/admin/models/train", headers=a_hdr, json={
        "dataset_id": ds1_id, "model_type": "dosage_regressor", "algorithm": "ridge", "sync": True
    })
    assert r_m1.status_code == 200
    m1_id = r_m1.get_json()["data"]["id"]

    r_m2 = client.post("/api/admin/models/train", headers=a_hdr, json={
        "dataset_id": ds1_id, "model_type": "adr_classifier", "algorithm": "rf", "sync": True
    })
    assert r_m2.status_code == 200
    m2_id = r_m2.get_json()["data"]["id"]

    # Results, graphs, compare, test on separate dataset, activate
    assert client.get(f"/api/admin/models/{m2_id}/results", headers=a_hdr).status_code == 200
    assert client.get(f"/api/admin/models/{m2_id}/graphs", headers=a_hdr).status_code == 200
    assert client.get("/api/admin/models/compare", headers=a_hdr).status_code == 200
    assert client.post(f"/api/admin/models/{m2_id}/test-dataset", headers=a_hdr, json={"dataset_id": ds2_id}).status_code == 200
    assert client.post(f"/api/admin/models/{m1_id}/activate", headers=a_hdr).status_code == 200
    assert client.post(f"/api/admin/models/{m2_id}/activate", headers=a_hdr).status_code == 200

    # Admin views users and user predictions
    assert client.get("/api/admin/users", headers=a_hdr).status_code == 200
    assert client.get("/api/admin/recommendations", headers=a_hdr).status_code == 200

    # 4. User generates real prediction with active trained models
    r_pred = client.post("/api/predict", headers=u_hdr, json={
        "cohort_key": "hypertension",
        "patient": {"age": 64, "sex": "M", "bmi": 28.0, "egfr": 58.0, "systolic": 152, "cyp2d6_genotype": "*1/*4"}
    })
    assert r_pred.status_code == 200
    rec = r_pred.get_json()["data"]["recommendations"][0]
    assert rec["recommended_dose"] > 0
    assert len(rec["shap_values"]["top_features"]) > 0

    # User downloads CSV & PDF and checks PE charts
    assert client.get(f"/api/recommendations/{rec['id']}/download?format=csv", headers=u_hdr).status_code == 200
    assert client.get(f"/api/recommendations/{rec['id']}/download?format=pdf", headers=u_hdr).status_code == 200
    assert client.get("/api/user/pe-charts", headers=u_hdr).status_code == 200

    # 5. Logout revokes token
    assert client.post("/api/auth/logout", headers=u_hdr).status_code == 200
    assert client.get("/api/user/dashboard", headers=u_hdr).status_code == 401
