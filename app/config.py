import os
import sys
from datetime import timedelta
from pathlib import Path


def _short_path(p: Path) -> Path:
    """Return Windows 8.3 short path when a path is long enough to risk MAX_PATH."""
    s = str(p)
    if sys.platform == "win32" and len(s) >= 150:
        import ctypes
        buf = ctypes.create_unicode_buffer(512)
        if ctypes.windll.kernel32.GetShortPathNameW(s, buf, 512):
            return Path(buf.value)
    return p


BASE_DIR = _short_path(Path(__file__).resolve().parent.parent)
IS_VERCEL = bool(os.getenv("VERCEL"))
RUNTIME_DIR = Path("/tmp/medidose") if IS_VERCEL else BASE_DIR


class BaseConfig:
    SECRET_KEY = os.getenv("SECRET_KEY", "medidose-dev-secret-change-in-prod")
    JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "medidose-jwt-dev-secret-change-in-prod")
    JWT_ACCESS_TOKEN_EXPIRES = timedelta(hours=12)
    JWT_TOKEN_LOCATION = ["headers", "cookies"]
    JWT_COOKIE_CSRF_PROTECT = False

    SQLALCHEMY_DATABASE_URI = os.getenv(
        "DATABASE_URL", f"sqlite:///{(RUNTIME_DIR / 'medidose.db').as_posix()}"
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = (
        {"connect_args": {"timeout": 30, "check_same_thread": False}}
        if SQLALCHEMY_DATABASE_URI.startswith("sqlite")
        else {}
    )

    DATASET_DIR = str(RUNTIME_DIR / "ml" / "datasets")
    ARTIFACT_DIR = str(RUNTIME_DIR / "ml" / "artifacts")
    GENERATED_DATA_DIR = str(BASE_DIR / "data" / "generated")

    COHORTS = ["hypertension", "diabetes", "oncology", "renal_impairment"]
    ADR20K_TOTAL = 20030
    GAN_LATENT_DIM = 64
    SHAP_BACKGROUND_SIZE = 100
    SHAP_METHOD = "auto"
    ECE_N_BINS = 15
    LLM_BACKEND = os.getenv("LLM_BACKEND", "template")
    LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
    SAFETY_SHAP_THRESHOLD = 0.05
    SAFETY_ADR_THRESHOLD = 0.70
    RAG_TOP_K = 5
    RAG_BM25_WEIGHT = 0.4

    # Demo mode: disabled in production unless explicitly enabled via env
    ENV_NAME = os.getenv("FLASK_ENV", "development").lower()
    ENABLE_DEMO_MODE = (
        os.getenv("ENABLE_DEMO_MODE", "true" if ENV_NAME != "production" else "false").lower()
        in ("1", "true", "yes", "on")
    )
