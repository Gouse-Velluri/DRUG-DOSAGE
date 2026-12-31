"""Service package initialization with Windows long-path support."""
import importlib.util
import sys
from pathlib import Path


def _load_long_path_module(mod_name: str, filename: str):
    full_name = f"{__name__}.{mod_name}"
    if full_name in sys.modules:
        return sys.modules[full_name]
    p = Path(__file__).resolve().parent / filename
    path_str = str(p)
    if sys.platform == "win32" and not path_str.startswith("\\\\?\\") and len(path_str) >= 255:
        path_str = "\\\\?\\" + path_str
    spec = importlib.util.spec_from_file_location(full_name, path_str)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = mod
    spec.loader.exec_module(mod)
    return mod


preprocessing = _load_long_path_module("preprocessing", "preprocessing.py")
shap_explainer = _load_long_path_module("shap_explainer", "shap_explainer.py")
disease_model = _load_long_path_module("disease_model", "disease_model.py")
adr_screening = _load_long_path_module("adr_screening", "adr_screening.py")
report_extractor = _load_long_path_module("report_extractor", "report_extractor.py")
