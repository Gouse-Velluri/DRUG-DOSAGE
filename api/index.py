"""Vercel Python serverless entrypoint for MediDoseAI."""
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app import create_app

flask_app = create_app()


class _VercelPathFix:
    """Normalize Vercel rewrite path '/api/index' back to '/' if needed."""

    def __init__(self, wsgi_app):
        self.wsgi_app = wsgi_app

    def __call__(self, environ, start_response):
        path = environ.get("PATH_INFO", "")
        if path in ("/api/index", "/api/index.py", ""):
            environ["PATH_INFO"] = "/"
        return self.wsgi_app(environ, start_response)


flask_app.wsgi_app = _VercelPathFix(flask_app.wsgi_app)
app = flask_app
