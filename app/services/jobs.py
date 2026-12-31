"""Background job runner using daemon threads with Flask application context."""
import threading
from flask import current_app


def submit(fn, *args, **kwargs):
    app = current_app._get_current_object()

    def _runner():
        with app.app_context():
            fn(*args, **kwargs)

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    return t
