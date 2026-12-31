import os
from pathlib import Path
import click
from flask import Flask, request, jsonify, render_template
from sqlalchemy import event
from app.config import BaseConfig, _short_path
from app.extensions import db, migrate, jwt, limiter, cors


def create_app(config_class=BaseConfig):
    app_dir = _short_path(Path(__file__).resolve().parent)
    app = Flask(
        __name__,
        template_folder=str(app_dir / "templates"),
        static_folder=str(app_dir / "static"),
    )
    app.config.from_object(config_class)

    for folder in (app.config["DATASET_DIR"], app.config["ARTIFACT_DIR"]):
        Path(folder).mkdir(parents=True, exist_ok=True)

    db.init_app(app)
    migrate.init_app(app, db)
    jwt.init_app(app)
    limiter.init_app(app)
    cors.init_app(app)

    from app.models import RevokedToken

    @jwt.token_in_blocklist_loader
    def check_if_token_revoked(jwt_header, jwt_payload):
        jti = jwt_payload.get("jti")
        return RevokedToken.query.filter_by(jti=jti).first() is not None

    @jwt.unauthorized_loader
    def missing_token(reason):
        return jsonify({"success": False, "message": "Authentication required"}), 401

    @app.errorhandler(403)
    def forbidden(e):
        if request.path.startswith("/api/"):
            return jsonify({"success": False, "message": "Forbidden: insufficient role permissions"}), 403
        return render_template("public/403.html"), 403

    @app.errorhandler(500)
    def internal_error(e):
        if request.path.startswith("/api/"):
            return jsonify({"success": False, "message": f"Server error: {e}"}), 500
        return "Internal Server Error", 500

    from app.api.auth import bp as auth_bp
    from app.api.admin import bp as admin_bp
    from app.api.user import bp as user_bp
    from app.api.predict import bp as predict_bp
    from app.api.meta import bp as meta_bp
    from app.api.pages import bp as pages_bp
    from app.api.clinical import bp as clinical_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(user_bp)
    app.register_blueprint(predict_bp)
    app.register_blueprint(meta_bp)
    app.register_blueprint(pages_bp)
    app.register_blueprint(clinical_bp)

    @app.cli.command("init-db")
    def init_db_cmd():
        db.create_all()
        click.echo("Database tables initialized.")

    @app.cli.command("seed-demo")
    def seed_demo_cmd():
        if not app.config.get("ENABLE_DEMO_MODE", False):
            click.echo("Refusing to seed demo accounts: ENABLE_DEMO_MODE is disabled in production.")
            return
        db.create_all()
        from app.services.seeder import run_full_seed
        res = run_full_seed()
        click.echo(f"Seeded demo accounts & clinical data: {res['accounts']}")

    @app.cli.command("recreate-demo-accounts")
    def recreate_demo_cmd():
        if not app.config.get("ENABLE_DEMO_MODE", False):
            click.echo("Refusing to recreate demo accounts: ENABLE_DEMO_MODE is disabled.")
            return
        db.create_all()
        from app.services.seeder import seed_demo_accounts
        res = seed_demo_accounts()
        click.echo(f"Recreated demo accounts safely: {res['accounts']}")

    with app.app_context():
        if app.config["SQLALCHEMY_DATABASE_URI"].startswith("sqlite"):
            @event.listens_for(db.engine, "connect")
            def _set_sqlite_pragma(dbapi_connection, connection_record):
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA busy_timeout=30000")
                cursor.execute("PRAGMA synchronous=NORMAL")
                cursor.close()
        db.create_all()
        if app.config.get("ENABLE_DEMO_MODE", False) and not app.config.get("TESTING", False):
            from app.models import User
            from app.services.seeder import run_full_seed, ensure_baseline_models
            if User.query.count() == 0:
                run_full_seed()
            else:
                admin = User.query.filter_by(role="admin").first()
                if admin:
                    ensure_baseline_models(admin.id)

    return app
