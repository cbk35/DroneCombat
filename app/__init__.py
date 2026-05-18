from flask import Flask
from flask_cors import CORS
from flask_socketio import SocketIO

socketio: SocketIO | None = None


def create_app() -> Flask:
    """
    Minimal Flask application factory.
    SocketIO is initialized here so it can be imported elsewhere.
    """
    global socketio

    app = Flask(__name__, static_folder="static", static_url_path="/static")
    # Keep browser from running stale cached UI while iterating quickly.
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
    CORS(app)

    # Use threading mode for SocketIO so background tasks run in real threads.
    socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

    # Health check
    @app.route("/health")
    def health() -> str:
        return "ok"

    return app

