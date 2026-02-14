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
    CORS(app)

    # Use threading mode so Ray/RLlib training can run in real threads without
    # conflicting with eventlet's green threads.
    socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

    # Health check
    @app.route("/health")
    def health() -> str:
        return "ok"

    return app

