import os
import sys

# Torch path: add /tmp/user-pip-packages if torch isn't installed (e.g. Python 3.11
# when torch is only in 3.10). Must set PYTHONPATH before ray.init() so workers inherit it.
def _ensure_torch_path():
    try:
        import torch  # noqa: F401
        return
    except ImportError:
        pass
    _TORCH_PATH = "/tmp/user-pip-packages"
    if os.path.exists(_TORCH_PATH):
        os.environ["PYTHONPATH"] = _TORCH_PATH + (os.pathsep + os.environ.get("PYTHONPATH", ""))
        sys.path.insert(0, _TORCH_PATH)

_ensure_torch_path()

import warnings
import logging

# Suppress most deprecation-style noise from Ray/gym/etc.
warnings.filterwarnings("ignore", category=DeprecationWarning)
try:
    from ray._private.utils import RayDeprecationWarning  # type: ignore

    warnings.filterwarnings("ignore", category=RayDeprecationWarning)
except Exception:
    pass
warnings.filterwarnings("ignore", category=FutureWarning)
# Also turn down Ray/Tune/RLlib loggers so deprecation messages don't hit stdout.
logging.getLogger("ray").setLevel(logging.ERROR)
logging.getLogger("ray.tune").setLevel(logging.ERROR)
logging.getLogger("ray.rllib").setLevel(logging.ERROR)
# Suppress Werkzeug HTTP request logs (e.g. "127.0.0.1 - - [date] POST /test/create HTTP/1.1" 200)
logging.getLogger("werkzeug").setLevel(logging.ERROR)
# Initialize Ray in main thread BEFORE Flask starts. Ray can deadlock or stall
# when initialized from a background thread while Flask is running.
import ray
if not ray.is_initialized():
    ray.init(
        ignore_reinit_error=True,
        include_dashboard=False,
        log_to_driver=False,
    )

from app.server import main

if __name__ == "__main__":
    import socket
    hostname = socket.gethostname()
    print(f"[SWARMCON] Starting on host: {hostname}", flush=True)
    if os.environ.get("SWARMCON_TRAIN_HOST"):
        print(f"[SWARMCON] Training will run on: {os.environ['SWARMCON_TRAIN_HOST']} (via SSH)", flush=True)
    main()