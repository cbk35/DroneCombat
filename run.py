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
    main()

