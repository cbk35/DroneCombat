"""Write matplotlib figures via temp file + replace so viewers pick up new bytes."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def savefig_atomic(fig: Any, path: Path | str, **savefig_kw: Any) -> Path:
    """
    Save like fig.savefig() but use an atomic rename so IDE/browser previews
    tend to refresh instead of sticking on an in-memory cache of the old PNG.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep final suffix (.png, .pdf, ...) so matplotlib infers format; do not end in `.tmp`.
    tmp = path.parent / f".{path.stem}.{os.getpid()}{path.suffix}"
    try:
        fig.savefig(tmp, **savefig_kw)
        tmp.replace(path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return path
