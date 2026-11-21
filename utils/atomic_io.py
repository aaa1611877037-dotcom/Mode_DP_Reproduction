"""Atomic replacement for small progress records and checkpoints."""
import os
from pathlib import Path
import tempfile


def atomic_write(path, writer):
    path = Path(path)
    with tempfile.NamedTemporaryFile(prefix=path.name + ".", suffix=".tmp", dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        writer(temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
