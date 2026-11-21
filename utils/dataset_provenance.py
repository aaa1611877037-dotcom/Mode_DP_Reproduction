"""Fingerprint a dataset split and reject mismatched model provenance."""
import hashlib
from pathlib import Path

from torchvision.datasets.folder import IMG_EXTENSIONS

from utils.train_utils import DATA_DIR


def dataset_identity(data_dir):
    root = Path(data_dir).resolve()
    digest = hashlib.sha256()
    counts = {}
    class_names = None
    for split in ("train", "val", "test"):
        folder = root / split
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        classes = sorted(p.name for p in folder.iterdir() if p.is_dir())
        if not classes or (class_names is not None and classes != class_names):
            raise ValueError(f"Inconsistent or empty class directories in {folder}")
        class_names = classes
        paths = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS)
        if not paths:
            raise ValueError(f"No images in {folder}")
        counts[split] = len(paths)
        for path in paths:
            rel = path.relative_to(root).as_posix()
            file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            digest.update(f"{rel}\0{file_hash}\n".encode("utf-8"))
    return {"path": str(root), "sha256": digest.hexdigest(), "counts": counts, "classes": class_names,
            "fingerprint": "sha256 of sorted split-relative image paths and file SHA-256 digests"}


def require_compatible(recorded, current, context):
    if recorded is None:
        if Path(current["path"]).resolve() != DATA_DIR.resolve():
            raise ValueError(f"{context} has no dataset provenance; only the legacy default split is allowed")
    elif recorded.get("sha256") != current["sha256"]:
        raise ValueError(f"{context} dataset fingerprint does not match the requested split")
