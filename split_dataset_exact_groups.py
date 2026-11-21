"""Create a separate stratified split that keeps identical RGB images together.

This does not establish independence of near duplicates or source coils.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys

from PIL import Image


CLASSES = ("crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches")
QUOTAS = {"train": 180, "val": 60, "test": 60}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def pixel_key(path):
    with Image.open(path) as image:
        image = image.convert("RGB")
        return f"{image.width}x{image.height}:" + hashlib.sha256(image.tobytes()).hexdigest()


def make_plan(source, seed):
    groups = defaultdict(list)
    for name in CLASSES:
        class_dir = source / name
        if not class_dir.is_dir():
            raise FileNotFoundError(class_dir)
        files = sorted(p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
        if len(files) != sum(QUOTAS.values()):
            raise ValueError(f"Expected 300 images in {class_dir}, found {len(files)}")
        for path in files:
            groups[pixel_key(path)].append((name, path))
    for members in groups.values():
        if len({name for name, _ in members}) != 1:
            raise ValueError(f"Identical images have conflicting class labels: {members}")
    rng = random.Random(seed)
    assignments = []
    for name in CLASSES:
        class_groups = [(key, members) for key, members in groups.items() if members[0][0] == name]
        rng.shuffle(class_groups)
        class_groups.sort(key=lambda entry: -len(entry[1]))
        remaining = QUOTAS.copy()
        for key, members in class_groups:
            eligible = [split for split, capacity in remaining.items() if capacity >= len(members)]
            if not eligible:
                raise ValueError(f"Cannot fit group of {len(members)} images in {remaining}")
            # Weighted random choice among feasible remaining capacities.
            draw = rng.randrange(sum(remaining[split] for split in eligible))
            for split in eligible:
                draw -= remaining[split]
                if draw < 0:
                    break
            remaining[split] -= len(members)
            assignments.extend({"class": name, "split": split,
                                "source": path.relative_to(source).as_posix(),
                                "pixel_sha256": key,
                                "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                               for _, path in members)
        if any(remaining.values()):
            raise ValueError(f"Unfilled class quotas for {name}: {remaining}")
    return sorted(assignments, key=lambda x: (x["split"], x["source"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("datasets/NEU-CLS-organized"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261121)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("Output must be separate from source")
    if output.exists() or args.manifest.exists():
        raise FileExistsError("Output directory or manifest already exists")
    plan = make_plan(source, args.seed)
    output.mkdir(parents=True, exist_ok=False)
    for row in plan:
        destination = output / row["split"] / row["source"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / row["source"], destination)
        if hashlib.sha256(destination.read_bytes()).hexdigest() != row["file_sha256"]:
            raise IOError(f"Copy verification failed: {destination}")
    counts = Counter((x["split"], x["class"]) for x in plan)
    manifest = {"seed": args.seed, "python": sys.version, "source": str(source),
                "output": str(output), "quotas_per_class": QUOTAS,
                "algorithm": "group by decoded RGB size and SHA-256; sort large groups first; seeded capacity-weighted per-class assignment",
                "limits": "No source-coil metadata or near-duplicate grouping; not a new external test dataset.",
                "counts": {s: {c: counts[s, c] for c in CLASSES} for s in QUOTAS},
                "assignments": plan}
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "manifest": str(args.manifest), "counts": manifest["counts"]}, indent=2))


if __name__ == "__main__":
    main()
