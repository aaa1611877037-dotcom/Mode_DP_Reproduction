"""Audit exact byte and decoded RGB pixel duplicates across dataset splits."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/NEU-CLS-split"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    by_file, by_pixels = defaultdict(list), defaultdict(list)
    counts = Counter()
    for split in ("train", "val", "test"):
        split_dir = args.dataset / split
        if not split_dir.is_dir():
            raise FileNotFoundError(split_dir)
        for path in sorted(p for p in split_dir.rglob("*") if p.is_file()):
            relative = path.relative_to(args.dataset).as_posix()
            counts[split] += 1
            by_file[hashlib.sha256(path.read_bytes()).hexdigest()].append(relative)
            with Image.open(path) as image:
                image = image.convert("RGB")
                key = f"{image.width}x{image.height}:" + hashlib.sha256(image.tobytes()).hexdigest()
                by_pixels[key].append(relative)

    def cross_split(groups):
        return [{"digest": digest, "paths": paths} for digest, paths in groups.items()
                if len({p.split('/')[0] for p in paths}) > 1]

    result = {"dataset": str(args.dataset), "counts": dict(counts),
              "file_sha256_cross_split": cross_split(by_file),
              "decoded_rgb_sha256_cross_split": cross_split(by_pixels),
              "limits": "Exact duplicates only; does not detect near duplicates or establish source-coil independence."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
