"""Create a train-only feedback overlay without changing validation or test data."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def link_tree(source: Path, destination: Path) -> int:
    count = 0
    for path in source.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        relative = path.relative_to(source)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(path.resolve())
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/splits/plantvillage_all_modalities_audited"))
    parser.add_argument("--feedback", type=Path, default=Path("data/user_feedback/confirmed"))
    parser.add_argument("--output", type=Path, default=Path("data/splits/plantvillage_color_with_feedback"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}. Choose another path or remove it deliberately.")
    color = args.data / "color"
    classes = sorted(path.name for path in (color / "train").iterdir() if path.is_dir())
    for split in ("train", "val", "test"):
        copied = link_tree(color / split, args.output / "color" / split)
        print(f"Linked {copied:,} {split} images")
    added = 0
    for label in classes:
        source = args.feedback / label
        if not source.exists():
            continue
        for image in sorted(source.iterdir()):
            if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            target = args.output / "color" / "train" / label / f"feedback_{image.name}"
            target.symlink_to(image.resolve())
            added += 1
    print(f"Added {added:,} confirmed feedback images to training only.")
    print("Validation and test sets are unchanged. Train a new model output directory; do not overwrite final results.")


if __name__ == "__main__":
    main()
