
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_RATIOS = (0.70, 0.15, 0.15)


def split_class(files: list[Path], rng: random.Random) -> dict[str, list[Path]]:
    files = sorted(files)
    rng.shuffle(files)
    train_end = int(len(files) * SPLIT_RATIOS[0])
    val_end = train_end + int(len(files) * SPLIT_RATIOS[1])
    return {
        "train": files[:train_end],
        "val": files[train_end:val_end],
        "test": files[val_end:],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/plantvillage dataset/color"),
        help="Directory containing one subdirectory per class.",
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=Path("data/splits/plantvillage_color"),
        help="New output directory (must not already exist).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source = args.source.resolve()
    destination = args.destination.resolve()
    if not source.is_dir():
        parser.error(f"source directory does not exist: {source}")
    if destination.exists():
        parser.error(f"destination already exists; remove it or choose another: {destination}")

    classes = sorted(path for path in source.iterdir() if path.is_dir())
    if not classes:
        parser.error(f"no class directories found in: {source}")

    rng = random.Random(args.seed)
    totals = {"train": 0, "val": 0, "test": 0}
    for class_dir in classes:
        images = [
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if not images:
            print(f"Skipping empty class: {class_dir.name}")
            continue
        for split, split_files in split_class(images, rng).items():
            target_dir = destination / split / class_dir.name
            target_dir.mkdir(parents=True, exist_ok=True)
            for image in split_files:
                shutil.copy2(image, target_dir / image.name)
            totals[split] += len(split_files)
        print(f"{class_dir.name}: {len(images)} images")

    print(f"\nCreated split at: {destination}")
    print(", ".join(f"{split}={count}" for split, count in totals.items()))


if __name__ == "__main__":
    main()
