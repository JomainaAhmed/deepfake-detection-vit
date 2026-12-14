import argparse
from pathlib import Path
from typing import Dict, Set, Tuple


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def extract_video_ids(split_dir: Path, delimiter: str = "_") -> Set[str]:
    """Extract unique video/subject IDs from `<videoid>_<frame>.ext` filenames."""
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: '{split_dir}'")

    ids: Set[str] = set()
    for path in split_dir.rglob("*.*"):
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            ids.add(path.stem.rsplit(delimiter, 1)[0])
    return ids


def check_split_leakage(
    finetuning_dir: str = "data/finetuning",
    delimiter: str = "_",
    splits: Tuple[str, ...] = ("Train", "Validation", "Test"),
) -> Dict[str, Set[str]]:
    """Verify no video ID appears in more than one dataset split."""
    root = Path(finetuning_dir)
    ids = {split: extract_video_ids(root / split, delimiter=delimiter) for split in splits}

    overlaps = []
    for i, split_a in enumerate(splits):
        for split_b in splits[i + 1 :]:
            shared = ids[split_a] & ids[split_b]
            if shared:
                sample = sorted(shared)[:5]
                overlaps.append(
                    f"{split_a} & {split_b}: {len(shared)} overlapping IDs (e.g. {sample})"
                )

    if overlaps:
        raise AssertionError("Split leakage detected: " + "; ".join(overlaps))

    return ids


def main():
    parser = argparse.ArgumentParser(
        description="Verify no video-ID overlap across Train/Validation/Test splits."
    )
    parser.add_argument("--data_dir", type=str, default="data/finetuning", help="Fine-tuning split root")
    parser.add_argument("--delimiter", type=str, default="_", help="Delimiter separating video ID and frame index")
    args = parser.parse_args()

    ids = check_split_leakage(finetuning_dir=args.data_dir, delimiter=args.delimiter)
    for split, split_ids in ids.items():
        print(f"{split}: {len(split_ids)} unique video IDs")
    print("OK: No video-ID overlap detected across Train, Validation, and Test splits.")


if __name__ == "__main__":
    main()
