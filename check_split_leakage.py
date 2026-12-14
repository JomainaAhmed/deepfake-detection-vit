import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Set, Tuple


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_original_video_map(metadata_paths: Iterable[str]) -> Dict[str, str]:
    """Build video_id -> source_video_id mapping from DFDC metadata.json files."""
    mapping: Dict[str, str] = {}
    for raw_path in metadata_paths:
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(f"Metadata file not found: '{path}'")
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        for video_name, meta in data.items():
            vid = Path(video_name).stem
            original = meta.get("original") if isinstance(meta, dict) else None
            mapping[vid] = Path(original).stem if original else vid
    return mapping


def extract_video_ids(
    split_dir: Path,
    delimiter: str = "_",
    original_map: Optional[Dict[str, str]] = None,
) -> Set[str]:
    """Extract unique source-grouped video IDs from `<videoid>_<frame>.ext` filenames."""
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: '{split_dir}'")

    files = [
        path for path in split_dir.rglob("*.*") if path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    no_delim = sum(1 for p in files if delimiter not in p.stem)
    if files and no_delim / len(files) > 0.5:
        raise ValueError(
            f"Filenames in '{split_dir}' lack the delimiter '{delimiter}' "
            f"({no_delim}/{len(files)}); video IDs can't be derived."
        )

    ids: Set[str] = set()
    for path in files:
        vid = path.stem.rsplit(delimiter, 1)[0]
        ids.add(original_map.get(vid, vid) if original_map else vid)
    return ids


def check_split_leakage(
    finetuning_dir: str = "data/finetuning",
    delimiter: str = "_",
    metadata_paths: Optional[Sequence[str]] = None,
    splits: Tuple[str, ...] = ("Train", "Validation", "Test"),
) -> Dict[str, Set[str]]:
    """Verify no source/original video ID appears in more than one dataset split."""
    root = Path(finetuning_dir)
    resolved_metadata = list(metadata_paths) if metadata_paths else []
    if not resolved_metadata:
        default_meta = root / "metadata.json"
        if default_meta.exists():
            resolved_metadata = [str(default_meta)]

    original_map = load_original_video_map(resolved_metadata) if resolved_metadata else None
    ids = {
        split: extract_video_ids(root / split, delimiter=delimiter, original_map=original_map)
        for split in splits
    }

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
        description="Verify no source video-ID overlap across Train/Validation/Test splits."
    )
    parser.add_argument("--data_dir", type=str, default="data/finetuning", help="Fine-tuning split root")
    parser.add_argument("--delimiter", type=str, default="_", help="Delimiter separating video ID and frame index")
    parser.add_argument(
        "--metadata_json",
        nargs="*",
        default=None,
        help="Optional DFDC metadata.json file(s) used to group fake videos with their original source video",
    )
    args = parser.parse_args()

    ids = check_split_leakage(
        finetuning_dir=args.data_dir,
        delimiter=args.delimiter,
        metadata_paths=args.metadata_json,
    )
    for split, split_ids in ids.items():
        print(f"{split}: {len(split_ids)} unique source video IDs")
    print("OK: No source video-ID overlap detected across Train, Validation, and Test splits.")


if __name__ == "__main__":
    main()
