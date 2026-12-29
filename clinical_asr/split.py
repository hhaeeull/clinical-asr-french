"""Merge manifests and split them.

    python -m clinical_asr.split data/segments/*.jsonl --out data/clinical
"""
import argparse
from pathlib import Path

from clinical_asr.data import read_jsonl, split_rows, write_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifests", nargs="+")
    parser.add_argument("--by", choices=("speaker", "segment"), default="speaker")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows = [row for path in args.manifests for row in read_jsonl(path)]
    for name, part in split_rows(rows, args.by, args.seed).items():
        write_jsonl(Path(args.out) / f"{name}.jsonl", part)
        print(f"{name}: {len(part)} segments, {len({r['speaker'] for r in part})} speakers")


if __name__ == "__main__":
    main()
