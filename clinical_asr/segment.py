"""Cut long recordings into 10-20 s segments at word boundaries.

Input: a recording and a CSV of force-aligned words with the columns
start,end,word (seconds), for example exported from Montreal Forced Aligner.

    python -m clinical_asr.segment interview.wav words.csv \
        --speaker P01 --out data/segments
"""
import argparse
import csv
from pathlib import Path

import soundfile as sf

from clinical_asr.data import SAMPLE_RATE, load_audio, write_jsonl


def group_words(words, min_seconds=10.0, max_seconds=20.0):
    """Group (start, end, word) tuples.

    A segment closes at the longest silence found between the minimum and
    maximum length, so cuts fall in pauses instead of inside a phrase.
    """
    words = [w for w in words if w[2].strip()]
    segments, i = [], 0
    while i < len(words):
        start = words[i][0]
        last = i
        while last + 1 < len(words) and words[last + 1][1] - start <= max_seconds:
            last += 1
        if last + 1 < len(words):
            candidates = [j for j in range(i, last + 1) if words[j][1] - start >= min_seconds]
            if candidates:
                last = max(candidates, key=lambda j: (words[j + 1][0] - words[j][1], j))
        segments.append(words[i:last + 1])
        i = last + 1
    return segments


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("words")
    parser.add_argument("--speaker", required=True)
    parser.add_argument("--group", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with open(args.words, encoding="utf-8", newline="") as f:
        words = [(float(r["start"]), float(r["end"]), r["word"]) for r in csv.DictReader(f)]
    audio, out, rows = load_audio(args.audio), Path(args.out), []
    out.mkdir(parents=True, exist_ok=True)
    for n, segment in enumerate(group_words(words)):
        path = out / f"{args.speaker}_{n:04d}.wav"
        sf.write(path, audio[int(segment[0][0] * SAMPLE_RATE):int(segment[-1][1] * SAMPLE_RATE)], SAMPLE_RATE)
        row = {"audio": str(path), "text": " ".join(w for _, _, w in segment), "speaker": args.speaker}
        rows.append(row | ({"group": args.group} if args.group else {}))
    write_jsonl(out / f"{args.speaker}.jsonl", rows)
    print(f"{len(rows)} segments written to {out}")


if __name__ == "__main__":
    main()
