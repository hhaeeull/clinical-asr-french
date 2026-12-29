"""Download a small public French corpus to run the pipeline without clinical data.

Multilingual LibriSpeech is read speech without hesitations. It shows that the
code runs; it cannot reproduce the clinical results.

    python -m clinical_asr.prepare_public --out data/mls --train 200 --eval 40
"""
import argparse
import io
from itertools import islice
from pathlib import Path

import soundfile as sf

from clinical_asr.data import SAMPLE_RATE, to_16k_mono, write_jsonl


def main():
    from datasets import Audio, load_dataset

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--eval", type=int, default=40)
    args = parser.parse_args()
    out = Path(args.out)
    for name, source, count in (("train", "9_hours", args.train), ("validation", "dev", args.eval),
                                ("test", "test", args.eval)):
        stream = load_dataset("facebook/multilingual_librispeech", "french", split=source, streaming=True)
        stream = stream.cast_column("audio", Audio(decode=False))
        rows = []
        (out / name).mkdir(parents=True, exist_ok=True)
        for i, item in enumerate(islice(stream, count)):
            audio, rate = sf.read(io.BytesIO(item["audio"]["bytes"]), dtype="float32")
            path = out / name / f"{i:05d}.wav"
            sf.write(path, to_16k_mono(audio, rate), SAMPLE_RATE)
            rows.append({"audio": str(path), "text": item["transcript"], "speaker": str(item["speaker_id"])})
        write_jsonl(out / f"{name}.jsonl", rows)
        print(f"{name}: {len(rows)} segments")


if __name__ == "__main__":
    main()
