"""Transcribe a manifest and score it, overall and per clinical group.

    python -m clinical_asr.evaluate --model openai/whisper-large-v3 \
        --manifest data/clinical/test.jsonl --out results/large-v3-baseline
"""
import argparse
import json
from pathlib import Path

import torch

from clinical_asr.data import SAMPLE_RATE, load_audio, read_jsonl, write_jsonl
from clinical_asr.metrics import is_hallucination_candidate, report
from clinical_asr.model import load_for_inference, load_processor
from clinical_asr.normalize import normalized


@torch.inference_mode()
def transcribe(model, processor, rows, batch_size, max_new_tokens=225):
    texts = []
    for i in range(0, len(rows), batch_size):
        audio = [load_audio(row["audio"]) for row in rows[i:i + batch_size]]
        features = processor.feature_extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        ids = model.generate(features.input_features.to(model.device, model.dtype),
                             max_new_tokens=max_new_tokens)
        texts += [t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True)]
    return texts


def summarize(rows, hypotheses):
    references = [row["text"] for row in rows]
    result = {"all": report(references, hypotheses)}
    for group in sorted({row["group"] for row in rows if row.get("group")}):
        picked = [i for i, row in enumerate(rows) if row.get("group") == group]
        result[group] = report([references[i] for i in picked], [hypotheses[i] for i in picked])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_for_inference(args.model, "auto" if device == "cuda" else "float32").to(device)
    rows = read_jsonl(args.manifest)
    hypotheses = transcribe(model, load_processor(args.model), rows, args.batch_size)

    out = Path(args.out)
    write_jsonl(out / "transcripts.jsonl", [
        row | {"hypothesis": h,
               "hallucination_candidate": is_hallucination_candidate(normalized(row["text"]), normalized(h))}
        for row, h in zip(rows, hypotheses, strict=True)])
    result = {"model": args.model, "scores": summarize(rows, hypotheses)}
    (out / "scores.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    scores = result["scores"]["all"]
    print({view: round(100 * scores[view]["wer"], 1) for view in ("raw", "normalized", "filtered")
           if scores[view]["wer"] is not None})


if __name__ == "__main__":
    main()
