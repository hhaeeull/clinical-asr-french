"""JSONL manifests: {"audio": path, "text": str, "speaker": str, "group": str?}."""
import json
import math
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def to_16k_mono(audio, rate):
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        divisor = math.gcd(rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // divisor, rate // divisor)
    return audio.astype(np.float32)


def load_audio(path):
    audio, rate = sf.read(path, dtype="float32")
    return to_16k_mono(audio, rate)


def split_rows(rows, by="speaker", seed=42, ratios=(0.8, 0.1, 0.1)):
    """Split into train/validation/test.

    by="speaker" keeps every speaker in one split, so the test score reflects
    unseen voices. by="segment" splits segments at random.
    """
    if by not in ("speaker", "segment"):
        raise ValueError(f"unknown split unit: {by}")
    units = {}
    for i, row in enumerate(rows):
        units.setdefault(row["speaker"] if by == "speaker" else i, []).append(row)
    if len(units) < 3:
        raise ValueError(f"need at least 3 {by}s to make three splits, got {len(units)}")
    keys = sorted(units)
    random.Random(seed).shuffle(keys)
    n_valid = max(1, round(len(keys) * ratios[1]))
    n_test = max(1, round(len(keys) * ratios[2]))
    chosen = {
        "validation": keys[:n_valid],
        "test": keys[n_valid:n_valid + n_test],
        "train": keys[n_valid + n_test:],
    }
    return {name: [row for key in part for row in units[key]] for name, part in chosen.items()}


class SpeechDataset(torch.utils.data.Dataset):
    """Features are computed on access, so large corpora need no feature cache."""

    def __init__(self, rows, processor):
        self.rows, self.processor = rows, processor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        features = self.processor.feature_extractor(
            load_audio(row["audio"]), sampling_rate=SAMPLE_RATE).input_features[0]
        return {"input_features": features, "labels": self.processor.tokenizer(row["text"]).input_ids}


class Collator:
    def __init__(self, processor, decoder_start_token_id):
        self.pad_id = processor.tokenizer.pad_token_id
        self.start_id = decoder_start_token_id

    def __call__(self, items):
        # The model prepends the start token itself when it shifts the labels.
        labels = [x["labels"][1:] if x["labels"][0] == self.start_id else x["labels"] for x in items]
        width = max(map(len, labels))
        return {
            "input_features": torch.from_numpy(np.stack([x["input_features"] for x in items])),
            "labels": torch.tensor([ids + [-100] * (width - len(ids)) for ids in labels]),
        }
