"""Train and evaluate end to end with a random model."""
import json
import sys

import pytest

from clinical_asr import evaluate
from clinical_asr.data import Collator, SpeechDataset, read_jsonl
from clinical_asr.model import load_processor
from clinical_asr.train import train


def config(model, out, method):
    return {"model": model, "method": method, "output_dir": str(out), "batch_size": 2, "epochs": 1,
            "learning_rate": 1e-3, "seed": 42, "num_workers": 0, "generation_max_length": 12,
            "gradient_checkpointing": True,
            "lora": {"rank": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["q_proj", "v_proj"]}}


def test_labels_carry_french_prefix_and_masked_padding(tiny_whisper, corpus):
    processor = load_processor(tiny_whisper)
    rows = read_jsonl(corpus / "train.jsonl")[:2]
    rows[1] = rows[1] | {"text": "Oui"}
    start = processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    dataset = SpeechDataset(rows, processor)
    batch = Collator(processor, start)([dataset[0], dataset[1]])
    assert (batch["labels"][:, 0] == processor.tokenizer.convert_tokens_to_ids("<|fr|>")).all()
    assert batch["labels"][1, -1] == -100
    assert processor.tokenizer.eos_token_id in batch["labels"][1].tolist()


@pytest.mark.parametrize("method", ["full", "lora"])
def test_train_then_evaluate(tiny_whisper, corpus, tmp_path, method, monkeypatch):
    train(config(tiny_whisper, tmp_path / "out", method), corpus)
    best = tmp_path / "out" / "best"
    assert (best / "adapter_config.json").exists() == (method == "lora")
    monkeypatch.setattr(sys, "argv", ["evaluate", "--model", str(best), "--manifest",
                                      str(corpus / "test.jsonl"), "--out", str(tmp_path / "results")])
    evaluate.main()
    scores = json.loads((tmp_path / "results" / "scores.json").read_text())["scores"]
    assert set(scores) == {"all", "A", "B"} and scores["all"]["segments"] == 4
    assert len(read_jsonl(tmp_path / "results" / "transcripts.jsonl")) == 4
