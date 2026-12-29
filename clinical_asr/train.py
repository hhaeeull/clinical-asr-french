"""Fine-tune Whisper with full fine-tuning or LoRA.

    python -m clinical_asr.train configs/large-v3-full.yaml --data data/clinical
"""
import argparse
from pathlib import Path

import torch
import yaml
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed

from clinical_asr.data import Collator, SpeechDataset, read_jsonl
from clinical_asr.metrics import error_counts
from clinical_asr.model import load_for_training, load_processor
from clinical_asr.normalize import normalized


def make_compute_metrics(tokenizer):
    def compute_metrics(prediction):
        labels = prediction.label_ids.copy()
        labels[labels == -100] = tokenizer.pad_token_id
        predicted = prediction.predictions.copy()
        predicted[predicted == -100] = tokenizer.pad_token_id
        references = tokenizer.batch_decode(labels, skip_special_tokens=True)
        hypotheses = tokenizer.batch_decode(predicted, skip_special_tokens=True)
        return {"wer": error_counts([normalized(t) for t in references],
                                    [normalized(t) for t in hypotheses])["wer"]}

    return compute_metrics


def train(config, data_dir):
    set_seed(config["seed"])
    data_dir = Path(data_dir)
    processor = load_processor(config["model"])
    model = load_for_training(config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable parameters: {trainable:,} / {total:,} ({trainable / total:.2%})")

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    arguments = Seq2SeqTrainingArguments(
        output_dir=config["output_dir"],
        per_device_train_batch_size=config["batch_size"] // config.get("gradient_accumulation", 1),
        gradient_accumulation_steps=config.get("gradient_accumulation", 1),
        per_device_eval_batch_size=config.get("eval_batch_size", 8),
        num_train_epochs=config["epochs"],
        learning_rate=float(config["learning_rate"]),
        seed=config["seed"],
        bf16=bf16,
        fp16=cuda and not bf16,
        gradient_checkpointing=config.get("gradient_checkpointing", False),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=config.get("generation_max_length", 225),
        remove_unused_columns=False,
        label_names=["labels"],
        dataloader_num_workers=config.get("num_workers", 4),
        logging_steps=config.get("logging_steps", 25),
        report_to="none",
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=arguments,
        train_dataset=SpeechDataset(read_jsonl(data_dir / "train.jsonl"), processor),
        eval_dataset=SpeechDataset(read_jsonl(data_dir / "validation.jsonl"), processor),
        data_collator=Collator(processor, model.config.decoder_start_token_id),
        compute_metrics=make_compute_metrics(processor.tokenizer),
    )
    trainer.train()
    best = Path(config["output_dir"]) / "best"
    trainer.save_model(str(best))
    processor.save_pretrained(best)
    print(f"best validation WER: {trainer.state.best_metric:.4f}, saved to {best}")
    return trainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--data", required=True)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        train(yaml.safe_load(f), args.data)


if __name__ == "__main__":
    main()
