"""A random, tiny Whisper with a byte-level tokenizer, so tests need no download."""
import numpy as np
import pytest
import soundfile as sf
from tokenizers.pre_tokenizers import ByteLevel
from transformers import (WhisperConfig, WhisperFeatureExtractor, WhisperForConditionalGeneration,
                          WhisperProcessor, WhisperTokenizer)
from transformers.models.whisper.tokenization_whisper import LANGUAGES

from clinical_asr.data import write_jsonl

# Whisper derives language ids from this order, so it must match the real vocabulary.
LANGUAGE_TOKENS = [f"<|{code}|>" for code in LANGUAGES]
SPECIAL = ["<|startoftranscript|>", *LANGUAGE_TOKENS, "<|translate|>", "<|transcribe|>",
           "<|startoflm|>", "<|startofprev|>", "<|nospeech|>", "<|notimestamps|>"]


@pytest.fixture(scope="session")
def tiny_whisper(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-whisper")
    vocab = {c: i for i, c in enumerate(sorted(ByteLevel.alphabet()))}
    vocab["<|endoftext|>"] = len(vocab)
    tokenizer = WhisperTokenizer(vocab=vocab, merges=[], pad_token="<|endoftext|>",
                                 additional_special_tokens=SPECIAL)
    ids = {t: tokenizer.convert_tokens_to_ids(t) for t in [*SPECIAL, "<|endoftext|>"]}
    end = ids["<|endoftext|>"]
    model = WhisperForConditionalGeneration(WhisperConfig(
        vocab_size=len(tokenizer), d_model=32, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=64, decoder_ffn_dim=64,
        decoder_start_token_id=ids["<|startoftranscript|>"], bos_token_id=end, eos_token_id=end,
        pad_token_id=end, suppress_tokens=None, begin_suppress_tokens=None))
    generation = model.generation_config
    generation._from_model_config = False  # as in the published checkpoints
    generation.is_multilingual = True
    generation.lang_to_id = {token: ids[token] for token in LANGUAGE_TOKENS}
    generation.task_to_id = {"transcribe": ids["<|transcribe|>"], "translate": ids["<|translate|>"]}
    generation.no_timestamps_token_id = ids["<|notimestamps|>"]
    generation.decoder_start_token_id = ids["<|startoftranscript|>"]
    generation.max_length = 448
    model.save_pretrained(path)
    WhisperProcessor(WhisperFeatureExtractor(feature_size=80), tokenizer).save_pretrained(path)
    return str(path)


@pytest.fixture
def corpus(tmp_path):
    rng, rows = np.random.default_rng(0), []
    for i in range(4):
        path = tmp_path / f"{i}.wav"
        sf.write(path, rng.normal(0, 0.05, 16_000).astype("float32"), 16_000)
        rows.append({"audio": str(path), "text": "Euh, bonjour.", "speaker": f"P{i}", "group": "AB"[i % 2]})
    for name in ("train", "validation", "test"):
        write_jsonl(tmp_path / f"{name}.jsonl", rows)
    return tmp_path
