"""Load Whisper for training or inference."""
from pathlib import Path

from transformers import WhisperForConditionalGeneration, WhisperProcessor


def load_processor(name):
    return WhisperProcessor.from_pretrained(name, language="french", task="transcribe")


def force_french(model):
    model.generation_config.language = "french"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    return model


def load_for_training(config):
    model = force_french(WhisperForConditionalGeneration.from_pretrained(config["model"], dtype="float32"))
    model.config.use_cache = False
    if config["method"] == "full":
        return model
    if config["method"] != "lora":
        raise ValueError(f"unknown method: {config['method']}")

    from peft import LoraConfig, get_peft_model

    if config.get("gradient_checkpointing"):
        model.enable_input_require_grads()
    lora = config["lora"]
    return get_peft_model(model, LoraConfig(
        r=lora["rank"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
        target_modules=lora["target_modules"], bias="none"))


def load_for_inference(name, dtype="auto"):
    """Accept a Hub name, a full checkpoint, or a LoRA adapter directory."""
    if (Path(name) / "adapter_config.json").exists():
        from peft import PeftConfig, PeftModel

        base = PeftConfig.from_pretrained(name).base_model_name_or_path
        model = WhisperForConditionalGeneration.from_pretrained(base, dtype=dtype)
        model = PeftModel.from_pretrained(model, name).merge_and_unload()
    else:
        model = WhisperForConditionalGeneration.from_pretrained(name, dtype=dtype)
    model.config.use_cache = True
    return force_french(model).eval()
