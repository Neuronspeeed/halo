"""Validate a mounted E4B LoRA. Merge in memory only for the synthetic suites."""

from pathlib import Path
import json

BASE_FILES = {
    ".gitattributes": [1570, "52373fe24473b1aa44333d318f578ae6bf04b49b"],
    "README.md": [27956, "0a4a3bf163f3a4248d7c46ca32b96dcabd1ab2f4"],
    "chat_template.jinja": [18569, "fbe3b59b625cd1b8850ea592d4203df6ec04684b"],
    "config.json": [5145, "d68960fdcce766f2bfe41436325a8a483a74d125"],
    "generation_config.json": [208, "e605bb4523b1462ea9d9a3810b9e3ecf7ab7b1f6"],
    "model.safetensors": [
        15992595884,
        "cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503",
    ],
    "processor_config.json": [1689, "5465974d23e1eca2c46c2809b26c997946ce0d90"],
    "tokenizer.json": [
        32156428,
        "91d9cf86906f78e197021fda88214d448e5c120665d0243a8e776e046986c6bc",
    ],
    "tokenizer_config.json": [3082, "6068e357379d36f823c377e30efb101fa2c67fe4"],
}

# Gemma 4 E4B shares KV projections in the final 18 layers.
LAYERS = {f"language_model.layers.{i}" for i in range(42)}
PROJECTIONS = {
    f"{layer}.{name}"
    for layer in LAYERS
    for name in (
        "self_attn.q_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    )
} | {
    f"language_model.layers.{i}.self_attn.{name}"
    for i in range(24)
    for name in ("k_proj", "v_proj")
}


def validate_base(model):
    # layer_scalar is a buffer, so checking named_parameters() alone misses it.
    modules = dict(model.named_modules())
    scalars = {k for k, module in modules.items() if hasattr(module, "layer_scalar")}
    if model.config.text_config.num_hidden_layers != len(LAYERS) or scalars != {
        "model." + layer for layer in LAYERS
    }:
        raise ValueError("Expected 42 E4B text layers with layer_scalar buffers")
    if not all("model." + name in modules for name in PROJECTIONS):
        raise ValueError("Missing E4B text projection")


def checked_modules(peft):
    import torch

    modules = {
        k.removeprefix("base_model.model.model."): m
        for k, m in peft.named_modules()
        if hasattr(m, "lora_B") and "default" in m.lora_B
    }
    if peft.active_adapter != "default" or set(modules) != PROJECTIONS:
        raise ValueError("Expected the default LoRA on all 258 text projections")
    for name, module in modules.items():
        if (
            module.scaling["default"] != 2
            or module.r["default"] != 16
            or module.base_layer.weight.dtype != torch.bfloat16
            or module.merged
        ):
            raise ValueError(f"Unexpected LoRA configuration on {name}")
    return modules.values()


def verify_weights(peft, path):
    """Check that PEFT actually loaded both tensors of each frozen projection."""
    import torch
    from safetensors import safe_open

    weights = {
        name.replace(".default.weight", ".weight"): tensor
        for name, tensor in peft.named_parameters()
        if ".lora_" in name
    }
    with safe_open(str(path), framework="pt", device="cpu") as source:
        if len(weights) != 2 * len(PROJECTIONS) or set(weights) != set(source.keys()):
            raise ValueError("LoRA tensor set differs from the checkpoint")
        for name, tensor in weights.items():
            raw = source.get_tensor(name)
            if not torch.equal(tensor.detach().cpu().float(), raw.float()):
                raise ValueError(f"LoRA tensor mismatch for {name}")


def attach(model, adapter_path, *, merge):
    from peft import PeftModel

    folder = Path(adapter_path)
    cfg = json.loads((folder / "adapter_config.json").read_bytes())
    # This field is frozen metadata. The caller supplies the verified base.
    expected = {
        "r": 16,
        "lora_alpha": 32,
        "peft_type": "LORA",
        "base_model_name_or_path": "/models/base",
    }
    if any(cfg.get(k) != v for k, v in expected.items()) or any(
        cfg.get(k) for k in ("use_dora", "use_rslora", "modules_to_save", "lora_bias")
    ):
        raise ValueError("Unexpected LoRA configuration")
    peft = PeftModel.from_pretrained(model, adapter_path, is_trainable=False, local_files_only=True)
    peft.eval()
    modules = checked_modules(peft)
    verify_weights(peft, folder / "adapter_model.safetensors")
    if not merge:
        return peft
    merged = peft.merge_and_unload(safe_merge=True)
    if not all(m.merged for m in modules) or any(
        ".lora_" in k for k, _ in merged.named_parameters()
    ):
        raise ValueError("Incomplete LoRA merge")
    validate_base(merged)
    return merged
