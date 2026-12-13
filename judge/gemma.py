"""Generation for the pinned E4B-it base and the frozen Precise LoRA adapter.

Attention and channel helpers copied verbatim from eval/eval_hf_model.py
SHA256 a4315530f7a2bad1763b14e18f67d53205b0fe3e978c6759d6b9fbc11c190512
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from . import adapter

GEMMA4_EOS_IDS: tuple[int, ...] = (1, 50, 106)

TEMPORAL_THINKING_SYSTEM_PROMPT = (
    "Verify effective dates, scope, sunsets, deferrals, and evidence completeness before answering."
)


# fmt: off
def build_gemma4_attn_map(model_config: Any, attn_implementation: str = "sdpa") -> str | dict[str, str | None]:
    """Build per-sub-config attention mapping matching Halo's `resolve_build_attn_implementation`.

    Leaves `audio_config` unpinned (`None` -> eager default) so `Gemma4AudioModel` builds
    cleanly while text and vision sub-models take `sdpa`.
    """
    try:
        from halo.models.attention.selection import resolve_build_attn_implementation

        return resolve_build_attn_implementation(model_config, attn_implementation)
    except Exception:
        pass

    sub_configs = getattr(model_config, "sub_configs", None)
    if not sub_configs or not isinstance(attn_implementation, str):
        return attn_implementation

    present = [name for name in sub_configs if getattr(model_config, name, None) is not None]
    if "audio_config" not in present:
        return attn_implementation
    return {
        "": attn_implementation,
        **{name: (None if name == "audio_config" else attn_implementation) for name in present},
    }


def extract_thought_channel(
    token_ids: list[int],
    tokenizer: Any,
    *,
    strict_retention: bool = False,
) -> tuple[str, bool]:
    """Extract visible completion after Gemma 4's leading closed `<|channel>thought...<channel|>`.

    Returns `(visible_text, thought_channel_used)`. Returns `("", used)` if the
    thought channel is malformed or left unclosed within `max_new_tokens`.
    """
    channel_open, channel_close = tokenizer.convert_tokens_to_ids(["<|channel>", "<channel|>"])
    if [channel_open, channel_close] != [100, 101]:
        raise ValueError("Channel extraction requires Gemma 4 channel boundary tokens [100, 101]")

    end = next((i for i, t in enumerate(token_ids) if t in GEMMA4_EOS_IDS), len(token_ids))
    ids = token_ids[:end]
    used = False
    if channel_open in ids:
        start = ids.index(channel_open)
        stop = ids.index(channel_close) if channel_close in ids else len(ids)
        channel = tokenizer.decode(ids[start + 1 : stop], skip_special_tokens=False)
        if not channel.startswith("thought\n"):
            return "", False
        used = bool(channel.removeprefix("thought\n").strip())
        # Only a single leading, closed thought channel may precede visible text.
        if (
            stop == len(ids)
            or ids.count(channel_open) != 1
            or ids.count(channel_close) != 1
            or tokenizer.decode(ids[:start], skip_special_tokens=False).strip()
        ):
            return "", used
        ids = ids[stop + 1 :]
    elif channel_close in ids:
        return "", False

    control_markers = (*getattr(tokenizer, "all_special_tokens", ()), "<|thought>", "<thought|>")
    if strict_retention:
        special_ids = set(getattr(tokenizer, "all_special_ids", ()))
        if not special_ids.isdisjoint(ids):
            return "", used
        visible = tokenizer.decode(ids, skip_special_tokens=False).strip()
    else:
        visible = tokenizer.decode(ids, skip_special_tokens=True).strip()

    if any(tag in visible for tag in control_markers):
        return "", used
    return visible, used


# fmt: on
SEEDS = (42, 43, 44)
BATCH_SIZE = 16
DECODING = dict(
    do_sample=False,
    num_beams=1,
    max_new_tokens=1536,
    bos_token_id=2,
    eos_token_id=list(GEMMA4_EOS_IDS),
    pad_token_id=0,
)
# SHA256 of json.dumps() over unpadded sequences in the original evaluation order.
TOKEN_LOCKS = {
    "concise": "fe6a00a3f73621d5d8a682767880343c3d0efd1bdec92f64e5a71704b2d6d55b",
    "hard": "11ac52fa1c1828a967de8cd800717f61082323de8ba4af19800e2513a2a0b443",
    "fresh": "dc9f61e7518bfdd46d8982f29ade8efdf33ea54094a0ffed6a80a799603bc5c7",
    "instruments": "d050083fe11893ae6f5d51a79ead06e25e10f19b72eb9fd21ceeb44474f5a9ea",
    "records": "f4a4fd083732fd317fdbc7a565d9a772bdd5eefb81cdd298d2c4c13a06e7b291",
}


FEDERAL = {"concise", "hard"}


def load(base, tuned, *, suite):
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

    if transformers.__version__ != "5.26.0":
        raise RuntimeError("Use the pinned Halo 1.3.1 image with Transformers 5.26.0")
    torch.manual_seed(SEEDS[0])
    cfg = AutoConfig.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    attn = build_gemma4_attn_map(cfg)
    if (
        not isinstance(attn, dict)
        or attn.get("audio_config", "missing") is not None
        or attn.get("text_config") != "sdpa"
        or attn.get("vision_config") != "sdpa"
    ):
        raise ValueError("Gemma tower attention mismatch")
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    tok.padding_side = "left"
    if tok.pad_token_id != 0 or tok.bos_token_id != 2:
        raise ValueError("Unexpected tokenizer special IDs")
    model = AutoModelForImageTextToText.from_pretrained(
        base,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.bfloat16,
        attn_implementation=attn,
        device_map={"": 0},
    )
    adapter.validate_base(model)
    if tuned is not None:
        model = adapter.attach(model, str(tuned), merge=suite not in FEDERAL)
    model.eval()
    return model, tok


def prepare(tokenizer, prompts, suite, context):
    """Only supplied prompt text reaches the tokenizer. Never truncate a question."""
    rendered = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": TEMPORAL_THINKING_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        for prompt in prompts
    ]
    batches, unpadded = [], []
    for i in range(0, len(rendered), BATCH_SIZE):
        batch = tokenizer(
            rendered[i : i + BATCH_SIZE],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
            truncation=False,
        )
        for ids, mask in zip(
            batch["input_ids"].tolist(), batch["attention_mask"].tolist(), strict=True
        ):
            pad = mask.count(0)
            if (
                mask != [0] * pad + [1] * (len(ids) - pad)
                or ids[:pad] != [0] * pad
                or ids[pad : pad + 1] != [2]
                or ids[pad + 1 : pad + 2] == [2]
            ):
                raise ValueError("Invalid left padding or BOS")
            if len(ids) + DECODING["max_new_tokens"] >= context:
                raise ValueError("Prompt exceeds available context")
            unpadded.append(ids[pad:])
        batches.append(batch)
    token_sha = hashlib.sha256(json.dumps(unpadded).encode()).hexdigest()
    if suite in TOKEN_LOCKS and token_sha != TOKEN_LOCKS[suite]:
        raise ValueError("Rendered token hash differs from the frozen prompt inputs")
    return batches, token_sha


def generate(model, tokenizer, batches, seed, *, suite):
    import torch
    from transformers import GenerationConfig

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Replace defaults as Transformers can inherit unset sampling fields.
    model.generation_config = GenerationConfig(**DECODING)
    if suite in FEDERAL and hasattr(model, "get_base_model"):
        model.get_base_model().generation_config = model.generation_config
    visible = []
    caps = generated = 0
    for batch in batches:
        inputs = batch.to(model.device)
        width = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            output = model.generate(**inputs, generation_config=model.generation_config)
        if not torch.equal(output[:, :width], inputs["input_ids"]):
            raise ValueError("Generation prefix or batch order mismatch")
        for ids in output[:, width:].tolist():
            end = next((i for i, t in enumerate(ids) if t in GEMMA4_EOS_IDS), len(ids))
            if end == len(ids):
                if end != DECODING["max_new_tokens"]:
                    raise ValueError("Short generation without a stop token")
                caps += 1
            elif any(ids[end + 1 :]):
                raise ValueError("Nonpadding after the first stop")
            generated += end
            raw, _ = extract_thought_channel(ids, tokenizer, strict_retention=suite not in FEDERAL)
            visible.append(raw)
    return visible, {"generated_tokens": generated, "at_cap": caps}
