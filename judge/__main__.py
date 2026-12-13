"""One command, one model, three greedy passes. Only aggregate results leave memory."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

from . import artifacts, gemma, scoring


ROOT = Path(__file__).resolve().parent.parent


def evaluate(rows, data, model, tokenizer):
    batches, token_sha = gemma.prepare(
        tokenizer,
        [r["prompt_user"] for r in rows],
        data["suite"],
        model.config.text_config.max_position_embeddings,
    )
    runs = []
    for seed in gemma.SEEDS:
        started = perf_counter()
        visible, counts = gemma.generate(model, tokenizer, batches, seed, suite=data["suite"])
        metrics = scoring.score(rows, visible, family_size=data["family_size"])
        runs.append(
            dict(seed=seed, metrics=metrics, elapsed_seconds=perf_counter() - started, **counts)
        )
    # Aggregate unrounded counts over equal-size reruns, never best-of-three.
    means = {}
    for key in ("complete_family", "joint_exact_match", "literal_joint"):
        points = [run["metrics"][key] for run in runs]
        means[key] = sum(p["k"] for p in points) / sum(p["n"] for p in points)
    return dict(
        metric="complete_family",
        unit="fraction",
        mean=means,
        runs=runs,
        token_sha256=token_sha,
        system_prompt=gemma.TEMPORAL_THINKING_SYSTEM_PROMPT,
        batch_size=gemma.BATCH_SIZE,
        enable_thinking=True,
        decoding=gemma.DECODING,
        attention=dict(text="sdpa", vision="sdpa", audio=None),
        dtype="bfloat16",
        adapter_mode="unmerged" if data["suite"] in gemma.FEDERAL else "merge_in_memory",
        strict_visible_control_tokens=data["suite"] not in gemma.FEDERAL,
    )


def external(path):
    resolved = Path(path).resolve()
    if resolved.is_relative_to(ROOT):
        raise ValueError("Outputs and caches must be outside the checkout")
    return resolved


def validate_options(args):
    """Reject mixed modes before resolving any public file or creating a report."""
    scoring.suite_spec(args.suite, args.data_sha256)
    if args.check_data and (args.model or args.base_dir or args.adapter_revision or args.out_dir):
        raise ValueError("--check-data only accepts dataset options")
    if args.data:
        if args.data_revision or args.adapter_revision:
            raise ValueError("Local inputs take no repository revisions")
        if not args.check_data and not args.base_dir:
            raise ValueError("Offline scoring requires --base-dir")
    else:
        artifacts.check_id(args.data_id, args.data_revision)
        if args.base_dir:
            raise ValueError("--base-dir requires local --data")
        if args.model in ("base", artifacts.BASE):
            if args.adapter_revision:
                raise ValueError("A base-model run cannot have an adapter revision")
        elif args.model:
            artifacts.check_id(args.model, args.adapter_revision)
    if args.out_dir and external(args.out_dir).exists():
        raise FileExistsError("Output directory must be new")


def run(args):
    started = perf_counter()
    validate_options(args)
    artifacts.anonymous()
    if args.data:
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    else:
        from huggingface_hub.constants import HF_HUB_CACHE

        external(HF_HUB_CACHE)
    rows, data = artifacts.dataset(args)
    if args.check_data:
        print(json.dumps({"validated_open_input": data}, sort_keys=True))
        return
    if args.out_dir:
        out = external(args.out_dir)
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
    else:
        out = Path(tempfile.mkdtemp(prefix="halo-judge-", dir=external(tempfile.gettempdir())))
    base, tuned, identity = artifacts.resolve(args)
    model, tokenizer = gemma.load(base, tuned, suite=args.suite)
    import torch

    report = evaluate(rows, data, model, tokenizer)
    report.update(
        data=data,
        model=identity,
        hardware=torch.cuda.get_device_name(0),
        versions={k: version(k) for k in ("torch", "transformers", "peft")},
        source_sha256={
            f.name: sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob("*.py")
        },
    )
    report["elapsed_seconds"] = perf_counter() - started
    payload = json.dumps(report, sort_keys=True, allow_nan=False)
    with (out / "report.json").open("x", encoding="utf-8") as file:
        file.write(payload + "\n")
    print(
        json.dumps(dict(output=str(out / "report.json"), **report), sort_keys=True, allow_nan=False)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--model", help="base, a public adapter OWNER/REPO, or local adapter directory"
    )
    parser.add_argument("--adapter-revision", help="40-hex public adapter commit")
    parser.add_argument(
        "--suite",
        required=True,
        help="fresh, concise, hard, instruments, records or new open suite",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="local open JSONL, forces offline mode")
    source.add_argument("--data-id", help="public dataset OWNER/REPO")
    parser.add_argument("--data-revision", help="40-hex public dataset commit")
    parser.add_argument("--data-sha256", help="required for a new open four-question suite")
    parser.add_argument("--base-dir", type=Path, help="pinned local base snapshot, offline mode")
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="fresh external directory, defaults to a new temporary directory",
    )
    parser.add_argument(
        "--check-data", action="store_true", help="validate only, no model loading or scoring"
    )
    args = parser.parse_args()
    if not args.model and not args.check_data:
        parser.error("--model is required to score")
    try:
        run(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
