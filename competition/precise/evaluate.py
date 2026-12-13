"""Run the frozen Fresh judge with the Hub revisions recorded in the manifest."""

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

from judge.artifacts import BASE, check_id

MANIFEST = Path(__file__).resolve().parents[1] / "submission.yaml"


def _snapshot(manifest, repo_key: str, revision_key: str) -> tuple[str, str]:
    repo = manifest["finetune"].get(repo_key)
    revision = manifest["extra"].get(revision_key)
    if not isinstance(repo, str) or not repo or not isinstance(revision, str) or not revision:
        raise ValueError(f"Set finetune.{repo_key} and extra.{revision_key} to a published snapshot")
    check_id(repo, revision)
    return repo, revision


def command(manifest, model: str) -> list[str]:
    if not isinstance(manifest, dict) or not all(isinstance(manifest.get(k), dict) for k in ("finetune", "extra")):
        raise ValueError("Expected finetune and extra mappings in submission.yaml")
    dataset, revision = _snapshot(manifest, "eval_data", "eval_revision")
    args = [sys.executable, "-B", "-m", "judge", "--suite", "fresh", "--data-id", dataset, "--data-revision", revision]
    if model in ("base", BASE):
        return [*args, "--model", "base"]
    adapter, revision = _snapshot(manifest, "checkpoint", "adapter_revision")
    if model not in ("precise", adapter):
        raise ValueError("Expected base, precise, or the corresponding Hub model ID")
    return [*args, "--model", adapter, "--adapter-revision", revision]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", required=True, help="base, precise, or the corresponding Hub model ID")
    args = parser.parse_args()
    try:
        argv = command(yaml.safe_load(MANIFEST.read_text(encoding="utf-8")), args.model)
    except (ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    return subprocess.run(argv, cwd=MANIFEST.parents[1], check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
