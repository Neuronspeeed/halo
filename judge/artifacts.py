"""Resolve only allowlisted files. Never ask for credentials or load remote code."""

from hashlib import sha1, sha256
import os
from pathlib import Path
import re

from .adapter import BASE_FILES
from .scoring import read_suite, require_open, suite_spec

BASE = "google/gemma-4-E4B-it"
REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
CONFIG = "56d3008fa1ac4144c9196abf850d0bc9934ad42d8ffa2b1758b2cf49447b816e"
ADAPTERS = {
    "precise": "f55bed16af4d5563d356331cf407e943ab435cf58cab5f519c9e3033a659c865",
}
OPTIONAL = {".gitattributes", "README.md", "processor_config.json"}
BASE_REQUIRED = sorted(BASE_FILES.keys() - OPTIONAL)
ADAPTER_REQUIRED = ["adapter_config.json", "adapter_model.safetensors"]


def anonymous():
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        USE_HUB_KERNELS="NO",
        WANDB_DISABLED="true",
    )


def check_id(repo, revision):
    require_open(repo)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*/[a-zA-Z0-9][a-zA-Z0-9._-]*", repo):
        raise ValueError("Expected public OWNER/REPO")
    if not re.fullmatch("[0-9a-f]{40}", revision or ""):
        raise ValueError("Expected an immutable 40-hex public commit")


def fetch(repo, revision, filename, kind):
    check_id(repo, revision)
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(repo, revision=revision, repo_type=kind, filename=filename, token=False)
    )


def dataset(args):
    digest, _, size = suite_spec(args.suite, args.data_sha256)
    if args.data:
        path = args.data
    else:
        path = fetch(args.data_id, args.data_revision, args.suite + ".jsonl", "dataset")
    rows = read_suite(path, args.suite, digest)
    return rows, dict(
        suite=args.suite,
        sha256=digest,
        rows=len(rows),
        family_size=size,
        repo=args.data_id,
        revision=args.data_revision,
    )


def fingerprint(path, expected=None):
    require_open(path)
    require_open(path.resolve())
    if not path.is_file():
        raise ValueError(f"Missing {path.name}")
    size = path.stat().st_size
    if expected and size != expected[0]:
        raise ValueError(f"Wrong size for {path.name}")
    # Original snapshot records Git blob IDs for small files and SHA256 for LFS.
    git = sha1(f"blob {size}\0".encode()) if expected and len(expected[1]) == 40 else None
    h = sha256()
    with path.open("rb") as stream:
        while piece := stream.read(8 * 1024**2):
            h.update(piece)
            if git:
                git.update(piece)
    if expected and (git or h).hexdigest() != expected[1]:
        raise ValueError(f"Hash mismatch for {path.name}")
    return h.hexdigest()


def folder(local, repo, revision, required, optional):
    if local is None:
        paths = {fetch(repo, revision, name, "model").parent for name in required}
        if len(paths) != 1:
            raise ValueError("Inconsistent model snapshot")
        root = paths.pop()
    else:
        require_open(local)
        root = Path(local).resolve(strict=True)
    require_open(root)
    if set(p.name for p in root.iterdir()) - set(required) - optional - {".cache"}:
        raise ValueError("Unexpected model files. Use a clean snapshot")
    return root


def resolve(args):
    local = args.data is not None
    if local != bool(args.base_dir):
        raise ValueError("Choose either local snapshots or public repositories for all inputs")
    is_base = args.model in ("base", BASE)
    tuned = None
    identity = dict(arm="base", base=BASE, revision=REVISION)
    if not is_base:
        tuned = folder(
            args.model if local else None,
            args.model,
            args.adapter_revision,
            ADAPTER_REQUIRED,
            {".gitattributes", "README.md"},
        )
        config, weights = [fingerprint(tuned / name) for name in ADAPTER_REQUIRED]
        if config != CONFIG or weights not in ADAPTERS.values():
            raise ValueError("Adapter differs from frozen Precise")
        arm = next(name for name, value in ADAPTERS.items() if value == weights)
        identity.update(
            arm=arm,
            adapter_sha256=weights,
            adapter_config_sha256=config,
            adapter_id=None if local else args.model,
            adapter_revision=args.adapter_revision,
        )
    base = folder(args.base_dir, BASE, REVISION, BASE_REQUIRED, OPTIONAL)
    identity["base_sha256"] = {
        name: fingerprint(base / name, BASE_FILES[name]) for name in BASE_REQUIRED
    }
    return base, tuned, identity
