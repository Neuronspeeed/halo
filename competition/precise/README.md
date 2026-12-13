# Train Precise

The [generator](training/generate.py) builds [schedules](training/schedules.py) from [scenarios](training/scenarios.py). Each schedule omits one record. Three questions have answers and one requires abstention.

| Parameter | Value |
| --- | --- |
| Framework | Halo 1.3.1 |
| Training set | 1,728 synthetic questions across 432 schedules |
| LoRA rank / alpha | 16 / 32 |
| Learning rate | 1.5 × 10⁻⁵ |
| Effective batch size | 8 |
| Epochs / optimizer updates | 1 / 216 |
| Training seed | 1209 |
| Hardware | 1 × H200 |

```mermaid
flowchart TD
  subgraph Training
    A["Synthetic schedules and gold JSON"] --> B["Halo LoRA SFT on Gemma 4 E4B-it"]
    B --> C["Precise adapter"]
  end
  subgraph Inference
    D["Records and question"] --> E["Gemma 4 E4B-it with Precise"]
    E --> F["JSON answer with citation or abstention"]
  end
  C --> E
  F -.-> G["Offline scoring against gold JSON"]
```

## Rebuild

From the checkout root, use Python 3.10+ and a new path. Both commands verify SHA-256.

```sh
python3 -B competition/precise/training/generate.py --out ../precise.jsonl
python3 -B competition/precise/training/generate.py --check ../precise.jsonl
```

## Fine-tune

The [recipe](training/train.yaml) needs prepared data with a `length` column. Mount it at `/inputs/chat` and the pinned base at `/models/base`. Keep checkpoint 216.

```sh
work=$(mktemp -d /tmp/halo-sft-XXXXXXXX) && halo launch sft competition/precise/training/train.yaml -- --output_dir="$work/run"
```

## Reproduce from the Hub

In a clean Halo image, set `TRAIN_ID` from `finetune.dataset` and `TRAIN_COMMIT` from `extra.train_revision` in the [manifest](../submission.yaml). Fetch the prepared Arrow split. The default contains raw chats.

```sh
set -eu
work=$(mktemp -d /tmp/precise-XXXXXXXX)
export HF_HOME="$work/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
python - "$TRAIN_ID" "$TRAIN_COMMIT" "$work" <<'PYTHON'
import hashlib, re, sys
from pathlib import Path
from huggingface_hub import snapshot_download

repo, revision, work = sys.argv[1:]
if not re.fullmatch("[0-9a-f]{40}", revision):
    raise SystemExit("Expected a pinned training dataset revision")
snapshot_download(repo, repo_type="dataset", revision=revision, token=False,
                  allow_patterns=["chat/**"], local_dir=work)
arrow = Path(work) / "chat/train/data-00000-of-00001.arrow"
if hashlib.sha256(arrow.read_bytes()).hexdigest() != "528ea9b45a536904211bef50c4c66de8561883a204b619df741714c2772b552f":
    raise SystemExit("Training split differs from the measured run")
PYTHON
halo launch sft competition/precise/training/train.yaml -- --model_name_or_path=google/gemma-4-E4B-it --dataset="$work/chat" --output_dir="$work/run"
```

[Tests](tests/test_training.py) · [Evaluation](evaluation.md) · [Recorded runs](results.json)
