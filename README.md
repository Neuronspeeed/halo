# Precise

I trained Gemma 4 E4B-it on 1,728 synthetic questions with Halo 1.3.1. The final adapter uses rank-16 LoRA and supervised fine-tuning only.

Precise finds the rule in force on a given date. It returns the value, revision and section in JSON or abstains if the record is missing.

[Training](competition/precise/README.md) · [Evaluation](competition/precise/evaluation.md) · [Experiments](competition/precise/experiments.md) · [Submission](competition/SUBMISSION.md)

## 15 experiments

### Training and RL

- [Offline GRPO](competition/precise/experiments.md#offline-grpo) · +2 correct answers, −6 complete pairs (inconclusive).
- [Counterfactual training](competition/precise/experiments.md#counterfactual-training) · +6 documents at both seeds (inconclusive).
- [General replay](competition/precise/experiments.md#general-replay) · Same retention, 7 fewer exact policy answers.
- [Preference mining](competition/precise/experiments.md#preference-mining) · No usable pairs for citation or extraction errors.
- [Weight interpolation](competition/precise/experiments.md#weight-interpolation) · 4/24 new cases correct vs 16/24 for untuned Gemma.

### Reasoning and data

- [Native reasoning](competition/precise/experiments.md#native-reasoning) · 0/48 valid outputs at 1,792 tokens.
- [Resolution notes](competition/precise/experiments.md#resolution-notes) · Neither approach solved a full document (0/32).
- [Sampling bias](competition/precise/experiments.md#sampling-bias) · 50/84 prefix prompts failed four times.

### Citations and extraction

- [Citation order](competition/precise/experiments.md#citation-order) · Reversing IDs cut correct citations from 82/96 to 18/96.
- [Explicit role labels](competition/precise/experiments.md#explicit-role-labels) · 23 more correct citations, 3 more unsupported answers.
- [Randomized legends](competition/precise/experiments.md#randomized-legends) · 122/128 pairs correct, tied with untuned Gemma.
- [Answer boundaries](competition/precise/experiments.md#answer-boundaries) · 19 more correct pairs, 7 fewer correct policy answers.

### Retrieval and dates

- [Deterministic dates](competition/precise/experiments.md#deterministic-dates) · 68 more correct answers on 192 questions.
- [Compact decisions](competition/precise/experiments.md#compact-decisions) · 168/256 vs 84/256 for direct JSON. Untuned Gemma scored 180/256.
- [BlitzRank](competition/precise/experiments.md#blitzrank) · 27% fewer comparisons, same accuracy, no speedup.

## Results

I chose Precise after it solved 13 more documents than untuned Gemma on Fresh. Each document requires four correct answers.

| Test | Unit | Gemma 4 E4B-it | Precise |
| --- | --- | ---: | ---: |
| Fresh · development | Documents | 29/72 | **42/72** |
| Blind confirmation · synthetic | Documents | 22/32 | 25/32 |
| 2024 CFR · Title 36, Chapter XII | Questions | 64/96 | 76/96 |
| 2026 Federal Register · concise | Questions | 37/40 | 37/40 |
| 2026 Federal Register · hard | Questions | 39/48 | 36/48 |
| GSM8K and ARC-Challenge | Questions | 53/100 | 53/100 |

The blind test was inconclusive (paired 95% interval, −6.25 to +25 percentage points). [Run records](competition/precise/results.json)

On Fresh, false abstentions fell from 31 to 23. Unsupported answers rose from 3 to 7.

## Run the tests

CPU, Python 3.10+ and PyYAML.

```sh
python3 -B -m unittest -q \
  competition.precise.tests.test_training \
  competition.precise.tests.test_evaluate \
  judge.test_judge
```

## Halo competition

- **2026-12-09 — Halo 1.3.1.** Evaluation image `public.ecr.aws/whitecircle/halo:hopper-1.3.1`.

[Rules](https://github.com/whitecircle/halo/blob/f46dfdbb0bd1217101ed308fd449485d0602d01e/README.md) · [License](https://github.com/whitecircle/halo/blob/f46dfdbb0bd1217101ed308fd449485d0602d01e/LICENSE)

### Tracks

[Submission](competition/SUBMISSION.md) · [ft-gemma](https://github.com/whitecircle/halo/blob/f46dfdbb0bd1217101ed308fd449485d0602d01e/README.md#tracks) with Modal and Firecrawl.

### Measuring an optimization

[Halo performance benchmarks](https://github.com/whitecircle/halo/blob/f46dfdbb0bd1217101ed308fd449485d0602d01e/README.md#measuring-an-optimization) measure runtime. Precise measures accuracy.
