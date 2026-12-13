# Evaluate Precise

Fresh scores the fraction of documents with four correct answers (`mean.complete_family`). Each command runs one checkpoint at seeds 42, 43 and 44.

## Results

| Measure | Untuned Gemma | Precise |
| --- | ---: | ---: |
| Fresh, correct answers | 201/288 | 239/288 |
| False abstentions | 31/216 | 23/216 |
| Unsupported answers | 3/72 | 7/72 |
| Blind test, correct answers | 111/128 | 118/128 |

All three greedy runs matched. An earlier Fresh run scored 31 and 44 complete documents respectively. The shift remains unexplained.

[Retention](results.json) used 50 GSM8K and 50 ARC-Challenge questions with thinking off.

## Public evaluation

Use the submitted checkout for both models. The upstream commit lacks the judge. Run Halo 1.3.1 with Transformers 5.26.0 on one H200.

```sh
python -B -m competition.precise.evaluate --model base
python -B -m competition.precise.evaluate --model precise
```

The [launcher](evaluate.py) reads `finetune.eval_data` and `finetune.checkpoint` from the [manifest](../submission.yaml). Missing 40-character commits in `extra.eval_revision` or `extra.adapter_revision` stop the Precise run before download. Base uses the pinned Gemma revision.

## Local evaluation

Set the three paths to local snapshots as in the original run. Use `--model base` for the control.

```bash
python -B -m judge --suite fresh --data "$EVAL_DIR/fresh.jsonl" --base-dir "$BASE_DIR" --model "$ADAPTER_DIR"
python -B -m judge --suite fresh --data "$EVAL_DIR/fresh.jsonl" --check-data
python -B -m unittest judge.test_judge
```

## Scoring

| File at dataset root | Documents | Questions | LoRA |
| --- | ---: | ---: | --- |
| `fresh.jsonl` | 72 | 288 | Merged in memory |
| `concise.jsonl` | 10 | 40 | Unmerged |
| `hard.jsonl` | 12 | 48 | Unmerged |

Use the filename stem for `--suite`. Report the Federal Register sets separately. They share sources located by Tavily and captured by Firecrawl.

The judge verifies [data](../../judge/scoring.py), [model files](../../judge/artifacts.py) and [input tokens](../../judge/gemma.py) before inference. Keep both adapter files unchanged.

### Decoding

Stock template, thinking on, greedy BF16, left padding, batch 16, up to 1,536 new tokens. Stop IDs are 1, 50 and 106. Fresh rejects stray control tokens. Register decoding skips special tokens.

### JSON

The [parser](../../judge/strict.py) accepts one JSON object with optional fences. The decision must match exactly. Scoring ignores case and extra whitespace in the value, revision and section. Abstentions require three nulls. Invalid output fails. `literal_joint` compares fields directly.

### Output

The judge prints aggregate JSON and saves `report.json` in a temporary directory. Set `--out-dir` to a new path outside the checkout. Compare data, token and base hashes across runs.
