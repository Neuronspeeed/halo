# Experiments

The [final adapter](training/train.yaml) uses supervised fine-tuning and returns JSON directly. Controls vary by experiment.

[Training](#training-and-reinforcement-learning) · [Reasoning](#reasoning-and-data-quality) · [Citations](#citation-and-extraction) · [Retrieval](#record-selection-and-retrieval)

## Training and reinforcement learning

### Offline GRPO

I tested GRPO on adapter B. A pair needs two correct answers.

| Metric | Before | After |
| --- | ---: | ---: |
| Correct answers, thinking on | 93/300 | 95/300 |
| Complete pairs, thinking on | 34/150 | 28/150 |
| Complete pairs, thinking off | 6/150 | 5/150 |

With thinking on, the change in pair accuracy was inconclusive (95% interval, −9.3 to +1.3 percentage points).

### Counterfactual training

Switch varied one field, the requested text span and whether evidence was present. It solved six more documents than Precise out of 48 at each seed (1209 and 2718). The template test missed its preset threshold (p = 0.0645).

### General replay

Adding 192 verified responses matched Precise on retention (53/100). Exact policy answers fell from 29/72 to 22/72.

### Preference mining

Harder layouts raised the number of groups with mixed rewards from 24/144 to 62/144. Neither layout produced usable pairs for span or citation errors.

### Weight interpolation

A 50/50 blend of untuned Gemma and v10 beat Gemma on familiar cases (96/112 vs 92/112) and lost on new ones (4/24 vs 16/24).

## Reasoning and data quality

### Native reasoning

At 1,792 tokens the model finished reasoning on 22/48 prompts, up from 4/48 at 1,344. No answer passed validation.

### Resolution notes

With the same two-turn prompt, Resolve and Direct each solved 0/32 documents. This test excluded Precise.

### Sampling bias

Across six shards, four attempts yielded no correct answer for 50/84 prompts requiring an exact prefix and 4/276 other prompts.

## Citation and extraction

### Citation order

Reversing the IDs cut correct citations from 82/96 to 18/96. Precise swapped revision and section 68 times.

### Explicit role labels

Labeling IDs first improved section-first citations from 6/32 to 29/32. Unsupported answers rose from 9/64 to 12/64.

### Randomized legends

With randomized roles, the new adapter and untuned Gemma each solved 122/128 pairs. Precise solved 98/128.

### Answer boundaries

Specifying when to copy a property or a full name raised correct pairs from 1/32 to 20/32. The same instruction cost seven correct answers on 108 earlier policy questions.

## Record selection and retrieval

### Deterministic dates

Choosing the applicable record by date raised Precise from 39/192 to 107/192 on identical extractions. Copying fields verbatim added no gain.

### Compact decisions

Gemma identified roles, date priority and the answer span. Code resolved dates and copied fields.

| Method | Correct |
| --- | ---: |
| Precise, direct JSON | 84/256 |
| Precise, compact decisions | 168/256 |
| Precise, limited to eight choices | 168/256 |
| Untuned Gemma, compact decisions | 180/256 |

### BlitzRank

With 16 records per query, [BlitzRank](https://github.com/ContextualAI/BlitzRank/tree/076018cf6153608203029e29562c36f50273b348/blitzrank/engine/algorithms/tournament_graph) used 279 comparisons against 384 for sliding windows. Both answered 38/64 correctly. Neither was faster.

The [release judge](evaluation.md) scores Fresh and the Federal Register sets. Other results come from earlier experiments.
