# Precise

- Track: `ft-gemma`
- Model: `google/gemma-4-E4B-it`
- Best-use tracks: Modal and Firecrawl
- Team lead: @Neuronspeeed
- Branch of the public fork that holds the final code: `precise-release`

[Writeup and demo](https://huggingface.co/spaces/NeuronSpeed/precise-demo) · [X announcement](https://x.com/neuronspeeed/status/2132213775507812770)

## Method

I trained a [rank-16 LoRA adapter](precise/README.md) on 1,728 synthetic questions with varied wording and answer boundaries. Precise extracts the value and cites the governing rule.

Hugging Face Jobs ran Halo training. Modal ran evaluations. Firecrawl captured regulatory excerpts.

## Result

Precise gained 18.06 percentage points on Fresh, the open development set. Each document requires four correct answers.

| Evaluation seed | Base documents | Precise documents | Base responses | Precise responses |
| --- | ---: | ---: | ---: | ---: |
| 42 | 29/72 | 42/72 | 201/288 | 239/288 |
| 43 | 29/72 | 42/72 | 201/288 | 239/288 |
| 44 | 29/72 | 42/72 | 201/288 | 239/288 |

[Three passes](precise/results.json) used one adapter (seed 1209), merged in memory. Both models ran in one job on separate H200s with BF16, thinking on, greedy decoding, batch 16 and a 1,536-token limit.

## Reproduce

Use the [submitted checkout](precise/evaluation.md) with Halo 1.3.1 and `--model base` for the control. The original run used local snapshots. Allow 42 minutes per model plus download time.

```sh
python -B -m competition.precise.evaluate --model precise
```

## Sources

I used [Halo](https://github.com/whitecircle/halo) to fine-tune [Gemma 4 E4B-it](https://huggingface.co/google/gemma-4-E4B-it). [BlitzRank](https://github.com/ContextualAI/BlitzRank/tree/076018cf6153608203029e29562c36f50273b348) ran only in a separate retrieval test.

## Limits

Unsupported answers rose from 3 to 7. Hard Federal Register accuracy fell from 39/48 to 36/48. Blind confirmation was inconclusive (22/32 to 25/32 documents). Earlier Fresh counts were 31/72 and 44/72. The shift remains unexplained.

## Acknowledgment

- Rules read and accepted by: `@Neuronspeeed, 2026-12-12`
