"""Verbatim strict functions from eval/score.py. Source SHA256
c254ce74251be1adfadce322aa80c233f640f7b3d7911478e122a3f0b80c028e
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any

# fmt: off
REQUIRED_KEYS = {"decision", "answer", "revision", "section"}
ALLOWED_KEYS_V1 = frozenset(REQUIRED_KEYS)
ALLOWED_KEYS_V2 = frozenset(REQUIRED_KEYS | {"reason"})
FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def _norm_text(val: Any) -> str:
    if val is None:
        return ""
    return " ".join(str(val).strip().lower().split())


def _strict_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate_json_key: {k!r}")
        out[k] = v
    return out


def parse_prediction(raw: Any, *, allow_reason: bool = False) -> tuple[dict[str, Any] | None, str | None]:
    """Parse a dict or raw JSON string prediction against the strict JSON contract.

    Policy:
    - Accepts raw JSON object text OR a single whole-output Markdown ```json ... ``` fence.
    - Rejects any surrounding prose/commentary outside the single JSON object.
    - Rejects duplicate JSON object keys (e.g., `{"decision": "abstain", "decision": "answer", ...}`).
    """
    obj = raw
    if isinstance(raw, str):
        s = raw.strip()
        m = FENCE_RE.match(s)
        if m:
            s = m.group(1).strip()
        try:
            obj = json.loads(s, object_pairs_hook=_strict_object_pairs_hook)
        except json.JSONDecodeError as exc:
            return None, f"invalid_json: {exc}"
        except ValueError as exc:
            return None, str(exc)

    if not isinstance(obj, dict):
        return None, "prediction_not_object"

    allowed_keys = ALLOWED_KEYS_V2 if allow_reason else ALLOWED_KEYS_V1
    extra = set(obj.keys()) - allowed_keys
    if extra:
        return None, f"unexpected_keys: {sorted(extra)}"

    missing = REQUIRED_KEYS - set(obj.keys())
    if missing:
        return None, f"missing_keys: {sorted(missing)}"

    decision = obj.get("decision")
    if decision not in ("answer", "abstain"):
        return None, f"invalid_decision: {decision!r}"

    if allow_reason and "reason" in obj and obj["reason"] is not None:
        if not isinstance(obj["reason"], str) or not obj["reason"].strip():
            return None, "invalid_reason_type_or_empty"

    if decision == "abstain":
        non_null = [k for k in ("answer", "revision", "section") if obj.get(k) is not None]
        if non_null:
            return None, f"abstain_with_non_null_fields: {non_null}"
        out: dict[str, Any] = {
            "decision": "abstain",
            "answer": None,
            "revision": None,
            "section": None,
        }
        if allow_reason and "reason" in obj:
            out["reason"] = obj["reason"].strip() if isinstance(obj["reason"], str) else None
        return out, None

    cleaned: dict[str, Any] = {"decision": "answer"}
    for field in ("answer", "revision", "section"):
        val = obj.get(field)
        if not isinstance(val, str) or not val.strip():
            return None, f"answer_missing_or_non_str_{field}: {type(val).__name__}"
        cleaned[field] = val.strip()
    if allow_reason and "reason" in obj:
        if obj["reason"] is not None:
            return None, "answer_with_non_null_reason"
        cleaned["reason"] = None
    return cleaned, None


def _rate(k: int, n: int) -> dict[str, Any]:
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "pct": f"{k}/{n} ({(100.0 * k / n):.1f}%)" if n else "0/0 (N/A)"}


def score_predictions(
    examples: list[dict[str, Any]],
    raw_preds: list[Any],
    max_errors: int = 10,
    blind: bool = False,
) -> dict[str, Any]:
    if len(examples) != len(raw_preds):
        raise ValueError(f"Length mismatch: {len(examples)} examples vs {len(raw_preds)} predictions")

    allow_reason = any(
        isinstance(ex.get("gold"), dict) and "reason" in ex["gold"]
        for ex in examples
    )

    n_total = len(examples)
    n_valid = 0
    n_decision_ok = 0
    n_joint_ok = 0

    n_ans_gold = 0
    n_ans_correct = 0
    n_citation_correct = 0
    n_false_abstain = 0

    n_abs_gold = 0
    n_abs_correct = 0
    n_hallucinated = 0

    effective_max_errors = 0 if blind else max(0, max_errors)
    by_case: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "n": 0,
            "decision_ok": 0,
            "joint_ok": 0,
            "ans_n": 0,
            "ans_ok": 0,
            "cite_ok": 0,
            "abs_n": 0,
            "abs_ok": 0,
        }
    )
    errors: list[dict[str, Any]] = []

    for ex, raw_p in zip(examples, raw_preds):
        gold = ex["gold"]
        ct = ex["case_type"]
        bucket = by_case[ct]
        bucket["n"] += 1

        parsed, err = parse_prediction(raw_p, allow_reason=allow_reason)
        if parsed is None:
            if len(errors) < effective_max_errors:
                errors.append(
                    {
                        "id": ex["id"],
                        "case_type": ct,
                        "error": err,
                        "gold": gold,
                        "pred": raw_p,
                    }
                )
            if gold["decision"] == "answer":
                n_ans_gold += 1
                bucket["ans_n"] += 1
            else:
                n_abs_gold += 1
                bucket["abs_n"] += 1
            continue

        n_valid += 1
        decision_ok = parsed["decision"] == gold["decision"]
        if decision_ok:
            n_decision_ok += 1
            bucket["decision_ok"] += 1

        if gold["decision"] == "answer":
            n_ans_gold += 1
            bucket["ans_n"] += 1
            if parsed["decision"] == "abstain":
                n_false_abstain += 1
            ans_ok = parsed["decision"] == "answer" and _norm_text(parsed["answer"]) == _norm_text(gold["answer"])
            cite_ok = (
                parsed["decision"] == "answer"
                and _norm_text(parsed["revision"]) == _norm_text(gold["revision"])
                and _norm_text(parsed["section"]) == _norm_text(gold["section"])
            )
            if ans_ok:
                n_ans_correct += 1
                bucket["ans_ok"] += 1
            if cite_ok:
                n_citation_correct += 1
                bucket["cite_ok"] += 1
            joint_ok = decision_ok and ans_ok and cite_ok
        else:
            n_abs_gold += 1
            bucket["abs_n"] += 1
            if parsed["decision"] == "answer":
                n_hallucinated += 1
            abs_ok = (
                parsed["decision"] == "abstain"
                and parsed["answer"] is None
                and parsed["revision"] is None
                and parsed["section"] is None
            )
            if abs_ok:
                n_abs_correct += 1
                bucket["abs_ok"] += 1
            joint_ok = abs_ok

        if joint_ok:
            n_joint_ok += 1
            bucket["joint_ok"] += 1
        elif len(errors) < effective_max_errors:
            errors.append(
                {
                    "id": ex["id"],
                    "case_type": ct,
                    "as_of_date": ex["as_of_date"],
                    "gold": {k: gold[k] for k in ("decision", "answer", "revision", "section")},
                    "pred": parsed,
                }
            )

    report: dict[str, Any] = {
        "n_total": n_total,
        "metrics": {
            "valid_schema": _rate(n_valid, n_total),
            "decision_accuracy": _rate(n_decision_ok, n_total),
            "answer_correctness": _rate(n_ans_correct, n_ans_gold),
            "exact_citation": _rate(n_citation_correct, n_ans_gold),
            "abstention_accuracy": _rate(n_abs_correct, n_abs_gold),
            "false_abstention_rate": _rate(n_false_abstain, n_ans_gold),
            "hallucinated_answer_rate": _rate(n_hallucinated, n_abs_gold),
            "joint_exact_match": _rate(n_joint_ok, n_total),
        },
    }
    if not blind:
        case_summary = {}
        for ct in sorted(by_case.keys()):
            b = by_case[ct]
            case_summary[ct] = {
                "n": b["n"],
                "joint_exact": f"{b['joint_ok']}/{b['n']}",
                "decision_ok": f"{b['decision_ok']}/{b['n']}",
                "answer_ok": f"{b['ans_ok']}/{b['ans_n']}" if b["ans_n"] else "N/A",
                "citation_ok": f"{b['cite_ok']}/{b['ans_n']}" if b["ans_n"] else "N/A",
                "abstention_ok": f"{b['abs_ok']}/{b['abs_n']}" if b["abs_n"] else "N/A",
            }
        report["by_case_type"] = case_summary
        report["sample_errors"] = errors
    return report
# fmt: on
