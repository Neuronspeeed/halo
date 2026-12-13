"""Model-independent, strict grading of open evidence questions."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from .strict import _strict_object_pairs_hook, parse_prediction, score_predictions


# File bytes, number of rows, questions per document.
SUITES = {
    "fresh": ("01b3e888bfd748afcf3ae88eda38d0c49ff06023b57c9131b30e49f08591702b", 288, 4),
    "concise": ("85cc9b5beca403ff77a18f14c6293d1c4c9e4a1e5fd3c43899eea6e9d0efa050", 40, 4),
    "hard": ("7c40e03b3f3e751b98df3b7a09c9f119457cc78c252990afe4de5d7993923cc0", 48, 4),
    "instruments": ("401dbcdec1f53a8a3a508b2d1018724b03bb283a3f5d4743cc8fd00b125366d0", 108, 6),
    "records": ("5440532ef89e3d5a46469d7f9c8351d20336fc69e38130f66ad1473181d10f18", 72, 6),
}


_RESTRICTED = re.compile(
    r"^(?:train|test|challenge|triplets?|confirmation|private|sealed|holdout|v5)(?:[_.-]|$)", re.I
)


def require_open(path):
    """Catch accidental use of restricted inputs before opening a file."""
    parts = Path(path).parts
    # macOS places temporary files under its top-level private directory.
    if parts[:2] == ("/", "private") and parts[2:3] in (("var",), ("tmp",)):
        parts = parts[2:]
    if any(_RESTRICTED.match(part) for part in parts):
        raise ValueError("Only open evaluation inputs are accepted")


def suite_spec(suite, data_sha256=None):
    if not re.fullmatch(r"[a-z][a-z0-9_-]*", suite):
        raise ValueError("Use a lowercase open suite name")
    require_open(suite)
    if suite in SUITES:
        if data_sha256 is not None and data_sha256 != SUITES[suite][0]:
            raise ValueError("Cannot override a frozen suite")
        return SUITES[suite]
    if not re.fullmatch("[0-9a-f]{64}", data_sha256 or ""):
        raise ValueError("New open suites require --data-sha256")
    if any(data_sha256 == spec[0] for spec in SUITES.values()):
        raise ValueError("Use the frozen suite name corresponding to these bytes")
    return data_sha256, None, 4


def validate(rows, family_size=4):
    if not rows or family_size not in (4, 6):
        raise ValueError("Expected complete families of four or six questions")
    by_family = defaultdict(list)
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError("Invalid row")
        for key in ("id", "family_id", "case_type", "prompt_user"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Missing or invalid {key}")
        if not isinstance(row.get("gold"), dict) or parse_prediction(row["gold"])[0] is None:
            raise ValueError("Invalid four-field gold")
        by_family[row["family_id"]].append(i)
    for key in ("id", "prompt_user"):
        if len(set(r[key] for r in rows)) != len(rows):
            raise ValueError(f"Repeated {key}")
    if any(len(group) != family_size for group in by_family.values()):
        raise ValueError("Incomplete or oversized family")
    return by_family


def read_suite(path, suite, data_sha256=None):
    """Check exact bytes before parsing. File order is generation order."""
    expected, n, size = suite_spec(suite, data_sha256)
    path = Path(path)
    require_open(path)
    require_open(path.resolve())
    if not path.is_file():
        raise ValueError("Expected a regular evaluation file")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Evaluation data SHA256 mismatch")
    rows = []
    for line in raw.splitlines():
        item = json.loads(line.decode("utf-8"), object_pairs_hook=_strict_object_pairs_hook)
        if not isinstance(item, dict) or ("prompt" in item) == ("prompt_user" in item):
            raise ValueError("Expected exactly one user prompt")
        row = {key: item.get(key) for key in ("id", "family_id", "case_type", "gold")}
        row["prompt_user"] = item.get("prompt_user", item.get("prompt"))
        rows.append(row)
    if n is not None and n != len(rows):
        raise ValueError("Unexpected row count")
    validate(rows, size)
    return rows


def score(rows, visible, *, family_size=4):
    """Score one raw visible completion per question, in the same order."""
    groups = validate(rows, family_size)
    counts, totals = Counter(), Counter()
    correct = []
    for row, raw in zip(rows, visible, strict=True):
        if not isinstance(raw, str):
            raise TypeError("Pass raw completion strings")
        parsed = None
        try:
            parsed, _ = parse_prediction(raw)
            metrics = score_predictions([row], [raw], blind=True)["metrics"]
        except RecursionError:
            # JSON nesting beyond Python's parser limit is invalid, even for abstention.
            metrics = score_predictions([row], [""], blind=True)["metrics"]
        counts["literal_joint"] += int(parsed == row["gold"])
        totals["literal_joint"] += 1
        correct.append(metrics["joint_exact_match"]["k"])
        for name, value in metrics.items():
            counts[name] += value["k"]
            totals[name] += value["n"]
    counts["complete_family"] = sum(all(correct[i] for i in g) for g in groups.values())
    totals["complete_family"] = len(groups)
    return {
        key: dict(k=counts[key], n=n, rate=counts[key] / n if n else None)
        for key, n in totals.items()
    }
