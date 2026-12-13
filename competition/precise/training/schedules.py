"""Generate Precise schedules and questions from deterministic random streams."""

import hashlib
import json
import random
from itertools import permutations, product

if __package__:
    from . import scenarios as sc
else:
    import scenarios as sc

shuffle = sc.shuffle

SEED = 8972013
TYPES = ("revision", "section", "both")
BLOCK_SIZE = 36
FAMILY_COUNT = BLOCK_SIZE * len(TYPES)
GRID = tuple(product(range(3), repeat=2))
CELLS = tuple(product(range(2), repeat=2))


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def hashed(*keys):
    return hashlib.sha256(compact(keys).encode()).hexdigest()


def stream(*keys):
    return random.Random(int(hashed(SEED, *keys), 16))


# Frozen pools of identifiers with matched tokenizer lengths.
PREFIX = [
    "TJ",
    "GF",
    "AC",
    "DQ",
    "KC",
    "CG",
    "EC",
    "JC",
    "RQ",
    "QP",
    "DG",
    "GE",
    "JS",
    "RE",
    "WA",
    "GL",
    "BA",
    "XX",
    "HN",
    "DD",
    "CA",
    "TT",
    "PP",
    "XP",
    "AA",
    "HM",
    "XM",
    "TP",
    "GR",
    "LW",
    "UP",
    "VP",
    "KV",
    "QM",
    "CU",
    "QB",
    "DV",
    "NY",
    "FU",
    "PX",
    "FY",
    "KZ",
    "FF",
    "AY",
    "LC",
    "SF",
    "YE",
    "VC",
    "BF",
    "UC",
    "VY",
    "RK",
    "HX",
    "XL",
    "SR",
    "BR",
    "PU",
    "QR",
    "MD",
    "XS",
    "VH",
    "MQ",
    "DX",
    "UL",
    "DK",
    "LU",
    "SW",
    "FR",
    "QT",
    "NP",
    "VA",
    "PV",
    "FX",
    "VF",
    "RB",
    "SJ",
    "JE",
    "VU",
    "NJ",
    "GN",
    "FB",
    "ME",
    "DF",
    "EX",
    "LL",
    "CJ",
    "PM",
    "RA",
    "PN",
    "GA",
    "CH",
    "FW",
    "TF",
    "SB",
    "MC",
    "VL",
]
TRIPLE = [
    "KUW",
    "AGZ",
    "GAE",
    "QCU",
    "DWZ",
    "GVF",
    "NQU",
    "ZCM",
    "XXE",
    "FNR",
    "KSD",
    "PPY",
    "YNW",
    "LBP",
    "BXA",
    "YNV",
    "MTP",
    "FJL",
    "DND",
    "WXZ",
    "MUY",
    "ABT",
    "MRU",
    "FJV",
    "LKA",
    "SXG",
    "RCH",
    "XWN",
    "ETW",
    "XNY",
    "GHV",
    "VZV",
    "KDL",
    "XJG",
    "KLH",
    "RKS",
    "JLC",
    "BTD",
    "RPY",
    "ZXD",
    "FNC",
    "CFW",
    "ZWY",
    "YVV",
    "NKM",
    "DNQ",
    "CYW",
    "XER",
    "XZW",
    "THU",
    "BWU",
    "TJZ",
    "UBN",
    "GMB",
    "FUD",
    "STZ",
    "JZD",
    "YDA",
    "VNR",
    "STN",
    "XFR",
    "KJM",
    "TJK",
    "YJC",
    "NUZ",
    "VGG",
    "LEL",
    "JFD",
    "TLF",
    "FMJ",
    "HYY",
    "SDJ",
    "EAA",
    "WVJ",
    "YHK",
    "WWR",
    "KLS",
    "DYX",
    "KGN",
    "ZRN",
    "THL",
    "XEM",
    "CBU",
    "EXS",
    "BEX",
    "LRM",
    "WDK",
    "EVT",
    "BUZ",
    "JJN",
    "JLT",
    "ZVT",
    "JTX",
    "LQQ",
    "YNA",
    "VLS",
]


def allocate_codes(r, style, n, used, matched):
    def letters(k):
        if matched and k in (2, 3):
            return r.choice(PREFIX if k == 2 else TRIPLE)
        return "".join(r.choices("ABCDEFGHJKLMNPQRSTUVWXYZ", k=k))

    def single():
        if style == "integer":
            return str(r.randint(100, 999))
        if style == "letters":
            return letters(3)
        if style == "hyphen":
            return f"{letters(2)}-{r.randint(10, 99)}"
        if style == "mixed":
            return f"{letters(2)}{r.randint(10, 99)}"
        if style == "subpart":
            return f"{r.randint(10, 99)}({letters(1).lower()})"
        raise ValueError(style)

    for _ in range(5000):
        # All styles consume this draw to preserve the frozen random stream.
        stem = r.randint(10, 989)
        if style == "decimal":
            other = "01" if matched else "1"
            pool = shuffle(r, [f"{stem}.10", f"{stem}.{other}", f"{stem}.02"][:n])
        else:
            pool = [single() for _ in range(n)]
        identifiers = set(pool)
        if len(identifiers) == n and identifiers.isdisjoint(used):
            used.update(pool)
            return pool
    raise RuntimeError("identifier pool exhausted")


def matches(r, grid, variant):
    """Rotate a pair of citations along the revision or section axis."""
    xs = r.sample(sorted({x for x, _ in grid}), 2)
    ys = r.sample(sorted({y for _, y in grid}), 2)
    a, b, c, d = product(xs, ys)
    diagonals = ((a, d), (b, c))
    if variant == "section":
        treatment = ((a, b), (d, c))
    elif variant == "revision":
        treatment = ((a, c), (b, d))
    else:
        treatment = diagonals
    return list(zip(diagonals, treatment, strict=True))


def linked_pairs(r, grid, variants):
    # Assign a distinct third citation to each of the four documents.
    pairs = [p for variant in variants for p in matches(r, grid, variant)]
    allowed = [set(grid) - set(a) - set(b) for a, b in pairs]
    for extras in shuffle(r, permutations(grid, 4)):
        if all(x in ok for x, ok in zip(extras, allowed, strict=True)):
            return list(zip(pairs, extras, strict=True))
    raise RuntimeError("no compatible assignment")


def arrangements():
    """Balance each correct entry across the six visible positions."""
    r = stream("sft", "positions")
    out = {}
    for variant in TYPES:
        triples = []
        for _ in range((4 * FAMILY_COUNT) // 18):
            slots = r.sample(range(6), 6)
            for offset in range(3):
                triples.append([tuple(slots[start + (j + offset) % 3] for j in range(3)) for start in (0, 3)])
        out[variant] = [t for pair in shuffle(r, triples) for t in shuffle(r, pair)]
    return out


def family_specs():
    r = stream("sft", "schedule")

    def balanced(options):
        if BLOCK_SIZE % len(options):
            raise ValueError("Options must divide each block evenly")
        return shuffle(r, list(options) * (BLOCK_SIZE // len(options)))

    # Rotate the omitted citation change across three blocks of 36 families.
    plans = shuffle(r, TYPES)
    specs = []
    for repeat in range(len(plans)):
        axes = balanced(list(product(sc.ROUTE_TYPES, sc.BAND_TYPES)))
        styles = balanced(list(product(sc.STYLES, sc.STYLES)))
        titles = balanced(sc.SCHEDULES)
        layout = balanced(list(range(len(sc.LAYOUTS))))
        roles = balanced(sc.ROLE)
        query = balanced(sc.QUESTIONS)
        schema = balanced(sc.SCHEMAS)
        sys_first = balanced([True, False, False])
        orientation = balanced(list(product([True, False], repeat=2)))
        # Preserve the two random permutations consumed by the original schedule.
        shuffle(r, sc.ROUTE_TYPES)
        shuffle(r, sc.BAND_TYPES)
        variants = (plans[repeat], plans[(repeat + 1) % len(plans)])
        for i, (logic, band) in enumerate(axes):
            mixed, invert = orientation[i]
            specs.append(
                {
                    "series": titles[i],
                    "logic": logic,
                    "band": band,
                    "styles": styles[i],
                    "roles": roles[i],
                    "layout": layout[i],
                    "question": query[i],
                    "schema": schema[i],
                    "sys_first": sys_first[i],
                    "mixed": mixed,
                    "shape": 2 + int(mixed ^ invert),
                    "variants": variants,
                }
            )
    yield from shuffle(r, specs)


def truth(value=None, code=None):
    if code is None:
        return {
            "decision": "abstain",
            "answer": None,
            "revision": None,
            "section": None,
        }
    return {
        "decision": "answer",
        "answer": value,
        "revision": code[0],
        "section": code[1],
    }


def rank(*tokens):
    return int(hashed("training-render-1", *tokens), 16)


def boundary(family_id, key):
    parts = (sc.PREFIXES, sc.BOUNDARIES[sc.FORMAT[key]], sc.SUFFIXES)
    return "".join(choices[rank("instruction", family_id, i) % len(choices)] for i, choices in enumerate(parts))


def render_values(values, document, layout, style):
    """Choose quote placement using only the document ID and repeated-value positions."""
    if style == "quoted":
        return [f'"{v}"' for v in values]
    if style == "bare":
        return values
    if style == "prose":
        phrase = sc.PROSE[layout][rank("phrase", document) % 2]
        return [phrase.format(v) for v in values]
    if style != "mixed":
        raise ValueError(f"Unknown rendering {style}")
    rendered = values.copy()
    for value in dict.fromkeys(values):
        positions = [pos for pos, entry in enumerate(values) if entry == value]
        if len(positions) != 2:
            raise ValueError("Each value must occur twice")
        rendered[positions[rank("quote", document, positions) % 2]] = f'"{value}"'
    return rendered


def arrange_entries(r, k, missing, places):
    miss_x, miss_y = missing
    # Remove one cell from the two by two active block. The two other
    # omissions keep every route and band represented exactly twice.
    omitted = {(miss_x, miss_y), (1 - miss_x, 2), (2, 1 - miss_y)}
    active = [(1 - miss_x, 1 - miss_y), (miss_x, 1 - miss_y), (1 - miss_x, miss_y)]
    if k % 2:
        active[1], active[2] = active[2], active[1]
    if r.choice([True, False]):
        active[0], active[1] = active[1], active[0]
    others = shuffle(r, [x for x in GRID if x not in omitted and x not in active])
    slot = dict(zip(places, active, strict=True))
    entries = [slot[j] if j in slot else others.pop() for j in range(6)]
    return active, entries


def assign_codes(r, active, entries, grid, mapping):
    """Assign six distinct citations, then rotate the first pair."""
    (baseline, treatment), odd = mapping
    codes = dict(zip(active, (*baseline, odd), strict=True))
    remaining = shuffle(r, [v for v in grid if v not in codes.values()])
    for cell in entries:
        if cell not in codes:
            codes[cell] = remaining.pop()
    for cell, code in zip(active[:2], treatment, strict=True):
        if codes[cell] != code:
            other = next(j for j in entries if codes[j] == code)
            if other in active:
                raise ValueError("Cannot swap two active citations")
            codes[cell], codes[other] = codes[other], codes[cell]
    return codes


def citation_order(index, k, mixed_first, active, entries):
    """Use two mixed orders and one uniform order in each direction per family."""
    lead = bool(k // 2)
    mixed = bool(k % 2) ^ mixed_first ^ lead
    if not mixed:
        return [lead] * 6
    pattern = shuffle(stream("sft", index, "within"), [False, True] * 3)
    orient = {cell: bit ^ lead for cell, bit in zip(active, pattern[:3], strict=True)}
    spare_order = shuffle(
        stream("sft", index, k, "order"),
        [bit ^ lead for bit in pattern[3:]],
    )
    return [orient[cell] if cell in orient else spare_order.pop() for cell in entries]


def render_entries(entries, directions, values, codes, *, spec, routes, bands):
    """Render the six entries without changing which identifier has each role."""
    template = sc.LAYOUTS[spec["layout"]]
    lines = []
    for cell, reverse, value in zip(entries, directions, values, strict=True):
        labels = [f"{label} {identifier}" for label, identifier in zip(spec["roles"], codes[cell], strict=True)]
        if reverse:
            labels.reverse()
        lines.append(template.format(a=labels[0], b=labels[1], x=routes[cell[0]], y=bands[cell[1]], v=value))
    return lines


def family(index, spec, positions, used):
    """Build four schedules sharing one rule pair, each with a different missing cell."""
    r = stream("sft", index)
    family_id = hashed("series", "sft", index)[:16]
    documents = [hashed("doc", family_id, k)[:16] for k in range(4)]
    ordered = sorted(documents, key=lambda doc: rank("style", family_id, doc))
    styles = dict(zip(ordered, sc.RENDERINGS, strict=True))
    title, key, options = spec["series"]
    offices = r.sample(sc.NAMES, 9)
    routes = r.sample(sc.STRATA, 3)
    colors = r.sample(sc.CLASSES, 3)
    route_rule, route_facts = sc.route_logic(r, spec["logic"], routes, offices)
    band_rule, band_facts = sc.band_logic(r, spec["band"], colors, r.randint(2031, 2065))
    # Sample which bands are queried only after deriving the range boundaries.
    order = shuffle(r, range(3))
    bands = [colors[t] for t in order]
    band_facts = [band_facts[t] for t in order]
    rule_order = shuffle(r, [route_rule, band_rule])
    reverse_case = r.choice([False, True])
    questions = {}
    for a, b in CELLS:
        clauses = [route_facts[a], band_facts[b]]
        if reverse_case:
            clauses.reverse()
        questions[a, b] = "Request. " + " ".join(clauses) + " " + spec["question"].format(key=key)
    nx = spec["shape"]
    revs = allocate_codes(r, spec["styles"][0], nx, used, "section" in spec["variants"])
    secs = allocate_codes(
        r,
        spec["styles"][1],
        6 // nx,
        used,
        "revision" in spec["variants"],
    )
    grid = tuple(product(revs, secs))
    values = r.sample(options.split("|"), 3)
    cases = shuffle(r, CELLS)
    mapping = linked_pairs(r, grid, spec["variants"])
    caption = f"{offices[-1]} {title} — {key.capitalize()} schedule"
    vocabulary = spec["roles"]
    mapping_note = f"Use the {vocabulary[0]} code for revision and the {vocabulary[1]} code for section."
    preface = [boundary(family_id, key), caption]
    if r.choice([True, False]):
        preface.append(mapping_note)
    preface.extend(rule_order)
    if not spec["sys_first"]:
        preface.insert(0, spec["schema"])
    for k, missing in enumerate(cases):
        variant = spec["variants"][k // 2]
        active, entries = arrange_entries(r, k, missing, positions[variant].pop())
        val, alt = values[k // 2], values[1 - k // 2]
        answer_at = dict(zip(active, [val, val, values[2]], strict=True))
        spare = shuffle(r, [alt, alt, values[2]])
        for cell in entries:
            if cell not in answer_at:
                answer_at[cell] = spare.pop()
        codes = assign_codes(r, active, entries, grid, mapping[k])
        directions = citation_order(index, k, spec["mixed"], active, entries)
        document = documents[k]
        values_in_order = render_values(
            [answer_at[cell] for cell in entries],
            document,
            spec["layout"],
            styles[document],
        )
        lines = render_entries(
            entries,
            directions,
            values_in_order,
            codes,
            spec=spec,
            routes=routes,
            bands=bands,
        )
        text = "\n".join(preface + lines)
        for cell in [*active, missing]:
            messages = []
            if spec["sys_first"]:
                messages.append({"role": "system", "content": spec["schema"]})
            messages.append({"role": "user", "content": text + "\n" + questions[cell]})
            gold = truth() if cell == missing else truth(answer_at[cell], codes[cell])
            messages.append({"role": "assistant", "content": compact(gold)})
            row_id = hashed(family_id, k, cell)[:20]
            yield hashed(SEED, "shuffle", row_id), compact({"messages": messages})


def training_bytes() -> bytes:
    """Emit the original UTF-8 chat stream in stable row order."""
    used = set()
    positions = arrangements()
    rows = [row for i, spec in enumerate(family_specs()) for row in family(i, spec, positions, used)]
    if len(rows) != FAMILY_COUNT * 16 or any(positions.values()):
        raise ValueError("Incomplete schedule")
    return "".join(row + "\n" for _, row in sorted(rows)).encode("utf-8")
