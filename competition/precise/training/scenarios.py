"""Fictional schedules, rule wording and matching requests."""

from datetime import date, timedelta

# Each series uses a distinct context, requested field and set of permissible outcomes.
SCHEDULES = [
    (
        "Repair cooperative",
        "inspection bench",
        "Quartz|Graphite|Zinc|Brass|Mercury Blue|Pewter",
    ),
    (
        "Ceramics exchange",
        "packing grade",
        "Padded|Air cell|Double wall|Cradle|Lined|Foam",
    ),
    ("Cycle depot", "collection bay", "Gate 6|Gate 1|Gate 4|Gate 5|Gate 7|Gate 8"),
    (
        "Projection room",
        "reel container",
        "Silver tin|Canvas wrap|Flat box|Sealed tub|Red tote|Black case",
    ),
    ("Teaching kitchen", "apron colour", "Lemon|Indigo|Mint|Violet|Sage|Rust"),
    (
        "Pattern library",
        "loan allowance",
        "11 days|16 days|22 days|26 days|33 days|38 days",
    ),
    (
        "Community printworks",
        "trim allowance",
        "1.20 mm|2.40 mm|0.75 mm|3.00 mm|4.50 mm|5.10 mm",
    ),
    (
        "Parcel network",
        "notice interval",
        "6 hours|9 hours|18 hours|27 hours|39 hours|45 hours",
    ),
    ("Seed consortium", "sample count", "08|12|14|21|25|32"),
    ("Rehearsal campus", "equipment room", "Alto|Brio|Chime|Dulcet|Etude|Fermata"),
    (
        "Clock workshop",
        "inspection cycle",
        "Weekly|Monthly|Daily|Fortnightly|Quarterly|Yearly",
    ),
    ("Paper restoration unit", "drying time", "3 h|5 h|7 h|11 h|13 h|19 h"),
]
NAMES = [
    "Vardo",
    "Belwyn",
    "Larkspur",
    "Halden",
    "Quenby",
    "Tarnwell",
    "Morra",
    "Avenor",
    "Eldin",
    "Dene",
    "Harwick",
    "Roskel",
    "Nivelle",
    "Perran",
    "Blythe",
    "Fennick",
    "Loxby",
    "Sundell",
    "Winslade",
]
STRATA = [
    "Outer",
    "Core",
    "Metro",
    "Rural",
    "Civic",
    "Valley",
    "Coastal",
    "Local",
    "Delta",
    "Central",
    "Ridge",
    "West",
]
CLASSES = [
    "blue",
    "rust",
    "ivory",
    "gold",
    "jade",
    "pink",
    "grey",
    "ochre",
    "silver",
    "black",
    "copper",
    "amber",
]
STYLES = ("integer", "decimal", "hyphen", "letters", "mixed", "subpart")
ROUTE_TYPES = ("direct", "routing", "appeal", "delegation", "exception", "referral")
BAND_TYPES = ("service_date", "offset", "quantity", "net", "start_date", "extension")
SCHEMAS = (
    "Respond with one JSON object. Its only keys are decision, answer, revision and section. "
    'For a matching rule set decision to "answer" and copy the stated value and the two identifiers as strings. '
    'If the required combination is not listed, set decision to "abstain" and use JSON null for each other key. '
    "Do not add commentary or code fences.",
    "Use the supplied text alone. Give a bare JSON object with decision, answer, revision and section. "
    'A supported decision is "answer". Preserve the value and both codes as strings, including punctuation. '
    "If no single record matches the required route and band together, return "
    '{"decision":"abstain","answer":null,"revision":null,"section":null}.',
    'Return exactly four JSON fields, decision, answer, revision and section. Use "answer" for decision '
    "when one entry covers both conditions. Quote all four values as strings and reproduce codes literally. "
    'Otherwise use "abstain" for decision, with null for all remaining fields. No text outside the object.',
    'Output only JSON with keys decision, answer, revision, section. The decision must be "answer" or "abstain". '
    "Cite a single entry that meets both conditions and give its value. Use strings for all populated fields. "
    "When no such entry exists, abstain and leave the other fields null. Do not select a nearby alternative.",
)
# Two physical orders per layout, including citations after the outcome.
LAYOUTS = (
    "[{a} | {b}] For route {x} in the {y} band, the result is {v}.",
    "For the {y} band on route {x}, assign {v}. Source ({a}, {b}).",
    "Route {x} / band {y} / {a} / {b} / {v}",
    "{a} — route {x}, band {y} — {v} — {b}",
    "Use {v} under {a} and {b} when the band is {y} and the route is {x}.",
    "Band {y}. Route {x}. {a}. {b}. Required value {v}.",
)
ROLE = (
    ("Revision", "Section"),
    ("Edition", "Clause"),
    ("Instrument", "Provision"),
    ("Release", "Paragraph"),
    ("Version", "Item"),
    ("Notice", "Article"),
)
QUESTIONS = (
    "Which {key} is required?",
    "Determine the {key} for this request.",
    "What is the applicable {key}?",
    "Identify the {key} prescribed here.",
)


RENDERINGS = ("quoted", "bare", "prose", "mixed")
# Only the original quoted span is replaced. Each layout has its own grammar.
PROSE = (
    ("listed as {} in this schedule", "recorded as {} for this combination"),
    ("{} to this request", "{} as the scheduled setting"),
    (
        "the schedule specifies {} for this combination",
        "the entry gives {} as the result",
    ),
    ("the entry gives {} as the result", "the register lists {} for this combination"),
    ("{} as the scheduled setting", "{} as the listed value"),
    ("in the register is {} for this combination", "is listed as {} in the schedule"),
)
# The heading alone determines the broad format. Several schedules contain both
# one-word and multiword names, so their wording must cover both on every request.
FORMAT = {
    "inspection bench": "name",
    "packing grade": "name",
    "collection bay": "label",
    "reel container": "name",
    "apron colour": "name",
    "loan allowance": "quantity",
    "trim allowance": "quantity",
    "notice interval": "quantity",
    "sample count": "digits",
    "equipment room": "name",
    "inspection cycle": "name",
    "drying time": "quantity",
}
BOUNDARIES = {
    "name": (
        "Preserve the complete name or term, including all words and internal spaces.",
        "Keep the exact spelling and case of the term, including every word if it spans several.",
        "Copy the whole term with its original capitalization and spaces, even for a multiword name.",
    ),
    "label": (
        "Keep the full label together, including its number and the space before it.",
        "Preserve both the word and the following digits, with the original spacing.",
        "Copy the complete label, retaining its letters, space and number in order.",
    ),
    "quantity": (
        "Copy the entire number with its unit, preserving spacing, decimals and any trailing zeros.",
        "Include the unit with the quantity and keep every digit, decimal point and space as printed.",
        "Keep the number and unit together, including original spaces and any decimal places.",
    ),
    "digits": (
        "Keep every printed digit, including any leading zero.",
        "Copy the complete digit string, retaining zeros at the start if present.",
        "Preserve the count exactly as written, even if it begins with zero.",
    ),
}
PREFIXES = (
    "If a record matches, put only its stated value in the answer field. ",
    "For a supported answer, extract just the value from the matching entry. ",
    "When a rule applies, the answer field holds the exact value from that rule. ",
)
SUFFIXES = (
    " Omit surrounding prose, quotation marks and sentence punctuation.",
    " Leave out framing words, surrounding quotes and sentence endings.",
    " Exclude any quote marks, adjacent labels and surrounding sentence text.",
)


def shuffle(r, items):
    items = list(items)
    return r.sample(items, len(items))


def route_logic(r, kind, routes, ns):
    # Keep intermediate codes and offices disjoint in each mapping.
    u, v = ns[:3], ns[3:6]

    def mapping(left, right):
        return ", ".join(shuffle(r, [f"{s} to {t}" for s, t in zip(left, right, strict=True)])) + "."

    if kind == "direct":
        return "Apply the receiving route, regardless of the sending route.", [
            f"Sent via {routes[2]}. Receiving route {z}." for z in routes
        ]
    if kind == "routing":
        return (
            "Use the intake office to select the route. Office assignments run " + mapping(u, routes),
            [f"The intake office is {z}." for z in u],
        )
    if kind == "appeal":
        return (
            "An accepted appeal replaces the initial route with the appeal route. A refused appeal leaves it unchanged.",
            [
                f"Initial route {routes[0]}. Appeal route {routes[1]}. The appeal was {status}."
                for status in ("refused", "accepted")
            ],
        )
    if kind == "delegation":
        return (
            "Determine the route through the assigned branch. Desk to branch assignments run "
            + mapping(u, v)
            + " Branch to route assignments run "
            + mapping(v, routes),
            [f"The assigned desk is {z}." for z in u],
        )
    if kind == "exception":
        return (
            "For a rush case apply the express route. For routine cases apply the ordinary route.",
            [
                f"Ordinary route {routes[0]}. Express route {routes[1]}. The case is {speed}."
                for speed in ("routine", "rush")
            ],
        )
    if kind != "referral":
        raise ValueError(f"Unknown route type {kind}")
    return (
        "Only the final referral selects the route. Disregard the initial referral. Referrals run "
        + mapping(u, routes),
        [f"Initial referral {u[2]}. Final referral {z}." for z in u],
    )


def band_logic(r, kind, colors, year):
    def reorder(lines):
        return " ".join(shuffle(r, lines))

    if kind in {"quantity", "net"}:
        a, b = r.randint(9, 18), r.randint(26, 35)
        rule = (
            "Use the number of items tendered."
            if kind == "quantity"
            else "Exclude returned items from the number tendered before classifying."
        )
        rule += " " + reorder(
            [
                f"Below {a} items the band is {colors[0]}.",
                f"From {a} through {b} items the band is {colors[1]}.",
                f"Above {b} items the band is {colors[2]}.",
            ]
        )
        nums = [a - 1, r.choice([a, b]), b + 1]
        deduct = r.randint(2, 6)
        facts = [
            f"Items tendered {n}." if kind == "quantity" else f"Items tendered {n + deduct}. Items returned {deduct}."
            for n in nums
        ]
        return rule, facts
    first = date(year, r.randint(2, 8), r.randint(3, 26))
    second = first + timedelta(days=r.randint(9, 50))
    d = r.randint(2, 8)
    rule = {
        "service_date": "Classify by service date. Ignore the publication date.",
        "offset": f"Classify on the date {d} calendar days after receipt.",
        "start_date": "Use the contract start date. Signing has no effect on the band.",
        "extension": f"For approved extensions, add {d} calendar days to the original expiry to determine the band.",
    }[kind]
    rule += " " + reorder(
        [
            f"Before {first} the band is {colors[0]}.",
            f"From {first} until the day before {second} the band is {colors[1]}.",
            f"From {second} onward the band is {colors[2]}.",
        ]
    )
    dates = [
        first - timedelta(days=1),
        r.choice([first, second - timedelta(days=1)]),
        second,
    ]
    prev = first - timedelta(days=25)

    def fact(t):
        return {
            "service_date": f"Publication {prev}. Service {t}.",
            "start_date": f"Signed {prev}. Contract starts {t}.",
            "offset": f"Received on {t - timedelta(days=d)}.",
            "extension": f"Original expiry {t - timedelta(days=d)}. Extension approved.",
        }[kind]

    return rule, list(map(fact, dates))
