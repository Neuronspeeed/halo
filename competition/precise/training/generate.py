"""Reproduce the frozen Precise training dataset using the Python standard library."""

import argparse
import sys
from hashlib import sha256
from pathlib import Path

if __package__:
    from .schedules import training_bytes
else:
    from schedules import training_bytes

EXPECTED = "eecc3c09f4c34656bc1e07199d15c55505813aaa3526ffbc0984e651c52de481"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="Create a new JSONL file")
    action.add_argument("--check", type=Path, help="Compare an existing file byte for byte")
    args = parser.parse_args()
    raw = training_bytes()
    if sha256(raw).hexdigest() != EXPECTED:
        parser.error("Generated data differs from the frozen training stream")
    try:
        if args.check is not None:
            if args.check.read_bytes() != raw:
                parser.error("File differs from the regenerated training stream")
        else:
            with args.out.open("xb") as stream:
                stream.write(raw)
    except FileExistsError:
        parser.error("Output already exists. Use --check to verify it.")
    except OSError as error:
        parser.error(str(error))
    sys.stdout.write(f"{len(raw.splitlines())} rows, SHA-256 {EXPECTED}\n")


if __name__ == "__main__":
    main()
