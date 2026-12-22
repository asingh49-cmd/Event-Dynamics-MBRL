"""Record the pre-registration freeze for Stage 1 (docs/STAGE1_DESIGN.md, Section 12).

Run this ONLY after the design has been approved. It appends one line to docs/prereg_hashes.txt:
the date, and a SHA-256 fingerprint of the design document as it is right now. Later, anyone can
recompute the fingerprint of docs/STAGE1_DESIGN.md and compare: if it differs, the design was edited
after the freeze (and the edit must be logged in the document's own changelog).

    .venv/bin/python scripts/stage1/freeze.py "approved by <name>"
"""
import hashlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "STAGE1_DESIGN.md"
LOG = ROOT / "docs" / "prereg_hashes.txt"


def fingerprint(path):
    """SHA-256 hex digest of a file's exact bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    note = sys.argv[1] if len(sys.argv) > 1 else ""
    line = "%s  %s  %s  %s\n" % (time.strftime("%Y-%m-%d"), fingerprint(DOC), DOC.name, note)
    with open(LOG, "a") as f:
        f.write(line)
    print("recorded:", line.strip())


if __name__ == "__main__":
    main()
