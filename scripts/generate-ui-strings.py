#!/usr/bin/env python3
"""Regenerate `ui/strings.slint` from the catalogue in `src/ui/i18n.rs`.

The Rust catalogue is the single source of truth for the wording of the
interface. The Slint file only declares the *keys*; the wording is never
duplicated there. This script keeps the two in step, so a key that exists in
one language but not the other is caught by the Rust compiler rather than
showing up as a blank label.

Usage:
    python scripts/generate-ui-strings.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "src" / "ui" / "i18n.rs"
TARGET = ROOT / "ui" / "strings.slint"

ENTRY = re.compile(r'^\s{4}(?P<key>[a-z0-9_]+) => "(?P<en>.*)", "(?P<ar>.*)";\s*$')
SECTION = re.compile(r"^\s*//\s*--\s*(?P<title>.*?)\s*-*\s*$")

HEADER = """// ZOE — localised user-facing text.
//
// Every string the user can read lives in this one struct. The controller
// fills it from the central catalogue in `src/ui/i18n.rs`, which holds the
// English and the Arabic wording side by side.
//
// The fields below intentionally default to an empty string: the text is
// owned by the Rust catalogue, so no user-facing wording is duplicated in two
// places. The controller publishes the catalogue before the first frame, and
// `tests/ui_tests.rs` asserts that no entry is empty in either language.
//
// This file is generated. Run `python scripts/generate-ui-strings.py` after
// changing the catalogue in `src/ui/i18n.rs`.

export struct UiStrings {
"""

FOOTER = "}\n"


def parse_entries(source: str) -> list[tuple[str, str]]:
    """Return the catalogue entries as `(comment, key)` pairs."""
    start = source.index("catalogue! {")
    end = source.index("\n}\n", start)
    block = source[start:end]

    entries: list[tuple[str, str]] = []
    section = ""
    for line in block.splitlines():
        section_match = SECTION.match(line)
        if section_match:
            section = section_match.group("title")
            continue
        entry_match = ENTRY.match(line)
        if entry_match:
            entries.append((section, entry_match.group("key")))
    return entries


def main() -> int:
    source = SOURCE.read_text(encoding="utf-8")
    entries = parse_entries(source)
    if not entries:
        print("no catalogue entries found in", SOURCE, file=sys.stderr)
        return 1

    keys = [key for _, key in entries]
    duplicates = {key for key in keys if keys.count(key) > 1}
    if duplicates:
        print("duplicate catalogue keys:", sorted(duplicates), file=sys.stderr)
        return 1

    lines = [HEADER]
    current_section = None
    for section, key in entries:
        if section != current_section:
            current_section = section
            lines.append(f"    // -- {section} " + "-" * max(4, 66 - len(section)))
        lines.append(f"    {key}: string = \"\",")
    lines.append(FOOTER)

    TARGET.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"wrote {len(entries)} keys to {TARGET.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
