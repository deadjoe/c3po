#!/usr/bin/env python3
"""Measure what the `menu_items` rule actually deletes, and what it should be.

`menu_items` collapses a paragraph whose first character is `[` down to the text
between the brackets. That is right for a genuine menu of `[name]` entries and
wrong for everything else that happens to start with a bracket, so the question
"is this rule worth keeping on by default?" is an empirical one.

This script answers it on a real corpus by classifying every paragraph the rule
touches:

    python3 tools/measure_menu_items.py --input mysql-9.2.info

Categories, in the order they are tried:

* `menu` - every non blank line of the paragraph is `[something]`. This is the
  only case the rule was written for.
* `config option block` - the paragraph body contains `key=value` or `key: value`
  lines, i.e. an ini / my.cnf style section.
* `info table row` - the paragraph starts with `[None]` followed by a number,
  i.e. a row of a generated info table.
* `tagged log line` - the paragraph starts with `[Tag]` followed by prose, i.e.
  a log or shell line such as `[Server] ... starting as process 21236`.
* `other` - anything else.

Only the first category is content the rule is meant to remove. The rest is
collateral damage, and the fraction of the damage is the recommendation.

The rule is measured with the same byte level implementation the engines use
(`tools/oracle.py`), so the numbers describe the code that ships, not a model of
it.
"""

from __future__ import annotations

import argparse
import collections
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import oracle  # noqa: E402  (path set up above)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_ALL_LINES = re.compile(rb"\s*\[[^\]\n]*\]\s*")
_KV = re.compile(rb"(?:^|\n)[ \t]*(?:#|;)?[^\n=:]+[=:][^\n]")
_TABLE_ROW = re.compile(rb"\s*\[None\][ \t]+\d")
_TAGGED = re.compile(rb"\s*\[[A-Za-z][^\]\n]*\][ \t]+\S")

CATEGORIES = (
    "menu",
    "config option block",
    "info table row",
    "tagged log line",
    "other",
)


def classify(paragraph: bytes) -> str:
    """Classify a paragraph the way `menu_items` sees it.

    Args:
        paragraph: one paragraph, without its surrounding blank lines

    Returns:
        str: one of `CATEGORIES`
    """
    lines = [line for line in paragraph.split(b"\n") if line.strip()]
    if lines and all(_ALL_LINES.fullmatch(line) for line in lines):
        return "menu"
    head, _, body = paragraph.partition(b"\n")
    if _KV.search(body):
        return "config option block"
    if _TABLE_ROW.match(head):
        return "info table row"
    if _TAGGED.match(head):
        return "tagged log line"
    return "other"


def measure(data: bytes):
    """Apply `menu_items` paragraph by paragraph and tally the deletions.

    Args:
        data: the whole document

    Returns:
        tuple: (per category counters, total paragraphs, total bytes removed,
        list of (category, paragraph, replacement) examples)
    """
    rules = oracle.parse_rules("menu_items")
    counts = collections.Counter()
    removed = collections.Counter()
    examples = {}
    paragraphs = data.split(b"\n\n")
    for paragraph in paragraphs:
        replacement = oracle.clean_paragraph(paragraph, rules)
        if len(replacement) == len(paragraph):
            continue
        category = classify(paragraph)
        counts[category] += 1
        removed[category] += len(paragraph) - len(replacement)
        examples.setdefault(category, (paragraph, replacement))
    return counts, removed, len(paragraphs), sum(removed.values()), examples


def main(argv=None) -> int:
    """Entry point.

    Args:
        argv: command line arguments

    Returns:
        int: process exit status
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input", default=os.path.join(REPO, "mysql-9.2.info"),
        help="file to measure (default: the repository fixture)")
    parser.add_argument(
        "--examples", type=int, default=2,
        help="how many examples to print per category (default: 2)")
    args = parser.parse_args(argv)

    with open(args.input, "rb") as handle:
        data = handle.read()

    counts, removed, paragraphs, total, examples = measure(data)

    print(f"input            : {args.input}")
    print(f"input bytes      : {len(data):,}")
    print(f"paragraphs       : {paragraphs:,}")
    print()
    print(f"`menu_items` touches {sum(counts.values()):,} paragraphs and removes "
          f"{total:,} bytes ({100 * total / max(len(data), 1):.3f}% of the file).")
    print()
    print(f"  {'category':<22} {'paragraphs':>12} {'bytes':>12} {'share':>8}")
    for category in CATEGORIES:
        if not counts[category]:
            continue
        share = 100 * removed[category] / total if total else 0.0
        print(f"  {category:<22} {counts[category]:>12,} "
              f"{removed[category]:>12,} {share:>7.1f}%")
    print()
    print(f"  {'meant to be removed':<22} {counts['menu']:>12,} "
          f"{removed['menu']:>12,} "
          f"{100 * removed['menu'] / total if total else 0:>7.1f}%")
    collateral = total - removed["menu"]
    print(f"  {'collateral damage':<22} {sum(counts.values()) - counts['menu']:>12,} "
          f"{collateral:>12,} "
          f"{100 * collateral / total if total else 0:>7.1f}%")
    print()

    for category in CATEGORIES:
        if category not in examples:
            continue
        paragraph, replacement = examples[category]
        print(f"--- {category} ({counts[category]:,} paragraphs, "
              f"{removed[category]:,} bytes)")
        preview = paragraph[:300].decode("utf-8", "replace")
        for line in preview.splitlines()[:6]:
            print(f"      {line}")
        print(f"  becomes : {replacement[:60]!r}")
        print()

    # The recommendation, derived from the measurement rather than asserted.
    if total == 0:
        print("recommendation: no data, nothing to say.")
        return 0
    collateral_share = 100 * collateral / total
    print("recommendation:")
    if collateral_share > 50:
        print(f"  {collateral_share:.1f}% of what `menu_items` deletes on this "
              "corpus is not a menu.")
        print("  Keep the default as it is - changing it would alter the output "
              "of every existing run - and document `--rules=all,-menu_items` "
              "as the safe choice for .info / log corpora.")
    else:
        print(f"  only {collateral_share:.1f}% of the deletion is collateral, "
              "the rule behaves as documented on this corpus.")
    return 0


if __name__ == "__main__":
    sys.exit(main())