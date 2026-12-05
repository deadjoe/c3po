#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Re-measure the two costs PERFORMANCE.md quotes for the `main` implementation.

Throughout this script, `main` means the published implementation from before
the rewrite, at commit `84314d6` (`git show 84314d6:c3po.py`); the current
`main` contains the rewrite, so the ref must not track the branch name.

Both numbers used to be wrong, in opposite directions, and neither was
reproducible from the repository. This script measures them the way `main`
actually did the work, so the figures in PERFORMANCE.md can be checked:

    .venv/bin/python tools/measure_legacy_costs.py [--input PATH] [--chunk-size N]

1. Chunk trimming loss.

   `main`'s `TextProcessor.process_chunk` trimmed only the *middle* chunks (the
   first and the last were left alone) and trimmed *both* ends of each of them:

       first_para_start = content.find('\\n\\n')
       if first_para_start > 0:
           content = content[first_para_start + 2:]      # head discarded
       last_para_end = content.rfind('\\n\\n')
       if last_para_end > 0:
           content = content[:last_para_end]             # tail discarded

   Neither discarded piece was ever restored, because the processed chunks were
   simply concatenated. The earlier figure in PERFORMANCE.md modelled a trim of
   the last chunk only, which is not what the code did.

   Note the unit: `main` read the file in *text* mode with
   `errors='replace'`, so the loss is counted in characters, not bytes. Invalid
   UTF-8 already costs extra there (one byte becomes one U+FFFD), which is a
   separate defect and is not part of this measurement.

2. MD5 cost.

   `main` hashed every regex match and stored the digest in a dictionary that
   nothing ever read. The earlier figure timed `finditer` *and* the hashing
   together, so most of it was regular expression time. This script collects the
   matches first and times only the hashing loop, which is the part that was
   pure waste.

Args:
    (see --help)

Returns:
    int: 0 on success, 2 if the input file is missing
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import time

# The rule table exactly as `main` had it (git show 84314d6:c3po.py, the
# `regex_patterns` dictionary in ConfigManager). The published `menu` pattern is
# quadratic on some inputs, so it is measured separately and off by default.
MAIN_PATTERNS = {
    "headers": re.compile(r"^\s*\*{3}.*?\*{3}\s*$", re.MULTILINE),
    "separator": re.compile(r"^\s*[-=_]{3,}\s*$", re.MULTILINE),
    "menu_items": re.compile(r"^\s*\[([^]]+)\].*?(?=\n\n|\Z)",
                             re.MULTILINE | re.DOTALL),
    "control_chars": re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x9F]"),
}

# The order `main` used in the chunked path. `empty_lines` was applied once over
# the merged document, so it is not part of the per chunk cost either.
CHUNK_PATTERN_KEYS = ["headers", "separator", "menu", "menu_items",
                      "control_chars"]

DEFAULT_CHUNK_SIZE = 1024 * 1024


def trim_loss(data: str, chunk_size: int):
    """Replay `main`'s chunk trimming and report what it threw away.

    Args:
        data: the whole document, already decoded the way `main` decoded it
        chunk_size: characters per chunk, as `main` read them

    Returns:
        dict: totals and the number of trimmed chunks
    """
    total = len(data)
    kept = 0
    head_loss = 0
    tail_loss = 0
    trimmed = 0
    survived = 0
    # `main` iterated `while True: chunk = f.read(chunk_size)`, which is exactly
    # a fixed stride over the decoded text.
    index = 0
    number = (total + chunk_size - 1) // chunk_size if total else 0
    while index < total:
        chunk = data[index:index + chunk_size]
        index += len(chunk)
        position = index - len(chunk)
        is_first = position == 0
        is_last = index >= total
        # No trimming on the first or the last chunk, exactly as `main` did it.
        if not is_first and not is_last:
            start = chunk.find("\n\n")
            if start > 0:
                head_loss += start + 2
                chunk = chunk[start + 2:]
            end = chunk.rfind("\n\n")
            if end > 0:
                tail_loss += len(chunk) - end
                chunk = chunk[:end]
        if not is_first and not is_last:
            trimmed += 1
        if chunk:
            survived += 1
            kept += len(chunk)
    return {
        "chunks": number,
        "trimmed_chunks": trimmed,
        "surviving_chunks": survived,
        "total_chars": total,
        "kept_chars": kept,
        "head_loss": head_loss,
        "tail_loss": tail_loss,
        "loss": head_loss + tail_loss,
    }


# The `menu` pattern exactly as published on `main`. It uses `.` with
# re.DOTALL and a `.*?(?=\n\n)` tail, so a single `[` can match megabytes and
# the scan is quadratic. Kept out of the default run because it is slow.
MAIN_MENU = re.compile(r"^\s*\[.*?menu.*?\]\s*$.*?(?=\n\n)",
                       re.MULTILINE | re.DOTALL)


def md5_cost(text: str, keys, menu=False):
    """Time only the hashing `main` did, not the regular expressions.

    The matches are collected first and the clock is started afterwards, so the
    reported number is the cost of the work that was thrown away. The earlier
    figure in PERFORMANCE.md timed `finditer` and the hashing together, which
    made the regular expressions look like the price of the dead code.

    Args:
        text: the whole document
        keys: rule names to scan, in `main`'s order
        menu: also scan with the published quadratic `menu` pattern

    Returns:
        dict: per rule match counts, largest match, hashing time, match bytes
    """
    per_rule = {}
    matches = []
    scan_seconds = 0.0
    for key in keys:
        pattern = MAIN_PATTERNS.get(key)
        if pattern is None:
            continue
        started = time.perf_counter()
        found = [m.group(0) for m in pattern.finditer(text)]
        scan_seconds += time.perf_counter() - started
        per_rule[key] = {
            "matches": len(found),
            "bytes": sum(len(m) for m in found),
            "largest": max((len(m) for m in found), default=0),
        }
        matches.extend(found)

    menu_scan_seconds = 0.0
    if menu:
        started = time.perf_counter()
        found = [m.group(0) for m in MAIN_MENU.finditer(text)]
        menu_scan_seconds = time.perf_counter() - started
        per_rule["menu"] = {
            "matches": len(found),
            "bytes": sum(len(m) for m in found),
            "largest": max((len(m) for m in found), default=0),
        }
        matches.extend(found)

    # `main` hashed `str(match_text).encode()`. On a str that is a copy plus an
    # encode, but it is what the code did, so it is what is timed here.
    hashes = {}
    started = time.perf_counter()
    for match_text in matches:
        match_hash = hashlib.md5(str(match_text).encode()).hexdigest()
        hashes[match_hash] = hashes.get(match_hash, 0) + 1
    hash_seconds = time.perf_counter() - started

    return {
        "per_rule": per_rule,
        "matches": len(matches),
        "match_bytes": sum(len(m) for m in matches),
        "largest_match": max((len(m) for m in matches), default=0),
        "unique_hashes": len(hashes),
        "scan_seconds": scan_seconds,
        "menu_scan_seconds": menu_scan_seconds,
        "hash_seconds": hash_seconds,
    }


def legacy_rule_costs(text: str, chunk_size: int):
    """Replay `main`'s chunked path one rule at a time.

    `main` split the document into 1 MiB chunks, trimmed the middle ones and
    then ran one whole chunk regex per rule. Reproducing that per rule is the
    only way to get an honest "time per rule" figure: running the patterns over
    the whole document instead measures a different workload, because the
    matches the quadratic `menu` pattern finds depend on where the chunk
    boundaries fall.

    Args:
        text: the whole document, decoded the way `main` decoded it
        chunk_size: characters per chunk

    Returns:
        list of dicts, one per rule, in `main`'s order
    """
    chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    count = len(chunks)
    prepared = []
    for index, chunk in enumerate(chunks):
        if index not in (0, count - 1):
            start = chunk.find("\n\n")
            if start > 0:
                chunk = chunk[start + 2:]
            end = chunk.rfind("\n\n")
            if end > 0:
                chunk = chunk[:end]
        prepared.append(chunk)

    rows = []
    # The rules are chained: `main` applied them in order to the *output* of the
    # previous one, so a later rule sees fewer matches than it would on the raw
    # text. Measuring each rule on the untrimmed input instead would overstate
    # the cost of every rule after `menu`.
    current = list(prepared)
    for key in CHUNK_PATTERN_KEYS:
        # `menu` is the published quadratic pattern; it is part of `main`'s
        # chunk pattern list, so it has to be here for the table to add up.
        pattern = MAIN_MENU if key == "menu" else MAIN_PATTERNS[key]
        removed = 0
        matches = 0
        largest = 0
        started = time.perf_counter()
        next_current = []
        for chunk in current:
            for match in pattern.finditer(chunk):
                matches += 1
                removed += len(match.group(0))
                largest = max(largest, len(match.group(0)))
            # `main` ran sub() as a second pass over the same chunk. The
            # replacement matters for the rules that come after: `menu_items`
            # keeps the item name, everything else is deleted.
            replacement = r"\1" if key == "menu_items" else ""
            next_current.append(pattern.sub(replacement, chunk))
        elapsed = time.perf_counter() - started
        current = next_current
        rows.append({
            "rule": key,
            "seconds": elapsed,
            "removed": removed,
            "matches": matches,
            "largest": largest,
        })

    # `empty_lines` ran once over the merged document, not per chunk
    started = time.perf_counter()
    merged = "".join(current)
    empty_pattern = re.compile(r"\n{3,}")
    removed = 0
    for match in empty_pattern.finditer(merged):
        removed += len(match.group(0)) - 2
    empty_pattern.sub("\n\n", merged)
    rows.append({
        "rule": "empty_lines",
        "seconds": time.perf_counter() - started,
        "removed": removed,
        "matches": 0,
        "largest": 0,
    })
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--input",
        default=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "mysql-9.2.info"),
        help="file to measure (default: mysql-9.2.info in the repository root)")
    parser.add_argument(
        "--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE,
        help="characters per chunk, `main`'s default is 1 MiB")
    parser.add_argument(
        "--with-menu", action="store_true",
        help="also scan with the published quadratic `menu` pattern; slow")
    parser.add_argument(
        "--per-rule", action="store_true",
        help="replay `main`'s chunked path one rule at a time and print the "
             "per rule time / bytes removed / matches table")
    args = parser.parse_args(argv)

    if not os.path.exists(args.input):
        print(f"input not found: {args.input}")
        return 2

    with open(args.input, "rb") as fh:
        raw = fh.read()
    # `main` opened the file with encoding='utf-8', errors='replace'
    text = raw.decode("utf-8", errors="replace")

    print(f"input           : {args.input}")
    print(f"input bytes     : {len(raw):,}")
    delta = len(text) - len(raw)
    sign = "+" if delta >= 0 else ""
    print(f"decoded chars   : {len(text):,} "
          f"({sign}{delta:,} from errors='replace')")
    print(f"chunk size      : {args.chunk_size:,} chars")
    print()

    stats = trim_loss(text, args.chunk_size)
    percent = 100.0 * stats["loss"] / stats["total_chars"] if stats["total_chars"] else 0.0
    print("chunk trimming (middle chunks only, both ends):")
    print(f"  chunks            : {stats['chunks']:,} "
          f"({stats['trimmed_chunks']:,} trimmed, "
          f"{stats['chunks'] - stats['trimmed_chunks']:,} left alone)")
    print(f"  keeps              : {stats['kept_chars']:,} of "
          f"{stats['total_chars']:,} chars")
    print(f"  head discarded    : {stats['head_loss']:,} chars")
    print(f"  tail discarded    : {stats['tail_loss']:,} chars")
    print(f"  total discarded   : {stats['loss']:,} chars ({percent:.2f}%)")
    print()

    if args.per_rule:
        print("per rule, `main`'s chunked path (trim + finditer + sub):")
        print(f"  {'rule':<14} {'time':>9} {'removed':>12} "
              f"{'matches':>9} {'largest':>10}")
        total = 0.0
        for row in legacy_rule_costs(text, args.chunk_size):
            total += row["seconds"]
            print(f"  {row['rule']:<14} {row['seconds']:>8.3f}s "
                  f"{row['removed']:>12,} {row['matches']:>9,} "
                  f"{row['largest']:>10,}")
        print(f"  {'total':<14} {total:>8.3f}s")
        return 0

    cost = md5_cost(text, list(CHUNK_PATTERN_KEYS), menu=args.with_menu)
    print("matches per rule (what the dead hashing pass walked over):")
    for name, detail in cost["per_rule"].items():
        print(f"  {name:<14} {detail['matches']:>8,} matches "
              f"{detail['bytes']:>10,} bytes  largest {detail['largest']:>9,}")
    print()
    print(f"md5 over {cost['matches']:,} matches "
          f"({cost['match_bytes']:,} bytes of match text, "
          f"largest {cost['largest_match']:,}):")
    print(f"  regular expressions, not the waste : "
          f"{cost['scan_seconds']:.3f}s")
    if args.with_menu:
        print(f"  published `menu` scan              : "
              f"{cost['menu_scan_seconds']:.3f}s")
    print(f"  hashing only, thrown away          : "
          f"{cost['hash_seconds']:.3f}s")
    print(f"  unique digests stored, never read  : "
          f"{cost['unique_hashes']:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())