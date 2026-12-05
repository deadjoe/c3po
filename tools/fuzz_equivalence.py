#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Differential fuzz test: native engine vs. the Python oracle.

Generates adversarial documents (banner lines, horizontal rules, bracketed
blocks, menu areas, control characters, ragged blank lines, invalid UTF-8,
huge single-paragraph blobs) and asserts that `c3po-native` and
`tools/oracle.py` produce byte identical output.

Usage::

    python tools/fuzz_equivalence.py [--cases=200] [--seed=0] [--bin=PATH]
"""

from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from oracle import RULE_NAMES, convert, parse_rules  # noqa: E402

FILLERS = [
    b"plain prose line that should never be touched",
    b"    indented continuation",
    b"\tTABBED",
    b"mix of [brackets] and (parens) inside a sentence",
    b"SELECT * FROM t WHERE x = 1;",
    b"Unicode: \xc3\xa9\xe2\x82\xac\xf0\x9f\x98\x83 caf\xc3\xa9",
    b"trailing spaces     ",
    b"",
    b"a",
    b"x" * 5000,
]

NOISE = [
    b"*************************",
    b"*********************",
    b"          *************************** 1. row ***************************",
    b"***",
    b"*****",
    b"=====================",
    b"----------------------------------------------------",
    b"______________________________",
    b"--",
    b"===_",
    b"* Menu:",
    b"[ mysqld ]",
    b"     [mysql-menu]",
    b"[Server] C:\\mysql\\bin\\mysqld.exe starting",
    b"[mysqld]",
    b"[]",
    b"[",
    b"]",
    b"[unclosed",
    b"menu",
    b"\x00\x01\x02\x07\x0b\x0c\x0e\x1f\x7f\x80\x9f",
    b"\xc2\x85",  # U+0085 NEL, a C1 control character in UTF-8
    b"\xc2\xa0",  # U+00A0 NBSP, must survive
    b"\xed\xa0\x80",  # invalid UTF-8 (surrogate), must survive verbatim
]

SEPARATORS = [b"\n", b"\n\n", b"\n\n\n", b"\n\n\n\n\n", b"\n \n", b" \n\n"]


def build_document(rng: random.Random, target_bytes: int) -> bytes:
    chunks = []
    size = 0
    while size < target_bytes:
        roll = rng.random()
        if roll < 0.45:
            piece = rng.choice(FILLERS)
        elif roll < 0.85:
            piece = rng.choice(NOISE)
        else:
            piece = rng.choice(FILLERS) + b" " + rng.choice(NOISE)
        chunks.append(piece)
        size += len(piece) + 1
        chunks.append(rng.choice(SEPARATORS))
        size += 2
    return b"".join(chunks)


def run_native(binary: str, path: str, rules: str, workers: int = 1,
               blank_lines: str = "drop", force_ranges: bool = True) -> bytes:
    out = f"{path}.native.{workers}.{blank_lines}"
    cmd = [
        binary, path, out,
        "--no-verify", "--quiet",
        f"--rules={rules}",
        f"--workers={workers}",
        f"--blank-lines={blank_lines}",
    ]
    env = dict(os.environ)
    if force_ranges:
        # The engine only splits into ranges above 64 KiB. Lowering that gate
        # lets a few hundred bytes exercise the paragraph seams, which is where
        # the worker count used to leak into the output.
        env["C3PO_FORCE_RANGES"] = "1"
    proc = subprocess.run(cmd, capture_output=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"native failed: {proc.stderr.decode(errors='replace')}")
    with open(out, "rb") as fh:
        data = fh.read()
    os.unlink(out)
    return data


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-bytes", type=int, default=200_000)
    parser.add_argument(
        "--dump-dir",
        default=os.environ.get("C3PO_FUZZ_DUMP"),
        help="write failing inputs and both outputs to this directory",
    )
    parser.add_argument(
        "--workers",
        default="1,7",
        help="comma separated worker counts; every count is checked against "
             "the oracle, which also proves parallel == serial",
    )
    parser.add_argument(
        "--bin",
        default=os.environ.get(
            "C3PO_NATIVE_BIN",
            os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "native",
                "target",
                "release",
                "c3po-native",
            ),
        ),
    )
    args = parser.parse_args(argv)

    if not os.path.exists(args.bin):
        print(f"native binary not found: {args.bin}\nrun: cargo build --release --manifest-path native/Cargo.toml")
        return 2

    rng = random.Random(args.seed)
    rule_specs = ["all", "none"]
    for name in RULE_NAMES:
        rule_specs.append(",".join(n for n in RULE_NAMES if n != name))
    rule_specs.append("headers,separator,control_chars,empty_lines")

    worker_counts = [int(w) for w in args.workers.split(",") if w.strip()]
    blank_modes = ["drop", "keep"]

    failures = 0
    checks = 0
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "case.info")
        for case in range(args.cases):
            size = rng.randint(0, args.max_bytes)
            data = build_document(rng, size)
            with open(path, "wb") as fh:
                fh.write(data)
            for spec in rule_specs:
                for blank in blank_modes:
                    want = convert(data, parse_rules(spec), keep_blank=(blank == "keep"))
                    for workers in worker_counts:
                        checks += 1
                        actual = run_native(args.bin, path, spec, workers, blank)
                        if want != actual:
                            failures += 1
                            print(
                                f"FAIL case={case} rules={spec} blank={blank} "
                                f"workers={workers} len={len(data)}"
                            )
                            _show_diff(data, want, actual)
                            if args.dump_dir:
                                _dump(args.dump_dir, case, spec, blank, workers,
                                      data, want, actual)
                            if failures >= 3:
                                return 1
    if failures:
        print(f"{failures} mismatching case(s)")
        return 1
    print(
        f"OK: {args.cases} cases x {len(rule_specs)} rule sets x "
        f"{len(blank_modes)} blank-line modes x {len(worker_counts)} worker "
        f"counts = {checks} comparisons, all byte identical"
    )
    return 0


def _dump(directory: str, case: int, spec: str, blank: str, workers: int,
          data: bytes, want: bytes, actual: bytes) -> None:
    """Save a failing case so it can be minimised and reported."""
    os.makedirs(directory, exist_ok=True)
    stem = f"case-{case:05d}-{spec.replace(',', '_')}-{blank}-w{workers}"
    with open(os.path.join(directory, stem + ".in"), "wb") as fh:
        fh.write(data)
    with open(os.path.join(directory, stem + ".want"), "wb") as fh:
        fh.write(want)
    with open(os.path.join(directory, stem + ".got"), "wb") as fh:
        fh.write(actual)
    print(f"  dumped to {directory}/{stem}.{{in,want,got}}")


def _show_diff(data: bytes, expected: bytes, actual: bytes) -> None:
    i = 0
    while i < min(len(expected), len(actual)) and expected[i] == actual[i]:
        i += 1
    print(f"  first divergence at byte {i}")
    print(f"  input    : {data[max(0, i - 40):i + 40]!r}")
    print(f"  expected : {expected[max(0, i - 40):i + 40]!r}")
    print(f"  actual   : {actual[max(0, i - 40):i + 40]!r}")


if __name__ == "__main__":
    sys.exit(main())