#!/usr/bin/env python3
"""Run hand written edge case documents through every engine and compare.

`tools/fuzz_equivalence.py` generates random documents. This script does the
opposite: it pins a fixed list of inputs that a random generator is unlikely to
produce on its own - an empty file, a file that is only newlines, CRLF and
mixed line endings, a BOM, invalid UTF-8, a lone surrogate, NUL bytes, a 5 MB
single line, an 8 MB paragraph with no newline at all - and checks two things
about each one:

1. the output bytes agree between the native engine, the pure Python script and
   the byte level oracle;
2. the **exit code** agrees between the two engines.

Verification is left switched on for both engines. Passing `--no-verify` would
make point (2) vacuous, and point (2) is the reason this script exists.

Point (2) is the reason this script exists. Byte identity between the engines
was real for a long time while the exit codes were not: the native verifier
relaxed its length threshold when the converter reported removing a lot,
counted paragraphs over `\\n\\n` blocks and gated on paragraph retention, and
the Python verifier did none of those things. Four of these documents exited 1
under Python and 0 under native on byte identical output. See PERFORMANCE.md
section 4b.

Usage:
    python3 tools/check_edge_cases.py
    python3 tools/check_edge_cases.py --verbose
    python3 tools/check_edge_cases.py --rules all,none

Exit status is 0 when every run agrees and 1 otherwise.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tools"))

import oracle  # noqa: E402  (path set up above)

NATIVE_CANDIDATES = (
    os.path.join(REPO, "native", "target", "release", "c3po-native"),
    os.path.join(REPO, "native", "target", "debug", "c3po-native"),
)

DEFAULT_RULES = ("all", "all,-menu_items", "headers,menu", "none")


def python_bin() -> str:
    candidate = os.path.join(REPO, ".venv", "bin", "python")
    return candidate if os.path.exists(candidate) else sys.executable


def native_bin() -> str | None:
    pinned = os.environ.get("C3PO_NATIVE")
    if pinned is not None:
        return pinned if os.path.isfile(pinned) and os.access(pinned, os.X_OK) else None
    for path in NATIVE_CANDIDATES:
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def cases() -> list[tuple[str, bytes]]:
    """The fixed corpus. Each entry is (name, bytes)."""
    return [
        # --- empty and near empty ---------------------------------------
        ("empty.txt", b""),
        ("one_nl.txt", b"\n"),
        ("two_nl.txt", b"\n\n"),
        ("no_trailing_nl.txt", b"a\n\nb"),
        # --- newline heavy ----------------------------------------------
        ("many_blank.txt", b"\n" * 100_000 + b"end\n"),
        # --- line endings -------------------------------------------------
        ("crlf.txt", b"line1\r\n\r\nline2\r\n\r\n[mysqld]\r\nbasedir=X\r\n\r\nend\r\n"),
        ("crlf_only.txt", b"a\r\nb\r\nc"),
        ("cr_only.txt", b"a\r\r\nb\r\r\nc"),
        ("mixed_eol.txt", b"a\r\nb\nc\rd\n\n[sec]\r\n\ne\n"),
        ("bom.txt", b"\xef\xbb\xbfhello\n\n[sec]\n\nworld\n"),
        # --- encoding -----------------------------------------------------
        ("invalid_utf8.txt", b"caf\xe9\n\n\xff\xfe\xfd\n\n[mysqld]\n\nok\n"),
        ("lone_surrogate.txt", b"a\xed\xa0\x80b\n\n[sec]\n\nc\n"),
        ("nul_bytes.txt", b"a\x00b\n\n\x00\x00\n\nc\x00\n"),
        # --- very long lines ----------------------------------------------
        ("long_line.txt", b"x" * 5_000_000 + b"\n\nafter\n"),
        ("long_para_no_nl.txt", b"y" * 8_000_000),
        # --- rule specific --------------------------------------------------
        ("menu_banner.txt", b"a\n*** banner ***\nb\n\nafter\n"),
        ("mid_para.txt", b"head\n\n[ mysqld ]\n body\n\ntail\n"),
        ("inline_brackets.txt", b"a\n[foo] bar baz\nc\n"),
        ("only_dashes.txt", b"---------------\n\nx\n"),
        ("tab_indent.txt", b"\t[sec]\n\tkey=val\n\nnext\n"),
    ]


def run(cmd: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, timeout=timeout)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rules", default=",".join(DEFAULT_RULES),
                        help="comma separated rule specs (default: %(default)s)")
    parser.add_argument("--verbose", action="store_true",
                        help="print every run, not just the failures")
    parser.add_argument("--keep", action="store_true",
                        help="leave the generated files in a temp directory")
    args = parser.parse_args(argv)

    import tempfile

    native = native_bin()
    if native is None:
        print("native engine not found; build it with:")
        print("  cargo build --release --manifest-path native/Cargo.toml")
        return 2

    specs = [s.strip() for s in args.rules.split(",") if s.strip()]
    doc = cases()
    tmp = tempfile.mkdtemp(prefix="c3po-edge-")
    failures = 0
    runs = 0

    print(f"{len(doc)} documents x {len(specs)} rule specs = "
          f"{len(doc) * len(specs)} runs\n")

    for name, data in doc:
        src = os.path.join(tmp, name)
        with open(src, "wb") as fh:
            fh.write(data)
        for spec in specs:
            runs += 1
            expected = oracle.convert(data, oracle.parse_rules(spec),
                                      keep_blank=False)

            native_out = os.path.join(tmp, f"{name}.{spec}.native")
            python_out = os.path.join(tmp, f"{name}.{spec}.python")

            # Verification is deliberately left ON. The exit code is the thing
            # under test, and a skipped verifier cannot disagree about anything.
            rc_native = run([native, src, native_out, f"--rules={spec}"]).returncode
            rc_python = run([python_bin(), os.path.join(REPO, "c3po.py"), src,
                             python_out, f"--rules={spec}",
                             "--engine=python"]).returncode

            problems = []
            got_native = (open(native_out, "rb").read()
                          if os.path.exists(native_out) else None)
            got_python = (open(python_out, "rb").read()
                          if os.path.exists(python_out) else None)
            if got_native != expected:
                problems.append("native bytes differ from the oracle")
            if got_python != expected:
                problems.append("python bytes differ from the oracle")
            if rc_native != rc_python:
                problems.append(
                    f"exit codes differ: native={rc_native} python={rc_python}")

            if problems:
                failures += 1
                print(f"FAIL {name} [{spec}]")
                for problem in problems:
                    print(f"     {problem}")
                if got_native != expected:
                    print(f"     native={_head(got_native)}")
                    print(f"     oracle={_head(expected)}")
                if got_python != expected:
                    print(f"     python={_head(got_python)}")
            elif args.verbose:
                print(f"ok   {name} [{spec}] {len(data)} -> {len(expected)} bytes, "
                      f"exit {rc_native}")

    print(f"\n{runs} runs, {failures} failures")
    if not args.keep:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)
    else:
        print(f"(files kept in {tmp})")
    return 1 if failures else 0


def _head(data: bytes | None, limit: int = 80) -> str:
    if data is None:
        return "<no output file>"
    return repr(data[:limit]) + ("..." if len(data) > limit else "")


if __name__ == "__main__":
    sys.exit(main())