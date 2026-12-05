#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reference ("oracle") implementation of the C3PO cleaning specification.

This module is deliberately simple and slow: it exists so the native engine can
be checked against an obviously correct implementation, byte for byte. It is
also the executable specification of every rule.

Semantics
---------
The document is split into paragraphs on ``\n\n``. Each paragraph is transformed
independently, which makes the result a pure function of the input (it does not
depend on chunk size, worker count or scheduling order). Rules run in this
order inside a paragraph:

1. ``headers``       drop lines whose trimmed form is ``***...***``
2. ``separator``     drop lines whose trimmed form is 3+ of ``-``/``=``/``_``
3. ``menu``          drop a ``[...menu...]`` line and the rest of the paragraph
4. ``menu_items``    if the paragraph starts with ``[name]`` keep only ``name``
5. ``control_chars`` drop ``[\\x00-\\x08\\x0B\\x0C\\x0E-\\x1F\\x7F-\\x9F]``

Paragraphs are rejoined with ``\n\n`` and finally every run of 3+ newlines is
collapsed into exactly two (``empty_lines``).

Usage::

    python tools/oracle.py input.info output.txt [--rules=SPEC]
"""

from __future__ import annotations

import argparse
import sys

RULE_NAMES = (
    "headers",
    "separator",
    "menu",
    "menu_items",
    "control_chars",
    "empty_lines",
)

WS = b" \t\n\r\x0b\x0c"
CTRL = (
    bytes(range(0x00, 0x09))
    + b"\x0b\x0c"
    + bytes(range(0x0E, 0x20))
    + bytes(range(0x7F, 0xA0))
)
_CTRL_SET = frozenset(CTRL)
_WS_SET = frozenset(WS)
_SEP_SET = frozenset(b"-=_")


def parse_rules(spec: str) -> dict:
    """Turn a rule specification into a rule dictionary.

    `all` and `none` are the whole set. Anything else is an explicit list and
    means *exactly those rules*: a rule that is not mentioned is off. A leading
    `-` disables one rule. This matches the native engine and `c3po.py`.
    """
    spec = (spec or "all").strip()
    if spec == "all":
        return {name: True for name in RULE_NAMES}
    if spec == "none":
        return {name: False for name in RULE_NAMES}
    rules = {name: False for name in RULE_NAMES}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if part.startswith("-"):
            name = part[1:].strip()
            if name not in RULE_NAMES:
                raise SystemExit(f"unknown rule: {name}")
            rules[name] = False
        elif part in ("all", "none"):
            # accepted inside a list so that `none,headers` reads the way it
            # looks
            on = part == "all"
            rules = {name: on for name in RULE_NAMES}
        elif part in RULE_NAMES:
            rules[part] = True
        else:
            raise SystemExit(f"unknown rule: {part}")
    return rules


def _trimmed(line: bytes) -> bytes:
    return line.strip(WS)


def _is_header(trimmed: bytes) -> bool:
    return trimmed.startswith(b"***") and b"***" in trimmed[3:]


def _is_separator(trimmed: bytes) -> bool:
    return len(trimmed) >= 3 and all(c in _SEP_SET for c in trimmed)


def _is_menu_line(trimmed: bytes) -> bool:
    return (
        trimmed.startswith(b"[")
        and trimmed.endswith(b"]")
        and len(trimmed) > 2
        and b"menu" in trimmed
    )


def _line_rules(par: bytes, rules: dict, keep_blank: bool = False) -> bytes:
    out = bytearray()
    n = len(par)
    pos = 0
    while pos < n:
        j = par.find(b"\n", pos)
        end = n if j < 0 else j
        line = par[pos:end]
        trimmed = _trimmed(line)
        drop = False
        if rules["headers"] and _is_header(trimmed):
            drop = True
        elif rules["separator"] and _is_separator(trimmed):
            drop = True
        if not drop and rules["menu"] and _is_menu_line(trimmed):
            break  # the rest of the paragraph belongs to the menu area
        if not drop:
            out += line
        if j >= 0 and (not drop or keep_blank):
            out += b"\n"
        if j < 0:
            break
        pos = j + 1
    return bytes(out)


def _menu_items(par: bytes, rules: dict) -> bytes:
    if not rules["menu_items"]:
        return par
    stripped = par.strip(WS)
    if stripped.startswith(b"["):
        end = stripped.find(b"]", 1)
        if end > 1:
            return stripped[1:end]
    return par


def _control_chars(par: bytes, rules: dict) -> bytes:
    if not rules["control_chars"]:
        return par
    out = bytearray()
    i = 0
    n = len(par)
    while i < n:
        b = par[i]
        if b < 0x80:
            if b not in _CTRL_SET:
                out.append(b)
            i += 1
        else:
            if b == 0xC2 and i + 1 < n and 0x80 <= par[i + 1] <= 0x9F:
                i += 2  # a C1 control character encoded in UTF-8
                continue
            out += par[i : i + 1]
            i += 1
    return bytes(out)


def _collapse_blank_lines(data: bytes) -> bytes:
    out = bytearray()
    run = 0
    for b in data:
        if b == 0x0A:
            run += 1
            continue
        if run:
            out += b"\n" * min(run, 2)
            run = 0
        out.append(b)
    if run:
        out += b"\n" * min(run, 2)
    return bytes(out)


def clean_paragraph(par: bytes, rules: dict, keep_blank: bool = False) -> bytes:
    if not par:
        return par
    if rules["headers"] or rules["separator"] or rules["menu"]:
        par = _line_rules(par, rules, keep_blank)
    par = _menu_items(par, rules)
    par = _control_chars(par, rules)
    return par


def convert(data: bytes, rules: dict, keep_blank: bool = False) -> bytes:
    paragraphs = data.split(b"\n\n")
    out = []
    for i, par in enumerate(paragraphs):
        out.append(clean_paragraph(par, rules, keep_blank))
        if i != len(paragraphs) - 1:
            out.append(b"\n\n")
    result = b"".join(out)
    if rules["empty_lines"]:
        result = _collapse_blank_lines(result)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--rules", default="all")
    parser.add_argument("--blank-lines", default="drop", choices=["drop", "keep"])
    args = parser.parse_args(argv)

    rules = parse_rules(args.rules)
    with open(args.input, "rb") as fh:
        data = fh.read()
    result = convert(data, rules, keep_blank=args.blank_lines == "keep")
    with open(args.output, "wb") as fh:
        fh.write(result)
    print(f"oracle: {len(data)} -> {len(result)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())