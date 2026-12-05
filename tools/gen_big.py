#!/usr/bin/env python3
"""Generate a synthetic MySQL-documentation style `.info` file for benchmarks.

The output looks enough like a real `mysql-9.2.info` (makeinfo HTML-ish plain
text: banners, separators, option blocks, indented code) that the native
engine's rule counters behave like they do on a real document.

    python3 tools/gen_big.py --mb 1024 --out /tmp/c3po-bench/big-1g.info

Deterministic: the same arguments always produce the same bytes.
"""

import argparse
import os
import sys

# A "paragraph" template with the constructs the rules care about.
BLOCK = (
    b"     12.6.1.13 Some Routine Name\n"
    b"\n"
    b"     **************************************** 1. row ***************************\n"
    b"\n"
    b"          ID: 1\n"
    b"select_type: SIMPLE\n"
    b"          table: t1\n"
    b"         type: ref\n"
    b"possible_keys: idx_a,idx_b\n"
    b"          key: idx_a\n"
    b"      key_len: 4\n"
    b"          ref: const\n"
    b"         rows: 1\n"
    b"        Extra: Using index condition\n"
    b"\n"
    b"     [Options Menu]\n"
    b"\n"
    b"     [mysqld]\n"
    b"     # set basedir to your installation path\n"
    b"     basedir=E:/mysql\n"
    b"     # set datadir to the location of your data directory\n"
    b"     datadir=E:/mydata/data\n"
    b"\n"
    b"-------------------------------------------------------------------------------\n"
    b"\n\n"
    b"This is a longer paragraph of ordinary prose that describes what the\n"
    b"routine does, including a couple of \\G terminated queries such as:\n"
    b"\n"
    b"          mysql> EXPLAIN FORMAT=JSON SELECT 1\\G\n"
    b"          *************************** 1. row ***************************\n"
    b"          EXPLAIN: {\n"
    b"            \"query\": \"/* select#1 */ select 1 AS `1`\",\n"
    b"            \"cost\": 1.0\n"
    b"          }\n"
    b"\n"
    b"To remove a service with administrative privileges, run:\n"
    b"\n"
    b"          C:\\> SC DELETE mysql\n"
    b"          [SC] DeleteService SUCCESS\n"
    b"\n"
)

TEMPLATE = (
    b"This is manual.info.tmp, produced by makeinfo version 6.5 from\n"
    b"manual.info.tpl.\n"
    b"\n"
)


def generate(target_bytes, out_path, chunk=None):
    """Write a deterministic synthetic document of at least target_bytes."""
    chunk = chunk or BLOCK
    written = 0
    index = 0
    with open(out_path, "wb") as f:
        f.write(TEMPLATE)
        written += len(TEMPLATE)
        while written < target_bytes:
            f.write(chunk.replace(b"Some Routine Name", b"Some Routine Name %d" % index))
            index += 1
            written += len(chunk)
    return out_path, index


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mb", type=float, default=1024.0, help="target size in MiB")
    parser.add_argument("--out", default=None, help="output path")
    args = parser.parse_args(argv)

    target = int(args.mb * 1024 * 1024)
    out = args.out or os.path.join("/tmp", "c3po-bench", "big-%gmb.info" % args.mb)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    path, blocks = generate(target, out)
    size = os.path.getsize(path)
    print("wrote %s: %d bytes (%d blocks) -> %.1f MB/s of generator" % (path, size, blocks, 0.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())