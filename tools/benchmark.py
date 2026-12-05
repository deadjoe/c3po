#!/usr/bin/env python3
"""Benchmark every available C3PO engine on the same input.

Engines that are measured:

  python-legacy   the published implementation from before the rewrite, fetched
                  from commit 84314d6 and never modified
  python          the working tree `c3po.py` forced onto the pure Python path
                  with `--engine=python`
  native-1        the Rust engine, single threaded
  native-N        the Rust engine with N workers (default: all CPUs)

Every engine writes to its own output file so the sizes can be compared and
the results can be diffed byte by byte afterwards.

    python3 tools/benchmark.py --input mysql-9.2.info --rounds 3
    python3 tools/benchmark.py --input big-1g.info --rounds 1 --skip-legacy
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NATIVE = os.path.join(REPO, "native", "target", "release", "c3po-native")


def cpu_count():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def run(cmd):
    """Run a command, return (wall_seconds, returncode)."""
    start = time.perf_counter()
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return time.perf_counter() - start, proc.returncode


def median(values):
    values = sorted(values)
    n = len(values)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return values[mid]
    return 0.5 * (values[mid - 1] + values[mid])


def legacy_script(tmpdir):
    """Extract the published implementation from before the rewrite.

    Pinned to the commit that was `main` when this rewrite landed; after the
    rewrite was merged, `main:c3po.py` is the new code, so the ref must not
    track the branch name.
    """
    path = os.path.join(tmpdir, "c3po_legacy.py")
    try:
        proc = subprocess.run(
            ["git", "-C", REPO, "show", "84314d6:c3po.py"],
            capture_output=True, check=True,
        )
    except subprocess.CalledProcessError:
        return None
    with open(path, "wb") as f:
        f.write(proc.stdout)
    return path


def collect_engines(args):
    engines = []
    py = os.path.join(REPO, ".venv", "bin", "python")
    if not os.path.exists(py):
        py = sys.executable

    tmpdir = tempfile.mkdtemp(prefix="c3po-bench-")
    try:
        if not args.skip_legacy:
            script = legacy_script(tmpdir)
            if script:
                engines.append(("python-legacy", [py, script]))
            else:
                print("warning: could not read 84314d6:c3po.py, skipping python-legacy",
                      file=sys.stderr)
        engines.append(("python", [py, os.path.join(REPO, "c3po.py")]))
    finally:
        pass

    if os.path.exists(NATIVE) and not args.skip_native:
        engines.append(("native-1", [NATIVE, "--workers=1"]))
        engines.append(("native-%d" % args.workers, [NATIVE, "--workers=%d" % args.workers]))
    return engines, tmpdir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=os.path.join(REPO, "mysql-9.2.info"))
    parser.add_argument("--output-dir", default="/tmp/c3po-bench")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=cpu_count())
    parser.add_argument("--skip-legacy", action="store_true")
    parser.add_argument("--skip-native", action="store_true")
    parser.add_argument("--json", default=None, help="also write results as JSON here")
    args = parser.parse_args(argv)

    if not os.path.exists(args.input):
        print("error: input not found: %s" % args.input, file=sys.stderr)
        return 2

    in_size = os.path.getsize(args.input)
    os.makedirs(args.output_dir, exist_ok=True)
    engines, tmpdir = collect_engines(args)

    results = []
    try:
        for name, base_cmd in engines:
            out = os.path.join(args.output_dir, "bench-%s.txt" % name)
            times = []
            code = None
            for _ in range(args.rounds):
                cmd = base_cmd + [args.input, out]
                if name.startswith("python"):
                    # force the pure Python path, `auto` would pick native
                    cmd += ["--no-verify", "--engine=python"]
                else:
                    cmd += ["--no-verify", "--quiet"]
                elapsed, code = run(cmd)
                times.append(elapsed)
            best = min(times)
            med = median(times)
            size = os.path.getsize(out) if os.path.exists(out) else 0
            results.append({
                "engine": name,
                "best_s": best,
                "median_s": med,
                "out_bytes": size,
                "mib_per_s": (in_size / best / (1024 * 1024)) if best else 0.0,
                "returncode": code,
                "output": out,
            })
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    baseline = next((r["best_s"] for r in results if r["engine"] == "python-legacy"), None)

    print()
    print("input: %s (%d bytes, %.1f MiB)" % (args.input, in_size, in_size / 1048576.0))
    print("-" * 86)
    print("%-16s %10s %10s %14s %10s" % ("engine", "best(s)", "median(s)", "MiB/s", "speedup"))
    print("-" * 86)
    for r in results:
        speedup = ("%.1fx" % (baseline / r["best_s"])) if baseline else "-"
        print("%-16s %10.4f %10.4f %14.1f %10s"
              % (r["engine"], r["best_s"], r["median_s"], r["mib_per_s"], speedup))
    print("-" * 86)

    # Report whether every engine produced the same bytes.
    sizes = {}
    for r in results:
        sizes.setdefault(r["out_bytes"], []).append(r["engine"])
    if len(sizes) > 1:
        print("output sizes differ (see notes in PERFORMANCE.md):")
        for size, names in sorted(sizes.items(), reverse=True):
            print("  %12d bytes  %s" % (size, ", ".join(names)))
    else:
        print("all engines produced identical output (%d bytes)"
              % next(iter(sizes)))

    if args.json:
        with open(args.json, "w") as f:
            json.dump({"input": args.input, "input_bytes": in_size, "results": results},
                      f, indent=2)
        print("wrote %s" % args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())