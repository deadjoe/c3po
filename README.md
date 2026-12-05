# C3PO - INFO to Text Converter

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python Version](https://img.shields.io/badge/python-3.6%2B-blue.svg)](https://www.python.org/downloads/)
[![Dependency Management: uv](https://img.shields.io/badge/dependency%20management-uv-blue.svg)](https://github.com/astral-sh/uv)

A powerful and efficient tool for converting INFO format files to clean text format while preserving content integrity.

## Features

- **Two engines**: a Rust engine (`native/`, 696-819x the published speed on
  the 19 MiB benchmark) used automatically when it is built, and a pure Python
  fallback that needs no toolchain at all. See [PERFORMANCE.md](PERFORMANCE.md)
  for the measurements.
- **Deterministic output**: byte identical for any worker count, chunk size or
  scheduling order, checked against a byte level oracle by differential fuzzing
- **Efficient Processing**: Handles large files with parallel processing and automatic chunking
- **Content Validation**: Ensures the converted output maintains content integrity with detailed metrics
- **Format Cleaning**: Removes headers, separators, menu items, and control characters
- **Semantic Markup**: Optional feature to identify and mark semantic structures (tables, code blocks, lists, headings)
- **Comprehensive Logging**: Detailed logging system with configurable levels and color-coded output
- **Customizable**: Adjustable parameters for processing and validation

## Installation

### Using uv (Recommended)

```bash
# Clone the repository
git clone https://github.com/deadjoe/c3po.git
cd c3po

# Create and activate virtual environment with uv
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
uv pip install -r requirements.txt
```

### Using pip

```bash
# Clone the repository
git clone https://github.com/deadjoe/c3po.git
cd c3po

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
python c3po.py input_file.info output_file.txt [options]
```

### Building the native engine (optional)

```bash
cargo build --release --manifest-path native/Cargo.toml
```

Without a Rust toolchain everything still works: `--engine=auto` (the default)
uses the native engine when `native/target/release/c3po-native` exists and
falls back to pure Python otherwise. Set `C3PO_NATIVE=/path/to/binary` to pin a
specific build.

### Options

- `--engine=auto|python|native`: Engine selection (default: `auto`)
- `--rules=SPEC`: Rules to apply. `all`, `none`, or a comma separated list such
  as `headers,separator` or `all,-menu`. On `.info` and log corpora
  `--rules=all,-menu_items` is usually what you want: measured on a 19 MB MySQL
  information file, 98.3% of what `menu_items` deletes is a my.cnf section, a
  generated table row or an `[ERROR] ...` log line rather than a menu
  (`python3 tools/measure_menu_items.py`)
- `--blank-lines=drop|keep`: `drop` (default) removes a removed line completely,
  `keep` reproduces the legacy behaviour of leaving the blank line behind
- `--no-verify`: Skip content validation
- `--workers=N`: Set the number of worker threads (default: CPU count)
- `--stats`: Print a summary of what was removed
- `--stats-json=PATH`: Write the same summary as JSON
- `--debug`: Enable debug mode
- `--log=LEVEL`: Set log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
- `--enable-semantic-markers`: Enable semantic structure identification and marking
  (always uses the pure Python path)

### Examples

Basic conversion:

```bash
python c3po.py document.info document.txt
```

Convert with 4 worker threads and skip validation:

```bash
python c3po.py large_document.info large_document.txt --workers=4 --no-verify
```

Convert with semantic markup:

```bash
python c3po.py document.info document.txt --enable-semantic-markers
```

Convert with debug mode and detailed logging:

```bash
python c3po.py document.info document.txt --debug --log=DEBUG
```

Force the pure Python path and report what was removed:

```bash
python c3po.py document.info document.txt --engine=python --stats
```

Keep only the header and control character rules:

```bash
python c3po.py document.info document.txt --rules=headers,control_chars --no-verify
```

## Content Validation

The tool validates converted content using several metrics:

- **Paragraph Ratio**: Ensures paragraph structure is maintained (ideal: 0.5-1.5)
- **Content Length Ratio**: Checks overall content length preservation (ideal: 0.7-1.2)
- **Keyword Retention**: Verifies important keywords are preserved (ideal: >25%)
- **Content Similarity**: Samples content to ensure similarity (ideal: >10%)

## Semantic Markup

When enabled, the semantic processor identifies and marks various structures in the text:

- **SQL Code Blocks**: Identifies and formats SQL code sections
- **Tables**: Detects tabular data and preserves its structure
- **Lists**: Recognizes and formats bullet points and numbered lists
- **Headings**: Identifies section headings and maintains hierarchy

## Performance

Measured on `mysql-9.2.info` (19 MiB), 10 cores:

| engine | time | throughput | speedup |
|---|---:|---:|---:|
| published implementation | 12.27 s | 1.5 MiB/s | 1.0x |
| pure Python (`--engine=python`) | 1.05 s | 18.0 MiB/s | 11.7x |
| native engine, 1 worker | 0.018 s | 1075 MiB/s | 696x |
| native engine, 10 workers | 0.015 s | 1265 MiB/s | 819x |

The native engine reaches ~3.0 GiB/s on a 512 MiB file and ~3.1 GiB/s on a
2 GiB file. `mysql-9.2.info` is a ~19 MiB MySQL documentation info file that
is too large to ship in the repository; generate a synthetic corpus of the
same shape with `python3 tools/gen_big.py --mb 19 --out mysql-9.2.info`, or
point `--input` at any makeinfo style `.info` file. Reproduce with:

```bash
python3 tools/benchmark.py --input mysql-9.2.info --rounds 3
```

[PERFORMANCE.md](PERFORMANCE.md) documents the defects that were fixed in the
published implementation (commit `84314d6`) separately from the two bugs the
rewrite introduced and fixed itself, and how equivalence against a byte level
oracle is proven. The pure Python path and the native engine are byte identical
on every input the fuzzer generates; an earlier revision of these documents
described three differences as accepted, and they were defects.

- Memory usage scales efficiently with file size through chunked processing
- Parallel processing utilizes available CPU cores for optimal performance
- Automatic chunk size adjustment based on file size and available memory
- Output is independent of chunk size, worker count and scheduling order

## Tests

```bash
cargo build --release --manifest-path native/Cargo.toml  # native engine binary
cargo test  --release --manifest-path native/Cargo.toml  # engine unit tests
pip install -r requirements-dev.txt                      # pytest, dev only
python -m pytest tests -q                                # CLI, rules, defects
python3 tools/fuzz_equivalence.py --cases 250 --seed 1234 \
        --workers 1,2,3,5,7,11,16                        # differential fuzzing
python3 tools/check_edge_cases.py                        # empty/CRLF/UTF-8/oversized
```

The build is optional but recommended: without the binary the tests that need
it are skipped rather than failed, and the fuzz and edge case tools report
what is missing. To compare only the pure Python path, pass `--engines=python`
to the fuzzer.

The fuzzer compares the native engine *and* `c3po.py --engine=python` against
`tools/oracle.py`, an independent byte level specification, over 9 rule sets x
2 blank line modes x 7 worker counts. Latest campaign: 472,500 comparisons, no
mismatch. The Python path used to be excluded from that comparison, which is how
its three divergences shipped; `--script` / `--python` / `--engines` select the
candidates.

`tools/check_edge_cases.py` covers the inputs a random generator will not
produce on its own - an empty file, a file of nothing but newlines, CRLF and
mixed line endings, a BOM, invalid UTF-8, a lone surrogate, NUL bytes, a 5 MB
single line - and checks the output bytes *and* the **exit code** of both
engines. Byte identity alone was not enough: the two engines once disagreed
about the exit code on identical output. See PERFORMANCE.md sections 4b and 5a.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- The tqdm library for progress bar functionality
- Python's concurrent.futures for parallel processing capabilities
- Rust: `memmap2`, `memchr` and `rayon` in the native engine
