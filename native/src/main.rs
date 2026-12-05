//! c3po-native command line interface.
//!
//! The flag surface is a superset of the Python CLI so it can be used as a
//! drop-in replacement: `c3po.py` shells out to this binary when it is present.

use c3po_native::engine::{detect_workers, Engine, Rules, Stats};
use c3po_native::verify::{verify, VerifyOptions};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

const VERSION: &str = concat!("c3po-native ", env!("CARGO_PKG_VERSION"));

struct Args {
    input: PathBuf,
    output: PathBuf,
    verify: bool,
    workers: usize,
    rules: String,
    stats: bool,
    stats_json: Option<PathBuf>,
    bench: Option<f64>,
    quiet: bool,
    log_level: String,
    blank_lines: String,
}

fn usage() -> String {
    format!(
        "{VERSION} - native INFO -> text converter\n\n\
         USAGE:\n    c3po-native INPUT OUTPUT [OPTIONS]\n\n\
         OPTIONS:\n\
         \x20   --no-verify            skip content integrity verification\n\
         \x20   --workers=N          parallel workers (default: all cores)\n\
         \x20   --rules=SPEC         all | none | comma list, '-' disables one rule\n\
         \x20                        rules: headers, separator, menu, menu_items,\n\
         \x20                        control_chars, empty_lines\n\
         \x20   --stats              print per rule removal statistics\n\
         \x20   --stats-json=PATH    write statistics as JSON\n\
         \x20   --bench=SECONDS      run the conversion repeatedly for benchmarking\n\
         \x20   --blank-lines=MODE    drop (default) | keep - what to do with the\n         \x20                        newline of a removed banner/separator line\n         \x20   --log=LEVEL          silent | error | info (default: info)\n\
         \x20   -q, --quiet          no progress output\n\
         \x20   -h, --help           show this help\n\
         \x20   -V, --version        show version\n",
        VERSION = VERSION
    )
}

fn parse_args(argv: Vec<String>) -> Result<Args, String> {
    let mut positional: Vec<PathBuf> = Vec::new();
    let mut args = Args {
        input: PathBuf::new(),
        output: PathBuf::new(),
        verify: true,
        workers: detect_workers(),
        rules: "all".to_string(),
        stats: false,
        stats_json: None,
        bench: None,
        quiet: false,
        log_level: "info".to_string(),
        blank_lines: "drop".to_string(),
    };

    let mut it = argv.into_iter().peekable();
    it.next();
    while let Some(arg) = it.next() {
        let (key, value) = match arg.split_once('=') {
            Some((k, v)) => (k.to_string(), Some(v.to_string())),
            None => (arg.clone(), None),
        };
        match key.as_str() {
            "--no-verify" => args.verify = false,
            "--workers" => {
                let v = value
                    .or_else(|| it.next())
                    .ok_or("--workers needs a value")?;
                args.workers = v.parse().map_err(|_| "invalid --workers value")?;
            }
            "--rules" => {
                args.rules = value.ok_or("--rules needs a value")?;
            }
            "--stats" => args.stats = true,
            "--stats-json" => {
                args.stats_json = Some(PathBuf::from(value.ok_or("--stats-json needs a value")?));
            }
            "--bench" => {
                args.bench = Some(
                    value
                        .ok_or("--bench needs a value")?
                        .parse()
                        .map_err(|_| "invalid --bench value")?,
                );
            }
            "--log" => args.log_level = value.ok_or("--log needs a value")?,
            "--blank-lines" => {
                args.blank_lines = value.ok_or("--blank-lines needs a value")?;
            }
            "-q" | "--quiet" => {
                args.quiet = true;
                args.log_level = "silent".to_string();
            }
            "-h" | "--help" => {
                println!("{}", usage());
                std::process::exit(0);
            }
            "-V" | "--version" => {
                println!("{VERSION}");
                std::process::exit(0);
            }
            other if other.starts_with('-') => return Err(format!("unknown option '{other}'")),
            _ => positional.push(PathBuf::from(arg)),
        }
    }

    if positional.len() < 2 {
        return Err("INPUT and OUTPUT are required".to_string());
    }
    args.input = positional[0].clone();
    args.output = positional[1].clone();
    Ok(args)
}

fn stats_json(stats: &Stats, elapsed: f64, rules: &Rules) -> String {
    let enabled: Vec<String> = rules.enabled().iter().map(|s| s.to_string()).collect();
    format!(
        "{{\n  \"input_bytes\": {},\n  \"output_bytes\": {},\n  \"removed_bytes\": {},\n  \
         \"paragraphs\": {},\n  \"lines\": {},\n  \"elapsed_seconds\": {:.6},\n  \
         \"megabytes_per_second\": {:.2},\n  \"rules\": {},\n  \"rules_detail\": {{\n    \
         \"headers\": {},\n    \"separator\": {},\n    \"menu\": {},\n    \"menu_items\": {},\n    \
         \"control_chars\": {},\n    \"blank_lines_collapsed\": {}\n  }}\n}}",
        stats.input_bytes,
        stats.output_bytes,
        stats.removed_bytes(),
        stats.paragraphs,
        stats.lines,
        elapsed,
        stats.input_bytes as f64 / 1_048_576.0 / elapsed.max(1e-9),
        serde_list(&enabled),
        stats.headers_removed,
        stats.separators_removed,
        stats.menu_removed,
        stats.menu_items_removed,
        stats.control_chars_removed,
        stats.blank_lines_collapsed
    )
}

fn serde_list(items: &[String]) -> String {
    let inner: Vec<String> = items.iter().map(|s| format!("\"{s}\"")).collect();
    format!("[{}]", inner.join(", "))
}

fn render_stats(stats: &Stats, elapsed: f64) -> String {
    let mbs = stats.input_bytes as f64 / 1_048_576.0 / elapsed.max(1e-9);
    format!(
        "  input: {} bytes -> output: {} bytes ({} removed, {:.4}s, {:.1} MB/s)\n\
         \x20 paragraphs: {}\n\
         \x20 lines: {}\n\
         \x20 header lines removed: {}\n\
         \x20 separator lines removed: {}\n\
         \x20 menu blocks removed: {}\n\
         \x20 menu-item blocks collapsed: {}\n\
         \x20 control characters removed: {}\n\
         \x20 redundant newlines collapsed: {}",
        stats.input_bytes,
        stats.output_bytes,
        stats.removed_bytes(),
        elapsed,
        mbs,
        stats.paragraphs,
        stats.lines,
        stats.headers_removed,
        stats.separators_removed,
        stats.menu_removed,
        stats.menu_items_removed,
        stats.control_chars_removed,
        stats.blank_lines_collapsed
    )
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().collect();
    let args = match parse_args(argv) {
        Ok(a) => a,
        Err(err) => {
            eprintln!("error: {err}\n\n{}", usage());
            return ExitCode::from(2);
        }
    };

    let rules = match Rules::parse(&args.rules) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
    };
    let mut engine = Engine::new(rules, args.workers);
    engine.keep_blank_lines = match args.blank_lines.as_str() {
        "drop" => false,
        "keep" | "keep-blank" => true,
        other => {
            // The message has to name every accepted value. It used to say
            // "'drop' or 'keep'" while this match also accepted "keep-blank",
            // so a caller who got this error was told about a two value choice
            // when three values work. The Python path has the same check and
            // now the same wording.
            eprintln!("error: --blank-lines must be 'drop', 'keep' or 'keep-blank', got '{other}'");
            return ExitCode::from(2);
        }
    };
    let verbose = args.log_level != "silent" && !args.quiet;

    if let Some(seconds) = args.bench {
        return bench(&engine, &args.input, &args.output, seconds, verbose);
    }

    let started = Instant::now();
    let stats = match engine.convert_file(&args.input, &args.output) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(1);
        }
    };
    let elapsed = started.elapsed().as_secs_f64();

    if args.stats || verbose {
        println!("{}", render_stats(&stats, elapsed));
    }
    if let Some(path) = &args.stats_json {
        if let Err(err) = std::fs::write(path, stats_json(&stats, elapsed, &rules)) {
            eprintln!("error: cannot write {}: {err}", path.display());
            return ExitCode::from(1);
        }
    }

    if args.verify {
        let original = std::fs::read(&args.input).unwrap_or_default();
        let processed = std::fs::read(&args.output).unwrap_or_default();
        let removed_ratio = if stats.input_bytes > 0 {
            stats.removed_bytes() as f64 / stats.input_bytes as f64
        } else {
            0.0
        };
        let options = VerifyOptions {
            removed_ratio,
            ..VerifyOptions::default()
        };
        let report = verify(&original, &processed, &options);
        if verbose {
            println!(
                "{} ",
                if report.passed {
                    "verification passed"
                } else {
                    "verification FAILED"
                }
            );
            println!("{}", report.render());
        }
        if !report.passed {
            return ExitCode::from(1);
        }
    }

    ExitCode::SUCCESS
}

fn bench(
    engine: &Engine,
    input: &std::path::Path,
    _output: &std::path::Path,
    seconds: f64,
    verbose: bool,
) -> ExitCode {
    let data = match std::fs::read(input) {
        Ok(d) => d,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(1);
        }
    };
    let dev_null = std::env::var("C3PO_BENCH_SINK").unwrap_or_else(|_| "/dev/null".to_string());
    let mut iterations = 0u64;
    let mut total = 0.0f64;
    let mut best = f64::INFINITY;
    let deadline = Instant::now() + std::time::Duration::from_secs_f64(seconds);
    while Instant::now() < deadline || iterations == 0 {
        let t = Instant::now();
        let (out, _stats) = engine.convert_bytes(&data);
        let elapsed = t.elapsed().as_secs_f64();
        // keep the result alive so the optimiser cannot delete the work
        std::hint::black_box(&out);
        let _ = std::fs::write(&dev_null, b"");
        iterations += 1;
        total += elapsed;
        best = best.min(elapsed);
        if elapsed > seconds * 4.0 {
            break;
        }
    }
    let avg = total / iterations as f64;
    let mbs = data.len() as f64 / 1_048_576.0 / avg;
    if verbose {
        println!(
            "bench: {} iterations, avg {:.4}s, best {:.4}s, {:.1} MB/s (input {} bytes)",
            iterations,
            avg,
            best,
            mbs,
            data.len()
        );
    } else {
        println!(
            "{avg:.6}\t{best:.6}\t{mbs:.2}\t{}\t{iterations}",
            data.len()
        );
    }
    ExitCode::SUCCESS
}
