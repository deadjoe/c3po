//! c3po_native - high performance INFO -> text cleaning engine.
//!
//! The engine is a single-pass, byte oriented pipeline:
//!
//! * the input is memory mapped (no userland copy of the whole file),
//! * the document is split into *paragraphs* (`\n\n` delimited) and each
//!   paragraph is transformed independently,
//! * paragraphs are processed in parallel with Rayon, so ranges are assigned to
//!   physical cores instead of fighting the GIL like the Python threads do,
//! * every rule is a hand written byte scanner (no backtracking regex engine),
//!   therefore worst case complexity is linear in the input size.
//!
//! Because paragraphs are the unit of work and paragraph boundaries are only
//! ever `\n\n`, the output is a pure function of the input: it no longer
//! depends on chunk size, worker count or scheduling order.

pub mod engine;
pub mod verify;

pub use engine::{Engine, Rules, Stats};
pub use verify::{verify, VerifyOptions, VerifyReport};
