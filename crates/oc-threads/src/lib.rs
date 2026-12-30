//! Frame threading for video decoders.
//!
//! A decoder that works on several pictures at a time needs two things that
//! do not depend on the codec:
//!
//! * [`Workers`], threads that take whole pictures in decoding order and keep
//!   their buffers from one to the next.
//! * [`Progress`], through which the thread that decodes a picture tells those
//!   that predict from it how many of its rows are final.
//!
//! What a picture looks like in memory, which rows a filter may still change
//! and what a slice needs from the ones before it stay with the codec.
//!
//! Together they cannot deadlock as long as the codec keeps to one rule: a
//! picture waits only for pictures handed out before it. The oldest unfinished
//! picture then waits for nothing and has a thread, so it ends, and with it
//! every wait.

#![forbid(unsafe_code)]

mod progress;
mod workers;

pub use progress::Progress;
pub use workers::Workers;
