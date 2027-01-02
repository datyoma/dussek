# Third-party code notice

This crate contains code adapted from:

- **RustFFT** (`https://github.com/ejmahler/RustFFT`), commit
  `02ef21d4cd6333e77b4e17957ac1695ffa80d119` (HEAD after 6.4.1):
  the f32 NEON Stockham FFT and parallel 2/4/8/16-point butterflies in
  `src/neon.rs` from Newspicel/RustFFT's `faster-neon` branch (commit
  `d161720d51d4a38f3923936ffa1bf812ca7cd192`, based on upstream HEAD
  `02ef21d`), specialized for the power-of-two sizes used by Dussek's
  convolver. RustFFT is licensed under MIT OR Apache-2.0;
  see `LICENSE-RustFFT-MIT` and `LICENSE-RustFFT-APACHE`.

- **RealFFT** (`https://github.com/HEnquist/realfft`), version 3.5.1: the
  even-length real-to-complex and complex-to-real split/combine wrapper logic
  in `src/lib.rs`, specialized to f32. RealFFT is licensed under MIT OR
  Apache-2.0; see `LICENSE-RealFFT`.

The scalar radix-2 fallback and the dispatch/planner glue are original to
Dussek. This aarch64-only crate is used by the real-time `Convolver` on AArch64; other architectures, and the rest of the engine, continue to use the unmodified `realfft`/RustFFT 6.4.1 crates.
