//! aarch64-only complex FFT wrapper around the NEON Stockham kernel.

use num_complex::Complex32;
use crate::Direction;
use crate::neon::StockhamF32;

pub(crate) struct ComplexFft {
    inner: StockhamF32,
}

impl ComplexFft {
    pub fn new(n: usize, direction: Direction) -> Self {
        assert!(n >= 16 && n.is_power_of_two(), "FFT length must be a power of two >= 16, got {n}");
        Self { inner: StockhamF32::new(n, direction) }
    }

    pub fn get_outofplace_scratch_len(&self) -> usize { 0 }

    pub unsafe fn process_outofplace_with_scratch(
        &self,
        input: &mut [Complex32],
        output: &mut [Complex32],
        scratch: &mut [Complex32],
    ) {
        unsafe { self.inner.process_outofplace_with_scratch(input, output, scratch) }
    }
}
