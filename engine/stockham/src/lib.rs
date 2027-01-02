//! aarch64-only f32 real-FFT implementation for Dussek's convolution path.
//!
//! The real-FFT split/combine wrapper is adapted from RealFFT 3.5.1 and the
//! power-of-two complex transform from Newspicel/RustFFT `faster-neon` (based on
//! RustFFT HEAD 02ef21d; see NOTICE.md).
//! Other engine code continues to use the normal `realfft` / RustFFT 6.4.1 crates.

#![allow(clippy::needless_range_loop)]
#![cfg(target_arch = "aarch64")]

mod complex_fft;
mod neon;

use std::marker::PhantomData;

use num_complex::Complex32;

use complex_fft::ComplexFft;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Direction {
    Forward,
    Inverse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FftError {
    InputBuffer(usize, usize),
    OutputBuffer(usize, usize),
    ScratchBuffer(usize, usize),
    InputValues(bool, bool),
}

fn compute_twiddle(index: usize, fft_len: usize) -> Complex32 {
    let constant = -2f64 * std::f64::consts::PI / fft_len as f64;
    let angle = constant * index as f64;
    Complex32::new(angle.cos() as f32, angle.sin() as f32)
}

fn zip3<A, B, C>(a: A, b: B, c: C) -> impl Iterator<Item = (A::Item, B::Item, C::Item)>
where
    A: IntoIterator,
    B: IntoIterator,
    C: IntoIterator,
{
    a.into_iter().zip(b.into_iter().zip(c)).map(|(x, (y, z))| (x, y, z))
}

/// Planner compatible with the small subset of RealFFT used by `Convolver`.
pub struct RealFftPlanner<T = f32> {
    _marker: PhantomData<T>,
}

impl<T> RealFftPlanner<T> {
    pub fn new() -> Self {
        Self { _marker: PhantomData }
    }
}

impl<T> Default for RealFftPlanner<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl RealFftPlanner<f32> {
    pub fn plan_fft_forward(&mut self, len: usize) -> RealToComplex {
        RealToComplex::new(len)
    }

    pub fn plan_fft_inverse(&mut self, len: usize) -> ComplexToReal {
        ComplexToReal::new(len)
    }
}

pub struct RealToComplex {
    twiddles: Box<[Complex32]>,
    length: usize,
    fft: ComplexFft,
    scratch_len: usize,
}

impl RealToComplex {
    pub fn new(length: usize) -> Self {
        assert!(length >= 32 && length.is_power_of_two(), "RealToComplex length must be a power of two >= 32, got {length}");
        let twiddle_count = if length % 4 == 0 { length / 4 } else { length / 4 + 1 };
        let twiddles: Box<[Complex32]> = (1..twiddle_count)
            .map(|i| compute_twiddle(i, length) * 0.5)
            .collect();
        let fft = ComplexFft::new(length / 2, Direction::Forward);
        let scratch_len = fft.get_outofplace_scratch_len();
        Self { twiddles, length, fft, scratch_len }
    }

    pub fn process_with_scratch(
        &self,
        input: &mut [f32],
        output: &mut [Complex32],
        scratch: &mut [Complex32],
    ) -> Result<(), FftError> {
        if input.len() != self.length {
            return Err(FftError::InputBuffer(self.length, input.len()));
        }
        let expected_output_buffer_size = self.length / 2 + 1;
        if output.len() != expected_output_buffer_size {
            return Err(FftError::OutputBuffer(expected_output_buffer_size, output.len()));
        }
        if scratch.len() < self.scratch_len {
            return Err(FftError::ScratchBuffer(self.scratch_len, scratch.len()));
        }
        let fftlen = self.length / 2;
        let buf_in = unsafe {
            let ptr = input.as_mut_ptr() as *mut Complex32;
            let len = input.len();
            std::slice::from_raw_parts_mut(ptr, len / 2)
        };
        unsafe {
            self.fft.process_outofplace_with_scratch(buf_in, &mut output[0..fftlen], scratch);
        }
        let (mut output_left, mut output_right) = output.split_at_mut(output.len() / 2);
        match (output_left.first_mut(), output_right.last_mut()) {
            (Some(first_element), Some(last_element)) => {
                let first_value = *first_element;
                *first_element = Complex32::new(first_value.re + first_value.im, 0.0);
                *last_element = Complex32::new(first_value.re - first_value.im, 0.0);
                output_left = &mut output_left[1..];
                let right_len = output_right.len();
                output_right = &mut output_right[..right_len - 1];
            }
            _ => return Ok(()),
        }
        for (twiddle, out, out_rev) in zip3(
            self.twiddles.iter(),
            output_left.iter_mut(),
            output_right.iter_mut().rev(),
        ) {
            let sum = *out + *out_rev;
            let diff = *out - *out_rev;
            let half = 0.5f32;
            let twiddled_re_sum = sum * twiddle.re;
            let twiddled_im_sum = sum * twiddle.im;
            let twiddled_re_diff = diff * twiddle.re;
            let twiddled_im_diff = diff * twiddle.im;
            let half_sum_re = half * sum.re;
            let half_diff_im = half * diff.im;
            let output_twiddled_real = twiddled_re_sum.im + twiddled_im_diff.re;
            let output_twiddled_im = twiddled_im_sum.im - twiddled_re_diff.re;
            *out = Complex32::new(half_sum_re + output_twiddled_real, half_diff_im + output_twiddled_im);
            *out_rev = Complex32::new(half_sum_re - output_twiddled_real, output_twiddled_im - half_diff_im);
        }
        if output.len() % 2 == 1 {
            if let Some(center_element) = output.get_mut(output.len() / 2) {
                center_element.im = -center_element.im;
            }
        }
        Ok(())
    }

    pub fn make_scratch_vec(&self) -> Vec<Complex32> { vec![Complex32::new(0.0, 0.0); self.scratch_len] }
}

pub struct ComplexToReal {
    twiddles: Box<[Complex32]>,
    length: usize,
    fft: ComplexFft,
    scratch_len: usize,
}

impl ComplexToReal {
    pub fn new(length: usize) -> Self {
        assert!(length >= 32 && length.is_power_of_two(), "ComplexToReal length must be a power of two >= 32, got {length}");
        let twiddle_count = if length % 4 == 0 { length / 4 } else { length / 4 + 1 };
        let twiddles: Box<[Complex32]> = (1..twiddle_count)
            .map(|i| compute_twiddle(i, length).conj())
            .collect();
        let fft = ComplexFft::new(length / 2, Direction::Inverse);
        let scratch_len = fft.get_outofplace_scratch_len();
        Self { twiddles, length, fft, scratch_len }
    }

    pub fn process_with_scratch(
        &self,
        input: &mut [Complex32],
        output: &mut [f32],
        scratch: &mut [Complex32],
    ) -> Result<(), FftError> {
        let expected_input_buffer_size = self.length / 2 + 1;
        if input.len() != expected_input_buffer_size {
            return Err(FftError::InputBuffer(expected_input_buffer_size, input.len()));
        }
        if output.len() != self.length {
            return Err(FftError::OutputBuffer(self.length, output.len()));
        }
        if scratch.len() < self.scratch_len {
            return Err(FftError::ScratchBuffer(self.scratch_len, scratch.len()));
        }
        if input.is_empty() {
            return Ok(());
        }
        let first_invalid = if input[0].im != 0.0 { input[0].im = 0.0; true } else { false };
        let last_invalid = if input[input.len() - 1].im != 0.0 { input[input.len() - 1].im = 0.0; true } else { false };
        let (mut input_left, mut input_right) = input.split_at_mut(input.len() / 2);
        match (input_left.first_mut(), input_right.last_mut()) {
            (Some(first_input), Some(last_input)) => {
                let first_sum = *first_input + *last_input;
                let first_diff = *first_input - *last_input;
                *first_input = Complex32::new(first_sum.re - first_sum.im, first_diff.re - first_diff.im);
                input_left = &mut input_left[1..];
                let right_len = input_right.len();
                input_right = &mut input_right[..right_len - 1];
            }
            _ => return Ok(()),
        }
        for (twiddle, fft_input, fft_input_rev) in zip3(
            self.twiddles.iter(),
            input_left.iter_mut(),
            input_right.iter_mut().rev(),
        ) {
            let sum = *fft_input + *fft_input_rev;
            let diff = *fft_input - *fft_input_rev;
            let twiddled_re_sum = sum * twiddle.re;
            let twiddled_im_sum = sum * twiddle.im;
            let twiddled_re_diff = diff * twiddle.re;
            let twiddled_im_diff = diff * twiddle.im;
            let output_twiddled_real = twiddled_re_sum.im + twiddled_im_diff.re;
            let output_twiddled_im = twiddled_im_sum.im - twiddled_re_diff.re;
            *fft_input = Complex32::new(sum.re - output_twiddled_real, diff.im - output_twiddled_im);
            *fft_input_rev = Complex32::new(sum.re + output_twiddled_real, -output_twiddled_im - diff.im);
        }
        if input.len() % 2 == 1 {
            let center_element = input[input.len() / 2];
            let doubled = center_element + center_element;
            input[input.len() / 2] = doubled.conj();
        }
        let buf_out = unsafe {
            let ptr = output.as_mut_ptr() as *mut Complex32;
            let len = output.len();
            std::slice::from_raw_parts_mut(ptr, len / 2)
        };
        unsafe {
            self.fft.process_outofplace_with_scratch(&mut input[..buf_out.len()], buf_out, scratch);
        }
        if first_invalid || last_invalid {
            return Err(FftError::InputValues(first_invalid, last_invalid));
        }
        Ok(())
    }

    pub fn make_scratch_vec(&self) -> Vec<Complex32> { vec![Complex32::new(0.0, 0.0); self.scratch_len] }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_round_trip_and_impulse() {
        for &n in &[32usize, 64, 128, 256, 512, 1024, 2048, 4096] {
            let mut planner = RealFftPlanner::<f32>::new();
            let fwd = planner.plan_fft_forward(n);
            let inv = planner.plan_fft_inverse(n);
            let mut input: Vec<f32> = (0..n).map(|i| (((i * 37) % 101) as f32 / 50.0) - 1.0).collect();
            let orig = input.clone();
            let mut spec = vec![Complex32::new(0.0, 0.0); n / 2 + 1];
            let mut out = vec![0.0f32; n];
            let mut sf = fwd.make_scratch_vec();
            let mut si = inv.make_scratch_vec();
            fwd.process_with_scratch(&mut input, &mut spec, &mut sf).unwrap();
            inv.process_with_scratch(&mut spec, &mut out, &mut si).unwrap();
            let scale = 1.0 / n as f32;
            let max_err = orig.iter().zip(&out).map(|(a, b)| (a - b * scale).abs()).fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "n={n} max_err={max_err}");
        }
    }
}
