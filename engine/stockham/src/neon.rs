//! f32 NEON Stockham FFT kernels adapted from Newspicel/RustFFT `faster-neon`
//! (commit d161720, based on RustFFT HEAD 02ef21d). Specialized for the
//! power-of-two f32 transforms needed by Dussek's convolver.
#![allow(dead_code)]

use core::arch::aarch64::*;
use num_complex::Complex32;
use std::f64::consts::PI;

use crate::Direction;

#[inline(always)]
unsafe fn ld(buf: &[Complex32], i: usize) -> float32x4_t {
    unsafe { vld1q_f32(buf.as_ptr().add(i) as *const f32) }
}
#[inline(always)]
unsafe fn st(buf: &mut [Complex32], i: usize, v: float32x4_t) {
    unsafe { vst1q_f32(buf.as_mut_ptr().add(i) as *mut f32, v) }
}

#[inline(always)]
unsafe fn extract_lo_lo_f32(left: float32x4_t, right: float32x4_t) -> float32x4_t {
    unsafe {
        vreinterpretq_f32_f64(vtrn1q_f64(
            vreinterpretq_f64_f32(left),
            vreinterpretq_f64_f32(right),
        ))
    }
}
#[inline(always)]
unsafe fn extract_hi_hi_f32(left: float32x4_t, right: float32x4_t) -> float32x4_t {
    unsafe {
        vreinterpretq_f32_f64(vtrn2q_f64(
            vreinterpretq_f64_f32(left),
            vreinterpretq_f64_f32(right),
        ))
    }
}
#[inline(always)]
unsafe fn transpose_complex_2x2_f32(left: float32x4_t, right: float32x4_t) -> [float32x4_t; 2] {
    unsafe {
        [
            extract_lo_lo_f32(left, right),
            extract_hi_hi_f32(left, right),
        ]
    }
}

#[inline]
fn compute_twiddle(index: usize, fft_len: usize, direction: Direction) -> Complex32 {
    let angle = (-2.0 * PI / fft_len as f64) * index as f64;
    let c = Complex32::new(angle.cos() as f32, angle.sin() as f32);
    match direction {
        Direction::Forward => c,
        Direction::Inverse => c.conj(),
    }
}

struct Rotate90F32 {
    sign: float32x4_t,
}
impl Rotate90F32 {
    #[inline(always)]
    fn new(direction: Direction) -> Self {
        Self {
            sign: if direction == Direction::Inverse {
                unsafe { vld1q_f32([-1.0, 1.0, -1.0, 1.0].as_ptr()) }
            } else {
                unsafe { vld1q_f32([1.0, -1.0, 1.0, -1.0].as_ptr()) }
            },
        }
    }
    #[inline(always)]
    unsafe fn rotate_and_add(&self, acc: float32x4_t, values: float32x4_t) -> float32x4_t {
        unsafe { vfmaq_f32(acc, vrev64q_f32(values), self.sign) }
    }
    #[inline(always)]
    unsafe fn rotate_and_sub(&self, acc: float32x4_t, values: float32x4_t) -> float32x4_t {
        unsafe { vfmsq_f32(acc, vrev64q_f32(values), self.sign) }
    }
    #[inline(always)]
    unsafe fn rotate(&self, values: float32x4_t) -> float32x4_t {
        unsafe { vmulq_f32(self.sign, vrev64q_f32(values)) }
    }
    #[inline(always)]
    unsafe fn rotate_45(&self, values: float32x4_t) -> float32x4_t {
        unsafe { vmulq_f32(self.rotate_and_add(values, values), vmovq_n_f32(0.5f32.sqrt())) }
    }
    #[inline(always)]
    unsafe fn rotate_135(&self, values: float32x4_t) -> float32x4_t {
        unsafe { vmulq_f32(self.rotate_and_sub(values, values), vmovq_n_f32(-(0.5f32.sqrt()))) }
    }
}

/// A twiddle factor as `(re, re)` and `(-im, im)` lanes.
#[derive(Clone, Copy)]
struct SplitTwiddle {
    re: float32x4_t,
    im: float32x4_t,
}
impl SplitTwiddle {
    #[inline(always)]
    unsafe fn new(twiddles: &[Complex32; 2]) -> Self {
        let mut re = [Complex32::new(0.0, 0.0); 2];
        let mut im = [Complex32::new(0.0, 0.0); 2];
        for i in 0..2 {
            re[i] = Complex32::new(twiddles[i].re, twiddles[i].re);
            im[i] = Complex32::new(-twiddles[i].im, twiddles[i].im);
        }
        unsafe {
            Self {
                re: vld1q_f32(re.as_ptr() as *const f32),
                im: vld1q_f32(im.as_ptr() as *const f32),
            }
        }
    }
    #[inline(always)]
    unsafe fn broadcast(twiddle: Complex32) -> Self {
        let signs = unsafe { vld1q_f32([-1.0, 1.0, -1.0, 1.0].as_ptr()) };
        let im = unsafe { vmulq_f32(vmovq_n_f32(twiddle.im), signs) };
        Self { re: unsafe { vmovq_n_f32(twiddle.re) }, im }
    }
    #[inline(always)]
    unsafe fn mul(self, value: float32x4_t) -> float32x4_t {
        unsafe { vfmaq_f32(vmulq_f32(value, self.re), vrev64q_f32(value), self.im) }
    }
}

trait ParallelButterfly<const R: usize> {
    unsafe fn parallel_fft(&self, data: [float32x4_t; R]) -> [float32x4_t; R];
}

struct ParallelButterfly2 {}
impl ParallelButterfly2 {
    fn new(_direction: Direction) -> Self { Self {} }
}
impl ParallelButterfly<2> for ParallelButterfly2 {
    #[inline(always)]
    unsafe fn parallel_fft(&self, data: [float32x4_t; 2]) -> [float32x4_t; 2] {
        unsafe { [vaddq_f32(data[0], data[1]), vsubq_f32(data[0], data[1])] }
    }
}

struct ParallelButterfly4 {
    rotate: Rotate90F32,
    bf2: ParallelButterfly2,
}
impl ParallelButterfly4 {
    fn new(direction: Direction) -> Self {
        Self { rotate: Rotate90F32::new(direction), bf2: ParallelButterfly2::new(direction) }
    }
}
impl ParallelButterfly<4> for ParallelButterfly4 {
    #[inline(always)]
    unsafe fn parallel_fft(&self, data: [float32x4_t; 4]) -> [float32x4_t; 4] {
        unsafe {
            let temp0 = self.bf2.parallel_fft([data[0], data[2]]);
            let temp1 = self.bf2.parallel_fft([data[1], data[3]]);
            let out0 = self.bf2.parallel_fft([temp0[0], temp1[0]]);
            let out2 = [
                self.rotate.rotate_and_add(temp0[1], temp1[1]),
                self.rotate.rotate_and_sub(temp0[1], temp1[1]),
            ];
            [out0[0], out2[0], out0[1], out2[1]]
        }
    }
}

struct ParallelButterfly8 {
    bf2: ParallelButterfly2,
    bf4: ParallelButterfly4,
}
impl ParallelButterfly8 {
    fn new(direction: Direction) -> Self {
        Self { bf2: ParallelButterfly2::new(direction), bf4: ParallelButterfly4::new(direction) }
    }
}
impl ParallelButterfly<8> for ParallelButterfly8 {
    #[inline(always)]
    unsafe fn parallel_fft(&self, data: [float32x4_t; 8]) -> [float32x4_t; 8] {
        unsafe {
            let val03 = self.bf4.parallel_fft([data[0], data[2], data[4], data[6]]);
            let mut val47 = self.bf4.parallel_fft([data[1], data[3], data[5], data[7]]);
            val47[1] = self.bf4.rotate.rotate_45(val47[1]);
            val47[2] = self.bf4.rotate.rotate(val47[2]);
            val47[3] = self.bf4.rotate.rotate_135(val47[3]);
            let out0 = self.bf2.parallel_fft([val03[0], val47[0]]);
            let out1 = self.bf2.parallel_fft([val03[1], val47[1]]);
            let out2 = self.bf2.parallel_fft([val03[2], val47[2]]);
            let out3 = self.bf2.parallel_fft([val03[3], val47[3]]);
            [
                out0[0], out1[0], out2[0], out3[0], out0[1], out1[1], out2[1], out3[1],
            ]
        }
    }
}

struct ParallelButterfly16 {
    bf4: ParallelButterfly4,
    twiddle1: SplitTwiddle,
    twiddle3: SplitTwiddle,
    twiddle9: SplitTwiddle,
}
impl ParallelButterfly16 {
    fn new(direction: Direction) -> Self {
        let tw1 = compute_twiddle(1, 16, direction);
        let tw3 = compute_twiddle(3, 16, direction);
        let tw9 = compute_twiddle(9, 16, direction);
        unsafe {
            Self {
                bf4: ParallelButterfly4::new(direction),
                twiddle1: SplitTwiddle::new(&[tw1, tw1]),
                twiddle3: SplitTwiddle::new(&[tw3, tw3]),
                twiddle9: SplitTwiddle::new(&[tw9, tw9]),
            }
        }
    }
}
impl ParallelButterfly<16> for ParallelButterfly16 {
    #[inline(always)]
    unsafe fn parallel_fft(&self, data: [float32x4_t; 16]) -> [float32x4_t; 16] {
        unsafe {
            let tmp0 = self.bf4.parallel_fft([data[0], data[4], data[8], data[12]]);
            let mut tmp1 = self.bf4.parallel_fft([data[1], data[5], data[9], data[13]]);
            let mut tmp2 = self.bf4.parallel_fft([data[2], data[6], data[10], data[14]]);
            let mut tmp3 = self.bf4.parallel_fft([data[3], data[7], data[11], data[15]]);
            tmp1[1] = self.twiddle1.mul(tmp1[1]);
            tmp1[2] = self.bf4.rotate.rotate_45(tmp1[2]);
            tmp1[3] = self.twiddle3.mul(tmp1[3]);
            tmp2[1] = self.bf4.rotate.rotate_45(tmp2[1]);
            tmp2[2] = self.bf4.rotate.rotate(tmp2[2]);
            tmp2[3] = self.bf4.rotate.rotate_135(tmp2[3]);
            tmp3[1] = self.twiddle3.mul(tmp3[1]);
            tmp3[2] = self.bf4.rotate.rotate_135(tmp3[2]);
            tmp3[3] = self.twiddle9.mul(tmp3[3]);
            let out0 = self.bf4.parallel_fft([tmp0[0], tmp1[0], tmp2[0], tmp3[0]]);
            let out1 = self.bf4.parallel_fft([tmp0[1], tmp1[1], tmp2[1], tmp3[1]]);
            let out2 = self.bf4.parallel_fft([tmp0[2], tmp1[2], tmp2[2], tmp3[2]]);
            let out3 = self.bf4.parallel_fft([tmp0[3], tmp1[3], tmp2[3], tmp3[3]]);
            [
                out0[0], out1[0], out2[0], out3[0], out0[1], out1[1], out2[1], out3[1],
                out0[2], out1[2], out2[2], out3[2], out0[3], out1[3], out2[3], out3[3],
            ]
        }
    }
}

struct Pass {
    radix: usize,
    rows: usize,
    stride: usize,
    twiddle_start: usize,
}

/// Radixes measured on Apple M4 for NEON without FCMA, vectors of 2 complex f32.
fn neon_radixes(len: usize) -> Vec<usize> {
    let bits = len.trailing_zeros() as usize;
    let measured: &[usize] = match bits {
        4 => &[4, 4],
        5 => &[4, 8],
        6 => &[8, 8],
        7 => &[4, 4, 8],
        8 => &[16, 16],
        9 => &[8, 4, 16],
        10 => &[8, 8, 16],
        11 => &[16, 8, 16],
        12 => &[16, 4, 8, 8],
        13 => &[16, 8, 8, 8],
        14 => &[8, 4, 8, 8, 8],
        15 => &[8, 8, 8, 8, 8],
        16 => &[8, 8, 8, 8, 4, 4],
        17 => &[4, 4, 4, 8, 8, 4, 8],
        18 => &[4, 8, 8, 4, 8, 4, 8],
        19 => &[4, 4, 4, 8, 8, 4, 4, 8],
        20 => &[4, 4, 4, 8, 8, 4, 4, 4, 4],
        _ => &[],
    };
    if measured.is_empty() {
        let fours = (2..).find(|fours| (bits - 4 - 2 * fours).is_multiple_of(3)).unwrap();
        let mut r = vec![4, 4];
        r.extend(std::iter::repeat_n(8, (bits - 4 - 2 * fours) / 3));
        r.extend(std::iter::repeat_n(4, fours));
        r
    } else {
        measured.to_vec()
    }
}

unsafe fn first_pass<const R: usize, B: ParallelButterfly<R>>(
    butterfly: &B,
    len: usize,
    twiddles: &[SplitTwiddle],
    input: &[Complex32],
    output: &mut [Complex32],
) {
    unsafe {
        let rows = len / R;
        let z = vmovq_n_f32(0.0);
        for (index, twiddles) in twiddles.chunks_exact(R - 1).enumerate() {
            let row = 2 * index;
            let mut values = [z; R];
            for (k, value) in values.iter_mut().enumerate() {
                *value = ld(input, row + k * rows);
            }
            let mut values = butterfly.parallel_fft(values);
            for (value, twiddle) in values[1..].iter_mut().zip(twiddles) {
                *value = twiddle.mul(*value);
            }
            for j in (0..R).step_by(2) {
                let [lo, hi] = transpose_complex_2x2_f32(values[j], values[j + 1]);
                st(output, R * row + j, lo);
                st(output, R * row + R + j, hi);
            }
        }
    }
}

unsafe fn later_pass<const R: usize, B: ParallelButterfly<R>>(
    butterfly: &B,
    pass: &Pass,
    twiddles: &[Complex32],
    input: &[Complex32],
    output: &mut [Complex32],
) {
    unsafe {
        let (rows, stride) = (pass.rows, pass.stride);
        let twiddles = &twiddles[..rows * (R - 1)];
        let one = Complex32::new(1.0, 0.0);
        for (row, row_twiddles) in twiddles.chunks_exact(R - 1).enumerate() {
            let mut broadcast = [SplitTwiddle::broadcast(one); R];
            for (j, &twiddle) in row_twiddles.iter().enumerate() {
                broadcast[j + 1] = SplitTwiddle::broadcast(twiddle);
            }
            let base_in = stride * row;
            let base_out = stride * R * row;
            for q in (0..stride).step_by(2) {
                let z = vmovq_n_f32(0.0);
                let mut values = [z; R];
                for (k, value) in values.iter_mut().enumerate() {
                    *value = ld(input, base_in + q + stride * rows * k);
                }
                let values = butterfly.parallel_fft(values);
                st(output, base_out + q, values[0]);
                for j in 1..R {
                    let value = broadcast[j].mul(values[j]);
                    st(output, base_out + q + stride * j, value);
                }
            }
        }
    }
}

unsafe fn base_pass_inplace<const R: usize, B: ParallelButterfly<R>>(
    butterfly: &B,
    stride: usize,
    buffer: &mut [Complex32],
) {
    unsafe {
        let z = vmovq_n_f32(0.0);
        for q in (0..stride).step_by(2) {
            let mut values = [z; R];
            for (k, value) in values.iter_mut().enumerate() {
                *value = ld(buffer, q + stride * k);
            }
            let values = butterfly.parallel_fft(values);
            for (j, value) in values.into_iter().enumerate() {
                st(buffer, q + stride * j, value);
            }
        }
    }
}

unsafe fn base_pass_io<const R: usize, B: ParallelButterfly<R>>(
    butterfly: &B,
    stride: usize,
    input: &[Complex32],
    output: &mut [Complex32],
) {
    unsafe {
        let z = vmovq_n_f32(0.0);
        for q in (0..stride).step_by(2) {
            let mut values = [z; R];
            for (k, value) in values.iter_mut().enumerate() {
                *value = ld(input, q + stride * k);
            }
            let values = butterfly.parallel_fft(values);
            for (j, value) in values.into_iter().enumerate() {
                st(output, q + stride * j, value);
            }
        }
    }
}

pub(crate) struct StockhamF32 {
    first_twiddles: Box<[SplitTwiddle]>,
    twiddles: Box<[Complex32]>,
    passes: Box<[Pass]>,
    butterfly2: ParallelButterfly2,
    butterfly4: ParallelButterfly4,
    butterfly8: ParallelButterfly8,
    butterfly16: ParallelButterfly16,
    len: usize,
}

impl StockhamF32 {
    pub fn new(len: usize, direction: Direction) -> Self {
        assert!(len.is_power_of_two() && len >= 16, "invalid Stockham length {len}");
        let radixes = neon_radixes(len);
        assert_eq!(radixes.iter().product::<usize>(), len, "radixes {radixes:?}");
        let mut first_twiddles = Vec::new();
        let mut twiddles = Vec::new();
        let mut passes = Vec::with_capacity(radixes.len());
        let (mut span, mut stride) = (len, 1usize);
        for (index, &radix) in radixes.iter().enumerate() {
            let rows = span / radix;
            let twiddle_start = twiddles.len();
            if index == 0 {
                for row in (0..rows).step_by(2) {
                    for output in 1..radix {
                        let lane_twiddles: [Complex32; 2] = std::array::from_fn(|lane| {
                            compute_twiddle((row + lane) * output, len, direction)
                        });
                        first_twiddles.push(unsafe { SplitTwiddle::new(&lane_twiddles) });
                    }
                }
            } else if rows > 1 {
                for row in 0..rows {
                    for output in 1..radix {
                        twiddles.push(compute_twiddle(row * output, span, direction));
                    }
                }
            }
            passes.push(Pass { radix, rows, stride, twiddle_start });
            span = rows;
            stride *= radix;
        }
        assert_eq!(span, 1);
        Self {
            first_twiddles: first_twiddles.into_boxed_slice(),
            twiddles: twiddles.into_boxed_slice(),
            passes: passes.into_boxed_slice(),
            butterfly2: ParallelButterfly2::new(direction),
            butterfly4: ParallelButterfly4::new(direction),
            butterfly8: ParallelButterfly8::new(direction),
            butterfly16: ParallelButterfly16::new(direction),
            len,
        }
    }

    pub fn get_outofplace_scratch_len(&self) -> usize { 0 }

    #[inline(always)]
    unsafe fn run<'a>(
        &self,
        mut input: Option<&[Complex32]>,
        mut a: &'a mut [Complex32],
        mut b: &'a mut [Complex32],
    ) {
        for index in 0..(self.passes.len() - 1) {
            unsafe {
                self.run_pass(index, input.take().unwrap_or(a), b);
            }
            std::mem::swap(&mut a, &mut b);
        }
    }

    #[inline(always)]
    unsafe fn run_pass(&self, index: usize, input: &[Complex32], output: &mut [Complex32]) {
        let pass = &self.passes[index];
        unsafe {
            if index == 0 {
                let (len, twiddles) = (self.len, &self.first_twiddles[..]);
                match pass.radix {
                    2 => first_pass(&self.butterfly2, len, twiddles, input, output),
                    4 => first_pass(&self.butterfly4, len, twiddles, input, output),
                    8 => first_pass(&self.butterfly8, len, twiddles, input, output),
                    16 => first_pass(&self.butterfly16, len, twiddles, input, output),
                    _ => unreachable!(),
                }
            } else {
                let twiddles = &self.twiddles[pass.twiddle_start..];
                match pass.radix {
                    2 => later_pass(&self.butterfly2, pass, twiddles, input, output),
                    4 => later_pass(&self.butterfly4, pass, twiddles, input, output),
                    8 => later_pass(&self.butterfly8, pass, twiddles, input, output),
                    16 => later_pass(&self.butterfly16, pass, twiddles, input, output),
                    _ => unreachable!(),
                }
            }
        }
    }

    unsafe fn run_base_pass_inplace(&self, buffer: &mut [Complex32]) {
        let pass = self.passes.last().unwrap();
        unsafe {
            match pass.radix {
                2 => base_pass_inplace(&self.butterfly2, pass.stride, buffer),
                4 => base_pass_inplace(&self.butterfly4, pass.stride, buffer),
                8 => base_pass_inplace(&self.butterfly8, pass.stride, buffer),
                16 => base_pass_inplace(&self.butterfly16, pass.stride, buffer),
                _ => unreachable!(),
            }
        }
    }

    unsafe fn run_base_pass_io(&self, input: &[Complex32], output: &mut [Complex32]) {
        let pass = self.passes.last().unwrap();
        unsafe {
            match pass.radix {
                2 => base_pass_io(&self.butterfly2, pass.stride, input, output),
                4 => base_pass_io(&self.butterfly4, pass.stride, input, output),
                8 => base_pass_io(&self.butterfly8, pass.stride, input, output),
                16 => base_pass_io(&self.butterfly16, pass.stride, input, output),
                _ => unreachable!(),
            }
        }
    }

    #[inline(always)]
    pub unsafe fn process_outofplace_with_scratch(
        &self,
        input: &mut [Complex32],
        output: &mut [Complex32],
        _scratch: &mut [Complex32],
    ) {
        assert_eq!(input.len(), self.len);
        assert_eq!(output.len(), self.len);
        unsafe {
            self.run(None, input, output);
            if self.passes.len() % 2 == 1 {
                self.run_base_pass_io(input, output);
            } else {
                self.run_base_pass_inplace(output);
            }
        }
    }
}

#[inline(always)]
unsafe fn reverse4_f32(v: float32x4_t) -> float32x4_t {
    unsafe {
        let r = vrev64q_f32(v);
        vextq_f32::<2>(r, r)
    }
}

/// Vectorised post-processing for an even-length real-to-complex FFT.
/// `left` is the paired low half in ascending order; `right` is the paired high
/// half in ascending memory order (paired with `left` from its end backwards).
/// The first/last bins and the centre bin are handled by the caller.
pub(crate) unsafe fn real_forward_postprocess(left: &mut [Complex32], right: &mut [Complex32], twiddles: &[Complex32]) {
    let n = left.len();
    debug_assert_eq!(twiddles.len(), n);
    debug_assert_eq!(right.len(), n);
    unsafe {
        let lp = left.as_mut_ptr();
        let rp = right.as_mut_ptr();
        let tp = twiddles.as_ptr();
        let half = vdup_n_f32(0.5);
        let mut i = 0usize;
        let half4 = vdupq_n_f32(0.5);
        while i + 4 <= n {
            let l = vld2q_f32(lp.add(i) as *const f32);
            let r = vld2q_f32(rp.add(n - 4 - i) as *const f32);
            let t = vld2q_f32(tp.add(i) as *const f32);
            let a_re = l.0;
            let a_im = l.1;
            let b_re = reverse4_f32(r.0);
            let b_im = reverse4_f32(r.1);
            let sum_re = vaddq_f32(a_re, b_re);
            let sum_im = vaddq_f32(a_im, b_im);
            let diff_re = vsubq_f32(a_re, b_re);
            let diff_im = vsubq_f32(a_im, b_im);
            let out_real = vaddq_f32(vmulq_f32(sum_im, t.0), vmulq_f32(diff_re, t.1));
            let out_imag = vsubq_f32(vmulq_f32(sum_im, t.1), vmulq_f32(diff_re, t.0));
            let half_sum_re = vmulq_f32(sum_re, half4);
            let half_diff_im = vmulq_f32(diff_im, half4);
            let out_re = vaddq_f32(half_sum_re, out_real);
            let out_im = vaddq_f32(half_diff_im, out_imag);
            let rev_re = vsubq_f32(half_sum_re, out_real);
            let rev_im = vsubq_f32(out_imag, half_diff_im);
            vst2q_f32(lp.add(i) as *mut f32, float32x4x2_t(out_re, out_im));
            vst2q_f32(rp.add(n - 4 - i) as *mut f32, float32x4x2_t(reverse4_f32(rev_re), reverse4_f32(rev_im)));
            i += 4;
        }
        while i + 2 <= n {
            let l = vld2_f32(lp.add(i) as *const f32);
            let r = vld2_f32(rp.add(n - 2 - i) as *const f32);
            let t = vld2_f32(tp.add(i) as *const f32);
            let a_re = l.0;
            let a_im = l.1;
            let b_re = vext_f32::<1>(r.0, r.0);
            let b_im = vext_f32::<1>(r.1, r.1);
            let sum_re = vadd_f32(a_re, b_re);
            let sum_im = vadd_f32(a_im, b_im);
            let diff_re = vsub_f32(a_re, b_re);
            let diff_im = vsub_f32(a_im, b_im);
            let out_real = vadd_f32(vmul_f32(sum_im, t.0), vmul_f32(diff_re, t.1));
            let out_imag = vsub_f32(vmul_f32(sum_im, t.1), vmul_f32(diff_re, t.0));
            let half_sum_re = vmul_f32(sum_re, half);
            let half_diff_im = vmul_f32(diff_im, half);
            let out_re = vadd_f32(half_sum_re, out_real);
            let out_im = vadd_f32(half_diff_im, out_imag);
            let rev_re = vsub_f32(half_sum_re, out_real);
            let rev_im = vsub_f32(out_imag, half_diff_im);
            vst2_f32(lp.add(i) as *mut f32, float32x2x2_t(out_re, out_im));
            vst2_f32(rp.add(n - 2 - i) as *mut f32, float32x2x2_t(vext_f32::<1>(rev_re, rev_re), vext_f32::<1>(rev_im, rev_im)));
            i += 2;
        }
        if i < n {
            let a = *left.get_unchecked(i);
            let b = *right.get_unchecked(n - 1 - i);
            let tw = *twiddles.get_unchecked(i);
            let sum = a + b;
            let diff = a - b;
            let output_twiddled_real = sum.im * tw.re + diff.re * tw.im;
            let output_twiddled_im = sum.im * tw.im - diff.re * tw.re;
            let half_sum_re = 0.5f32 * sum.re;
            let half_diff_im = 0.5f32 * diff.im;
            *left.get_unchecked_mut(i) = Complex32::new(half_sum_re + output_twiddled_real, half_diff_im + output_twiddled_im);
            *right.get_unchecked_mut(n - 1 - i) = Complex32::new(half_sum_re - output_twiddled_real, output_twiddled_im - half_diff_im);
        }
    }
}

/// Vectorised pre-processing for an even-length complex-to-real FFT.
pub(crate) unsafe fn real_inverse_preprocess(left: &mut [Complex32], right: &mut [Complex32], twiddles: &[Complex32]) {
    let n = left.len();
    debug_assert_eq!(twiddles.len(), n);
    debug_assert_eq!(right.len(), n);
    unsafe {
        let lp = left.as_mut_ptr();
        let rp = right.as_mut_ptr();
        let tp = twiddles.as_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            let l = vld2q_f32(lp.add(i) as *const f32);
            let r = vld2q_f32(rp.add(n - 4 - i) as *const f32);
            let t = vld2q_f32(tp.add(i) as *const f32);
            let a_re = l.0;
            let a_im = l.1;
            let b_re = reverse4_f32(r.0);
            let b_im = reverse4_f32(r.1);
            let sum_re = vaddq_f32(a_re, b_re);
            let sum_im = vaddq_f32(a_im, b_im);
            let diff_re = vsubq_f32(a_re, b_re);
            let diff_im = vsubq_f32(a_im, b_im);
            let out_real = vaddq_f32(vmulq_f32(sum_im, t.0), vmulq_f32(diff_re, t.1));
            let out_imag = vsubq_f32(vmulq_f32(sum_im, t.1), vmulq_f32(diff_re, t.0));
            let new_re = vsubq_f32(sum_re, out_real);
            let new_im = vsubq_f32(diff_im, out_imag);
            let rev_re = vaddq_f32(sum_re, out_real);
            let rev_im = vsubq_f32(vnegq_f32(out_imag), diff_im);
            vst2q_f32(lp.add(i) as *mut f32, float32x4x2_t(new_re, new_im));
            vst2q_f32(rp.add(n - 4 - i) as *mut f32, float32x4x2_t(reverse4_f32(rev_re), reverse4_f32(rev_im)));
            i += 4;
        }
        while i + 2 <= n {
            let l = vld2_f32(lp.add(i) as *const f32);
            let r = vld2_f32(rp.add(n - 2 - i) as *const f32);
            let t = vld2_f32(tp.add(i) as *const f32);
            let a_re = l.0;
            let a_im = l.1;
            let b_re = vext_f32::<1>(r.0, r.0);
            let b_im = vext_f32::<1>(r.1, r.1);
            let sum_re = vadd_f32(a_re, b_re);
            let sum_im = vadd_f32(a_im, b_im);
            let diff_re = vsub_f32(a_re, b_re);
            let diff_im = vsub_f32(a_im, b_im);
            let out_real = vadd_f32(vmul_f32(sum_im, t.0), vmul_f32(diff_re, t.1));
            let out_imag = vsub_f32(vmul_f32(sum_im, t.1), vmul_f32(diff_re, t.0));
            let new_re = vsub_f32(sum_re, out_real);
            let new_im = vsub_f32(diff_im, out_imag);
            let rev_re = vadd_f32(sum_re, out_real);
            let rev_im = vsub_f32(vneg_f32(out_imag), diff_im);
            vst2_f32(lp.add(i) as *mut f32, float32x2x2_t(new_re, new_im));
            vst2_f32(rp.add(n - 2 - i) as *mut f32, float32x2x2_t(vext_f32::<1>(rev_re, rev_re), vext_f32::<1>(rev_im, rev_im)));
            i += 2;
        }
        if i < n {
            let a = *left.get_unchecked(i);
            let b = *right.get_unchecked(n - 1 - i);
            let tw = *twiddles.get_unchecked(i);
            let sum = a + b;
            let diff = a - b;
            let output_twiddled_real = sum.im * tw.re + diff.re * tw.im;
            let output_twiddled_im = sum.im * tw.im - diff.re * tw.re;
            *left.get_unchecked_mut(i) = Complex32::new(sum.re - output_twiddled_real, diff.im - output_twiddled_im);
            *right.get_unchecked_mut(n - 1 - i) = Complex32::new(sum.re + output_twiddled_real, -output_twiddled_im - diff.im);
        }
    }
}
