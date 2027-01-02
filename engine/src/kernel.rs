//! The inner loops: banks of complex one-poles in float32, structure of arrays, LANES
//! resonators side by side so the compiler vectorizes across resonators. Each lane's
//! real part is accumulated per sample into `acc` (one `Lane` per sample); the caller
//! sums the lanes once per sample after all banks have run.
//!
//! Dispatch: AVX2+FMA when the CPU has it (x86-64), otherwise the portable build
//! (with fused multiply-adds on aarch64, where they are part of the base ISA).

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

pub const LANES: usize = 16;
pub type Lane = [f32; LANES];

#[inline(always)]
fn cmul<const FMA: bool>(ar: f32, ai: f32, br: f32, bi: f32) -> (f32, f32) {
    if FMA { (ar.mul_add(br, -(ai * bi)), ar.mul_add(bi, ai * br)) } else { (ar * br - ai * bi, ar * bi + ai * br) }
}

/// One sample of a chunk's free decay: a += Re s, then s ← p·s.
#[inline(always)]
fn decay_step<const FMA: bool>(r: &mut Lane, i: &mut Lane, pr: &Lane, pi: &Lane, a: &mut Lane) {
    for l in 0..LANES {
        a[l] += r[l];
        (r[l], i[l]) = cmul::<FMA>(r[l], i[l], pr[l], pi[l]);
    }
}

/// Free decay: per sample, acc[t] += Re s, then s ← p·s. PAIR: two chunks at a time, as a chunk's
/// next sample waits for its last, which left the CPU half idle (x86-64); the sums keep the chunks'
/// order, so the result is the same to the bit either way.
#[inline(always)]
fn decay_body<const FMA: bool, const PAIR: bool>(sr: &mut [Lane], si: &mut [Lane], pr: &[Lane], pi: &[Lane], acc: &mut [Lane]) {
    let n = sr.len().min(si.len()).min(pr.len()).min(pi.len());
    let mut c = 0;
    while PAIR && c + 1 < n {
        let (mut r0, mut i0, mut r1, mut i1) = (sr[c], si[c], sr[c + 1], si[c + 1]);
        let (pr0, pi0, pr1, pi1) = (&pr[c], &pi[c], &pr[c + 1], &pi[c + 1]);
        for a in acc.iter_mut() {
            decay_step::<FMA>(&mut r0, &mut i0, pr0, pi0, a);
            decay_step::<FMA>(&mut r1, &mut i1, pr1, pi1, a);
        }
        (sr[c], si[c], sr[c + 1], si[c + 1]) = (r0, i0, r1, i1);
        c += 2;
    }
    while c < n {
        let (mut r, mut i) = (sr[c], si[c]);
        for a in acc.iter_mut() {
            decay_step::<FMA>(&mut r, &mut i, &pr[c], &pi[c], a);
        }
        (sr[c], si[c]) = (r, i);
        c += 1;
    }
}

/// One sample of a driven chunk: s ← b·x + p·s, then a += Re s.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn driven_step<const FMA: bool>(r: &mut Lane, i: &mut Lane, pr: &Lane, pi: &Lane, br: &Lane, bi: &Lane, x: f32, a: &mut Lane) {
    for l in 0..LANES {
        let (pr_, pi_) = cmul::<FMA>(r[l], i[l], pr[l], pi[l]);
        if FMA {
            r[l] = br[l].mul_add(x, pr_);
            i[l] = bi[l].mul_add(x, pi_);
        } else {
            r[l] = br[l] * x + pr_;
            i[l] = bi[l] * x + pi_;
        }
        a[l] += r[l];
    }
}

/// Driven: per sample, s ← b·x[t] + p·s, then acc[t] += Re s. PAIR as in `decay_body`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn driven_body<const FMA: bool, const PAIR: bool>(
    sr: &mut [Lane],
    si: &mut [Lane],
    pr: &[Lane],
    pi: &[Lane],
    br: &[Lane],
    bi: &[Lane],
    x: &[f32],
    acc: &mut [Lane],
) {
    let n = sr.len().min(si.len()).min(pr.len()).min(pi.len()).min(br.len()).min(bi.len());
    let mut c = 0;
    while PAIR && c + 1 < n {
        let (mut r0, mut i0, mut r1, mut i1) = (sr[c], si[c], sr[c + 1], si[c + 1]);
        let (pr0, pi0, pr1, pi1) = (&pr[c], &pi[c], &pr[c + 1], &pi[c + 1]);
        let (br0, bi0, br1, bi1) = (&br[c], &bi[c], &br[c + 1], &bi[c + 1]);
        for (a, &x) in acc.iter_mut().zip(x) {
            driven_step::<FMA>(&mut r0, &mut i0, pr0, pi0, br0, bi0, x, a);
            driven_step::<FMA>(&mut r1, &mut i1, pr1, pi1, br1, bi1, x, a);
        }
        (sr[c], si[c], sr[c + 1], si[c + 1]) = (r0, i0, r1, i1);
        c += 2;
    }
    while c < n {
        let (mut r, mut i) = (sr[c], si[c]);
        for (a, &x) in acc.iter_mut().zip(x) {
            driven_step::<FMA>(&mut r, &mut i, &pr[c], &pi[c], &br[c], &bi[c], x, a);
        }
        (sr[c], si[c]) = (r, i);
        c += 1;
    }
}

/// Driven with a fading drive: per sample b ← b + db, then s ← b·x[t] + p·s, acc[t] += Re s;
/// b is left at its last value.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn driven_ramp_body<const FMA: bool>(
    sr: &mut [Lane],
    si: &mut [Lane],
    pr: &[Lane],
    pi: &[Lane],
    br: &mut [Lane],
    bi: &mut [Lane],
    dbr: &[Lane],
    dbi: &[Lane],
    x: &[f32],
    acc: &mut [Lane],
) {
    for (((((((sr, si), pr), pi), br), bi), dbr), dbi) in
        sr.iter_mut().zip(si.iter_mut()).zip(pr).zip(pi).zip(br.iter_mut()).zip(bi.iter_mut()).zip(dbr).zip(dbi)
    {
        let (mut r, mut i, mut b_r, mut b_i) = (*sr, *si, *br, *bi);
        for (a, &x) in acc.iter_mut().zip(x) {
            for l in 0..LANES {
                b_r[l] += dbr[l];
                b_i[l] += dbi[l];
                let (pr_, pi_) = cmul::<FMA>(r[l], i[l], pr[l], pi[l]);
                if FMA {
                    r[l] = b_r[l].mul_add(x, pr_);
                    i[l] = b_i[l].mul_add(x, pi_);
                } else {
                    r[l] = b_r[l] * x + pr_;
                    i[l] = b_i[l] * x + pi_;
                }
                a[l] += r[l];
            }
        }
        (*sr, *si, *br, *bi) = (r, i, b_r, b_i);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
fn driven_ramp_avx2(
    sr: &mut [Lane],
    si: &mut [Lane],
    pr: &[Lane],
    pi: &[Lane],
    br: &mut [Lane],
    bi: &mut [Lane],
    dbr: &[Lane],
    dbi: &[Lane],
    x: &[f32],
    acc: &mut [Lane],
) {
    driven_ramp_body::<true>(sr, si, pr, pi, br, bi, dbr, dbi, x, acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn decay_avx2(sr: &mut [Lane], si: &mut [Lane], pr: &[Lane], pi: &[Lane], acc: &mut [Lane]) {
    decay_body::<true, true>(sr, si, pr, pi, acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
fn driven_avx2(sr: &mut [Lane], si: &mut [Lane], pr: &[Lane], pi: &[Lane], br: &[Lane], bi: &[Lane], x: &[f32], acc: &mut [Lane]) {
    driven_body::<true, true>(sr, si, pr, pi, br, bi, x, acc)
}

#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// Complex multiply-accumulate over spectra (interleaved complex float32): acc[k] += x[k] · h[k], the
/// convolution's products with its stored input spectra (`convolution::Stage::ahead`).
#[inline(always)]
fn cmac_body<const FMA: bool>(acc: &mut [realfft::num_complex::Complex32], x: &[realfft::num_complex::Complex32], h: &[realfft::num_complex::Complex32]) {
    for ((a, x), h) in acc.iter_mut().zip(x).zip(h) {
        let (r, i) = cmul::<FMA>(x.re, x.im, h.re, h.im);
        a.re += r;
        a.im += i;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn cmac_avx2(acc: &mut [realfft::num_complex::Complex32], x: &[realfft::num_complex::Complex32], h: &[realfft::num_complex::Complex32]) {
    use std::arch::x86_64::*;
    let n = acc.len().min(x.len()).min(h.len());
    let quads = n / 4;
    // SAFETY: AVX2 and FMA (the caller checked); four complex (eight floats) per step within n
    unsafe {
        let (pa, px, ph) = (acc.as_mut_ptr() as *mut f32, x.as_ptr() as *const f32, h.as_ptr() as *const f32);
        for q in 0..quads {
            let o = 8 * q;
            let xv = _mm256_loadu_ps(px.add(o));
            let hv = _mm256_loadu_ps(ph.add(o));
            let av = _mm256_loadu_ps(pa.add(o));
            // (xr + i xi)(hr + i hi): xr·(hr, hi) ∓ xi·(hi, hr)
            let xr = _mm256_moveldup_ps(xv);
            let xi = _mm256_movehdup_ps(xv);
            let hs = _mm256_permute_ps(hv, 0b1011_0001);
            let prod = _mm256_fmaddsub_ps(xr, hv, _mm256_mul_ps(xi, hs));
            _mm256_storeu_ps(pa.add(o), _mm256_add_ps(av, prod));
        }
    }
    cmac_body::<true>(&mut acc[4 * quads..n], &x[4 * quads..n], &h[4 * quads..n]);
}

/// NEON spectral products: 32 complexes per outer step (eight unrolled four-complex
/// groups), `ld2`/`st2` keeping real and imaginary in separate vector lanes.
///
/// The real product is written as `acc - fms(xi·hi, xr, hr)`: `fms` gives
/// `round(xi·hi - xr·hr)`, whose negation is the `fma(xr, hr, -round(xi·hi))` product
/// the scalar kernel defines, and the subtraction folds the negation into the `acc` add.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn prefetch_l1(ptr: *const f32) {
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) ptr, options(nostack, preserves_flags, readonly));
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn cmac_neon(acc: &mut [realfft::num_complex::Complex32], x: &[realfft::num_complex::Complex32], h: &[realfft::num_complex::Complex32]) {
    let n = acc.len().min(x.len()).min(h.len());
    let groups = n / 32;
    unsafe {
        let (pa, px, ph) = (acc.as_mut_ptr() as *mut f32, x.as_ptr() as *const f32, h.as_ptr() as *const f32);
        for q in 0..groups {
            if groups > 2 && q + 1 < groups {
                let next = 64 * (q + 1);
                for off in [0usize, 16, 32, 48] {
                    prefetch_l1(px.add(next + off));
                    prefetch_l1(ph.add(next + off));
                }
            }
            for k in 0..8 {
                let o = 64 * q + 8 * k;
                let a = vld2q_f32(px.add(o));
                let (xr, xi) = (a.0, a.1);
                let b = vld2q_f32(ph.add(o));
                let (hr, hi) = (b.0, b.1);
                let c = vld2q_f32(pa.add(o));
                let (ar, ai) = (c.0, c.1);
                let ar = vsubq_f32(ar, vfmsq_f32(vmulq_f32(xi, hi), xr, hr));
                let ai = vaddq_f32(ai, vfmaq_f32(vmulq_f32(xi, hr), xr, hi));
                vst2q_f32(pa.add(o), float32x4x2_t(ar, ai));
            }
        }
    }
    let done = 32 * groups;
    cmac_body::<PORTABLE_FMA>(&mut acc[done..n], &x[done..n], &h[done..n]);
}

/// Fused two-channel spectral product: `acc0 += x*h0` and `acc1 += x*h1`, sharing each
/// `x` load across both channels. Same per-bin arithmetic as `cmac`, so bit-exact.
#[cfg(target_arch = "aarch64")]
pub(crate) unsafe fn cmac2_one(acc0: &mut [realfft::num_complex::Complex32], acc1: &mut [realfft::num_complex::Complex32], x: &[realfft::num_complex::Complex32], h0: &[realfft::num_complex::Complex32], h1: &[realfft::num_complex::Complex32]) {
    let n = acc0.len().min(acc1.len()).min(x.len()).min(h0.len()).min(h1.len());
    let groups = n / 32;
    unsafe {
        let (pa0, pa1) = (acc0.as_mut_ptr() as *mut f32, acc1.as_mut_ptr() as *mut f32);
        let (px, ph0, ph1) = (x.as_ptr() as *const f32, h0.as_ptr() as *const f32, h1.as_ptr() as *const f32);
        for q in 0..groups {
            if groups > 2 && q + 1 < groups {
                let next = 64 * (q + 1);
                for off in [0usize, 16, 32, 48] {
                    prefetch_l1(px.add(next + off));
                    prefetch_l1(ph0.add(next + off));
                    prefetch_l1(ph1.add(next + off));
                }
            }
            for k in 0..8 {
                let o = 64 * q + 8 * k;
                let xv = vld2q_f32(px.add(o));
                let (xr, xi) = (xv.0, xv.1);
                let a0 = vld2q_f32(pa0.add(o));
                let (mut ar0, mut ai0) = (a0.0, a0.1);
                let h0v = vld2q_f32(ph0.add(o));
                let (h0r, h0i) = (h0v.0, h0v.1);
                ar0 = vsubq_f32(ar0, vfmsq_f32(vmulq_f32(xi, h0i), xr, h0r));
                ai0 = vaddq_f32(ai0, vfmaq_f32(vmulq_f32(xi, h0r), xr, h0i));
                let a1 = vld2q_f32(pa1.add(o));
                let (mut ar1, mut ai1) = (a1.0, a1.1);
                let h1v = vld2q_f32(ph1.add(o));
                let (h1r, h1i) = (h1v.0, h1v.1);
                ar1 = vsubq_f32(ar1, vfmsq_f32(vmulq_f32(xi, h1i), xr, h1r));
                ai1 = vaddq_f32(ai1, vfmaq_f32(vmulq_f32(xi, h1r), xr, h1i));
                vst2q_f32(pa0.add(o), float32x4x2_t(ar0, ai0));
                vst2q_f32(pa1.add(o), float32x4x2_t(ar1, ai1));
            }
        }
    }
    let done = 32 * groups;
    for idx in done..n {
        let xv = x[idx];
        let mut a0 = acc0[idx];
        let mut a1 = acc1[idx];
        let (r, i) = cmul::<true>(xv.re, xv.im, h0[idx].re, h0[idx].im);
        a0.re += r;
        a0.im += i;
        let (r, i) = cmul::<true>(xv.re, xv.im, h1[idx].re, h1[idx].im);
        a1.re += r;
        a1.im += i;
        acc0[idx] = a0;
        acc1[idx] = a1;
    }
}

/// acc[k] += x[k] · h[k] over complex spectra (AVX2+FMA where the CPU has it).
pub fn cmac(acc: &mut [realfft::num_complex::Complex32], x: &[realfft::num_complex::Complex32], h: &[realfft::num_complex::Complex32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: the CPU supports AVX2 and FMA (checked above)
        return unsafe { cmac_avx2(acc, x, h) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        return cmac_neon(acc, x, h);
    }
    #[cfg(not(target_arch = "aarch64"))]
    cmac_body::<PORTABLE_FMA>(acc, x, h)
}

const PORTABLE_FMA: bool = cfg!(target_arch = "aarch64");
/// Free decay of `K` chunks (up to four) together over one 4-lane slice of `acc` at a time.
/// The accumulator is loaded and stored once per `K` chunks instead of once per chunk (a 4×
/// cut in its streaming), while state and poles stay in registers; two samples ping-pong
/// through `nr`/`ni` so the loop-carried state needs no register copies. The arithmetic is the
/// same per lane and in the same chunk order as `decay_body`, so it is bit-exact.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn decay_neon_batch<const K: usize>(
    sr: &mut [Lane],
    si: &mut [Lane],
    pr: &[Lane],
    pi: &[Lane],
    acc: &mut [Lane],
    start: usize,
) {
    unsafe {
        let acc_len = acc.len();
        let srp = sr.as_mut_ptr() as *mut f32;
        let sip = si.as_mut_ptr() as *mut f32;
        let prp = pr.as_ptr() as *const f32;
        let pip = pi.as_ptr() as *const f32;
        let accp = acc.as_mut_ptr() as *mut f32;
        for g in 0..4 {
            let go = 4 * g;
            let mut rv = [vdupq_n_f32(0.0); K];
            let mut iv = [vdupq_n_f32(0.0); K];
            let mut prv = [vdupq_n_f32(0.0); K];
            let mut piv = [vdupq_n_f32(0.0); K];
            let mut npiv = [vdupq_n_f32(0.0); K];
            for j in 0..K {
                let at = (start + j) * LANES + go;
                rv[j] = vld1q_f32(srp.add(at));
                iv[j] = vld1q_f32(sip.add(at));
                prv[j] = vld1q_f32(prp.add(at));
                piv[j] = vld1q_f32(pip.add(at));
                npiv[j] = vnegq_f32(piv[j]);
            }
            let mut nr = [vdupq_n_f32(0.0); K];
            let mut ni = [vdupq_n_f32(0.0); K];
            let mut t = 0;
            while t + 2 <= acc_len {
                let ap0 = accp.add(t * LANES + go);
                let mut a0 = vld1q_f32(ap0);
                for j in 0..K {
                    a0 = vaddq_f32(a0, rv[j]);
                    nr[j] = vfmaq_f32(vmulq_f32(iv[j], npiv[j]), rv[j], prv[j]);
                    ni[j] = vfmaq_f32(vmulq_f32(iv[j], prv[j]), rv[j], piv[j]);
                }
                vst1q_f32(ap0, a0);
                let ap1 = accp.add((t + 1) * LANES + go);
                let mut a1 = vld1q_f32(ap1);
                for j in 0..K {
                    a1 = vaddq_f32(a1, nr[j]);
                    rv[j] = vfmaq_f32(vmulq_f32(ni[j], npiv[j]), nr[j], prv[j]);
                    iv[j] = vfmaq_f32(vmulq_f32(ni[j], prv[j]), nr[j], piv[j]);
                }
                vst1q_f32(ap1, a1);
                t += 2;
            }
            if t < acc_len {
                let ap = accp.add(t * LANES + go);
                let mut a = vld1q_f32(ap);
                for j in 0..K {
                    a = vaddq_f32(a, rv[j]);
                    nr[j] = vfmaq_f32(vmulq_f32(iv[j], npiv[j]), rv[j], prv[j]);
                    ni[j] = vfmaq_f32(vmulq_f32(iv[j], prv[j]), rv[j], piv[j]);
                }
                vst1q_f32(ap, a);
                rv = nr;
                iv = ni;
            }
            for j in 0..K {
                let at = (start + j) * LANES + go;
                vst1q_f32(srp.add(at), rv[j]);
                vst1q_f32(sip.add(at), iv[j]);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn decay_neon(sr: &mut [Lane], si: &mut [Lane], pr: &[Lane], pi: &[Lane], acc: &mut [Lane]) {
    let n = sr.len().min(si.len()).min(pr.len()).min(pi.len());
    if n == 0 || acc.is_empty() {
        return;
    }
    if acc.len() == 1 {
        return decay_body::<true, false>(sr, si, &pr[..n], &pi[..n], acc);
    }
    let mut c = 0;
    while c + 4 <= n {
        unsafe { decay_neon_batch::<4>(sr, si, pr, pi, acc, c) };
        c += 4;
    }
    match n - c {
        3 => unsafe { decay_neon_batch::<3>(sr, si, pr, pi, acc, c) },
        2 => unsafe { decay_neon_batch::<2>(sr, si, pr, pi, acc, c) },
        1 => decay_body::<true, false>(&mut sr[c..n], &mut si[c..n], &pr[c..n], &pi[c..n], acc),
        _ => {}
    }
}

/// Driven chunks, K at a time over one 4-lane slice of `acc`. Like `decay_neon_batch` the
/// accumulator is streamed once per K chunks instead of once per chunk; the state's real part
/// ping-pongs across two samples (`rv` -> `nr` -> `rv`) so there are no loop-carried copies.
/// Same arithmetic and chunk order as `driven_body`, so bit-exact.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn driven_neon_batch<const K: usize>(
    sr: &mut [Lane],
    si: &mut [Lane],
    pr: &[Lane],
    pi: &[Lane],
    br: &[Lane],
    bi: &[Lane],
    x: &[f32],
    acc: &mut [Lane],
    start: usize,
) {
    unsafe {
        let acc_len = acc.len().min(x.len());
        let srp = sr.as_mut_ptr() as *mut f32;
        let sip = si.as_mut_ptr() as *mut f32;
        let prp = pr.as_ptr() as *const f32;
        let pip = pi.as_ptr() as *const f32;
        let brp = br.as_ptr() as *const f32;
        let bip = bi.as_ptr() as *const f32;
        let xp = x.as_ptr();
        let accp = acc.as_mut_ptr() as *mut f32;
        for g in 0..4 {
            let go = 4 * g;
            let mut rv = [vdupq_n_f32(0.0); K];
            let mut iv = [vdupq_n_f32(0.0); K];
            let mut prv = [vdupq_n_f32(0.0); K];
            let mut piv = [vdupq_n_f32(0.0); K];
            let mut npiv = [vdupq_n_f32(0.0); K];
            let mut brv = [vdupq_n_f32(0.0); K];
            let mut biv = [vdupq_n_f32(0.0); K];
            for j in 0..K {
                let at = (start + j) * LANES + go;
                rv[j] = vld1q_f32(srp.add(at));
                iv[j] = vld1q_f32(sip.add(at));
                prv[j] = vld1q_f32(prp.add(at));
                piv[j] = vld1q_f32(pip.add(at));
                brv[j] = vld1q_f32(brp.add(at));
                biv[j] = vld1q_f32(bip.add(at));
                npiv[j] = vnegq_f32(piv[j]);
            }
            let mut nr = [vdupq_n_f32(0.0); K];
            let mut t = 0;
            while t + 2 <= acc_len {
                let x0 = vdupq_n_f32(*xp.add(t));
                let ap0 = accp.add(t * LANES + go);
                let mut a0 = vld1q_f32(ap0);
                for j in 0..K {
                    let t0 = vmulq_f32(iv[j], npiv[j]);
                    iv[j] = vmulq_f32(iv[j], prv[j]);
                    iv[j] = vfmaq_f32(iv[j], rv[j], piv[j]);
                    nr[j] = vfmaq_f32(t0, rv[j], prv[j]);
                    nr[j] = vfmaq_f32(nr[j], brv[j], x0);
                    iv[j] = vfmaq_f32(iv[j], biv[j], x0);
                    a0 = vaddq_f32(a0, nr[j]);
                }
                vst1q_f32(ap0, a0);
                let x1 = vdupq_n_f32(*xp.add(t + 1));
                let ap1 = accp.add((t + 1) * LANES + go);
                let mut a1 = vld1q_f32(ap1);
                for j in 0..K {
                    let t0 = vmulq_f32(iv[j], npiv[j]);
                    iv[j] = vmulq_f32(iv[j], prv[j]);
                    iv[j] = vfmaq_f32(iv[j], nr[j], piv[j]);
                    rv[j] = vfmaq_f32(t0, nr[j], prv[j]);
                    rv[j] = vfmaq_f32(rv[j], brv[j], x1);
                    iv[j] = vfmaq_f32(iv[j], biv[j], x1);
                    a1 = vaddq_f32(a1, rv[j]);
                }
                vst1q_f32(ap1, a1);
                t += 2;
            }
            if t < acc_len {
                let x0 = vdupq_n_f32(*xp.add(t));
                let ap = accp.add(t * LANES + go);
                let mut a = vld1q_f32(ap);
                for j in 0..K {
                    let t0 = vmulq_f32(iv[j], npiv[j]);
                    iv[j] = vmulq_f32(iv[j], prv[j]);
                    iv[j] = vfmaq_f32(iv[j], rv[j], piv[j]);
                    nr[j] = vfmaq_f32(t0, rv[j], prv[j]);
                    nr[j] = vfmaq_f32(nr[j], brv[j], x0);
                    iv[j] = vfmaq_f32(iv[j], biv[j], x0);
                    a = vaddq_f32(a, nr[j]);
                }
                vst1q_f32(ap, a);
                rv = nr;
            }
            for j in 0..K {
                let at = (start + j) * LANES + go;
                vst1q_f32(srp.add(at), rv[j]);
                vst1q_f32(sip.add(at), iv[j]);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn driven_neon(
    sr: &mut [Lane],
    si: &mut [Lane],
    pr: &[Lane],
    pi: &[Lane],
    br: &[Lane],
    bi: &[Lane],
    x: &[f32],
    acc: &mut [Lane],
) {
    let n = sr.len().min(si.len()).min(pr.len()).min(pi.len()).min(br.len()).min(bi.len());
    if n == 0 || acc.is_empty() || x.is_empty() {
        return;
    }
    let mut c = 0;
    while c + 3 <= n {
        unsafe { driven_neon_batch::<3>(sr, si, pr, pi, br, bi, x, acc, c) };
        c += 3;
    }
    match n - c {
        2 => unsafe { driven_neon_batch::<2>(sr, si, pr, pi, br, bi, x, acc, c) },
        1 => driven_body::<true, false>(&mut sr[c..n], &mut si[c..n], &pr[c..n], &pi[c..n], &br[c..n], &bi[c..n], x, acc),
        _ => {}
    }
}

/// Driven-with-ramp chunks, K at a time over one 4-lane slice of `acc`; the drive states
/// `br`/`bi` advance in place, the real part ping-pongs as in `driven_neon_batch`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn driven_ramp_neon_batch<const K: usize>(
    sr: &mut [Lane],
    si: &mut [Lane],
    pr: &[Lane],
    pi: &[Lane],
    br: &mut [Lane],
    bi: &mut [Lane],
    dbr: &[Lane],
    dbi: &[Lane],
    x: &[f32],
    acc: &mut [Lane],
    start: usize,
) {
    unsafe {
        let acc_len = acc.len().min(x.len());
        let srp = sr.as_mut_ptr() as *mut f32;
        let sip = si.as_mut_ptr() as *mut f32;
        let prp = pr.as_ptr() as *const f32;
        let pip = pi.as_ptr() as *const f32;
        let brp = br.as_mut_ptr() as *mut f32;
        let bip = bi.as_mut_ptr() as *mut f32;
        let dbrp = dbr.as_ptr() as *const f32;
        let dbip = dbi.as_ptr() as *const f32;
        let xp = x.as_ptr();
        let accp = acc.as_mut_ptr() as *mut f32;
        for g in 0..4 {
            let go = 4 * g;
            let mut rv = [vdupq_n_f32(0.0); K];
            let mut iv = [vdupq_n_f32(0.0); K];
            let mut prv = [vdupq_n_f32(0.0); K];
            let mut piv = [vdupq_n_f32(0.0); K];
            let mut npiv = [vdupq_n_f32(0.0); K];
            let mut brv = [vdupq_n_f32(0.0); K];
            let mut biv = [vdupq_n_f32(0.0); K];
            let mut dbrv = [vdupq_n_f32(0.0); K];
            let mut dbiv = [vdupq_n_f32(0.0); K];
            for j in 0..K {
                let at = (start + j) * LANES + go;
                rv[j] = vld1q_f32(srp.add(at));
                iv[j] = vld1q_f32(sip.add(at));
                prv[j] = vld1q_f32(prp.add(at));
                piv[j] = vld1q_f32(pip.add(at));
                brv[j] = vld1q_f32(brp.add(at));
                biv[j] = vld1q_f32(bip.add(at));
                dbrv[j] = vld1q_f32(dbrp.add(at));
                dbiv[j] = vld1q_f32(dbip.add(at));
                npiv[j] = vnegq_f32(piv[j]);
            }
            let mut nr = [vdupq_n_f32(0.0); K];
            let mut t = 0;
            while t + 2 <= acc_len {
                let x0 = vdupq_n_f32(*xp.add(t));
                let ap0 = accp.add(t * LANES + go);
                let mut a0 = vld1q_f32(ap0);
                for j in 0..K {
                    brv[j] = vaddq_f32(brv[j], dbrv[j]);
                    biv[j] = vaddq_f32(biv[j], dbiv[j]);
                    let t0 = vmulq_f32(iv[j], npiv[j]);
                    iv[j] = vmulq_f32(iv[j], prv[j]);
                    iv[j] = vfmaq_f32(iv[j], rv[j], piv[j]);
                    nr[j] = vfmaq_f32(t0, rv[j], prv[j]);
                    nr[j] = vfmaq_f32(nr[j], brv[j], x0);
                    iv[j] = vfmaq_f32(iv[j], biv[j], x0);
                    a0 = vaddq_f32(a0, nr[j]);
                }
                vst1q_f32(ap0, a0);
                let x1 = vdupq_n_f32(*xp.add(t + 1));
                let ap1 = accp.add((t + 1) * LANES + go);
                let mut a1 = vld1q_f32(ap1);
                for j in 0..K {
                    brv[j] = vaddq_f32(brv[j], dbrv[j]);
                    biv[j] = vaddq_f32(biv[j], dbiv[j]);
                    let t0 = vmulq_f32(iv[j], npiv[j]);
                    iv[j] = vmulq_f32(iv[j], prv[j]);
                    iv[j] = vfmaq_f32(iv[j], nr[j], piv[j]);
                    rv[j] = vfmaq_f32(t0, nr[j], prv[j]);
                    rv[j] = vfmaq_f32(rv[j], brv[j], x1);
                    iv[j] = vfmaq_f32(iv[j], biv[j], x1);
                    a1 = vaddq_f32(a1, rv[j]);
                }
                vst1q_f32(ap1, a1);
                t += 2;
            }
            if t < acc_len {
                let x0 = vdupq_n_f32(*xp.add(t));
                let ap = accp.add(t * LANES + go);
                let mut a = vld1q_f32(ap);
                for j in 0..K {
                    brv[j] = vaddq_f32(brv[j], dbrv[j]);
                    biv[j] = vaddq_f32(biv[j], dbiv[j]);
                    let t0 = vmulq_f32(iv[j], npiv[j]);
                    iv[j] = vmulq_f32(iv[j], prv[j]);
                    iv[j] = vfmaq_f32(iv[j], rv[j], piv[j]);
                    nr[j] = vfmaq_f32(t0, rv[j], prv[j]);
                    nr[j] = vfmaq_f32(nr[j], brv[j], x0);
                    iv[j] = vfmaq_f32(iv[j], biv[j], x0);
                    a = vaddq_f32(a, nr[j]);
                }
                vst1q_f32(ap, a);
                rv = nr;
            }
            for j in 0..K {
                let at = (start + j) * LANES + go;
                vst1q_f32(srp.add(at), rv[j]);
                vst1q_f32(sip.add(at), iv[j]);
                vst1q_f32(brp.add(at), brv[j]);
                vst1q_f32(bip.add(at), biv[j]);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn driven_ramp_neon(
    sr: &mut [Lane],
    si: &mut [Lane],
    pr: &[Lane],
    pi: &[Lane],
    br: &mut [Lane],
    bi: &mut [Lane],
    dbr: &[Lane],
    dbi: &[Lane],
    x: &[f32],
    acc: &mut [Lane],
) {
    let n = sr.len().min(si.len()).min(pr.len()).min(pi.len()).min(br.len()).min(bi.len()).min(dbr.len()).min(dbi.len());
    if n == 0 || acc.is_empty() || x.is_empty() {
        return;
    }
    let mut c = 0;
    while c + 2 <= n {
        unsafe { driven_ramp_neon_batch::<2>(sr, si, pr, pi, br, bi, dbr, dbi, x, acc, c) };
        c += 2;
    }
    if c < n {
        driven_ramp_body::<true>(&mut sr[c..n], &mut si[c..n], &pr[c..n], &pi[c..n], &mut br[c..n], &mut bi[c..n], &dbr[c..n], &dbi[c..n], x, acc);
    }
}

/// Portable fallback pairs chunks (AVX2 has enough registers for two whole chunks); aarch64
/// uses the grouped NEON kernels above instead.
#[cfg(not(target_arch = "aarch64"))]
const PORTABLE_PAIR: bool = true;

pub fn decay(sr: &mut [Lane], si: &mut [Lane], pr: &[Lane], pi: &[Lane], acc: &mut [Lane]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON/FMA are mandatory on aarch64.
        return unsafe { decay_neon(sr, si, pr, pi, acc) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: the CPU supports AVX2 and FMA (checked above)
            return unsafe { decay_avx2(sr, si, pr, pi, acc) };
        }
        decay_body::<PORTABLE_FMA, PORTABLE_PAIR>(sr, si, pr, pi, acc)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn driven(sr: &mut [Lane], si: &mut [Lane], pr: &[Lane], pi: &[Lane], br: &[Lane], bi: &[Lane], x: &[f32], acc: &mut [Lane]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON/FMA are mandatory on aarch64.
        return unsafe { driven_neon(sr, si, pr, pi, br, bi, x, acc) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: the CPU supports AVX2 and FMA (checked above)
            return unsafe { driven_avx2(sr, si, pr, pi, br, bi, x, acc) };
        }
        driven_body::<PORTABLE_FMA, PORTABLE_PAIR>(sr, si, pr, pi, br, bi, x, acc)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn driven_ramp(
    sr: &mut [Lane],
    si: &mut [Lane],
    pr: &[Lane],
    pi: &[Lane],
    br: &mut [Lane],
    bi: &mut [Lane],
    dbr: &[Lane],
    dbi: &[Lane],
    x: &[f32],
    acc: &mut [Lane],
) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON/FMA are mandatory on aarch64.
        return unsafe { driven_ramp_neon(sr, si, pr, pi, br, bi, dbr, dbi, x, acc) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: the CPU supports AVX2 and FMA (checked above)
            return unsafe { driven_ramp_avx2(sr, si, pr, pi, br, bi, dbr, dbi, x, acc) };
        }
        driven_ramp_body::<PORTABLE_FMA>(sr, si, pr, pi, br, bi, dbr, dbi, x, acc)
    }
}

/// Sum of the lanes of each sample (in double precision, as a pairwise tree: it vectorizes, where a
/// sum in the lanes' order could not).
#[inline(always)]
fn lane_sums_body(acc: &[Lane], out: &mut [f64]) {
    for (a, o) in acc.iter().zip(out) {
        let mut v = [0.0f64; LANES];
        for (d, &x) in v.iter_mut().zip(a) {
            *d = x as f64;
        }
        let mut half = LANES / 2;
        while half > 0 {
            for i in 0..half {
                v[i] += v[i + half];
            }
            half /= 2;
        }
        *o += v[0];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn lane_sums_avx2(acc: &[Lane], out: &mut [f64]) {
    lane_sums_body(acc, out)
}

pub fn lane_sums(acc: &[Lane], out: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: the CPU supports AVX2 and FMA (checked above)
        return unsafe { lane_sums_avx2(acc, out) };
    }
    lane_sums_body(acc, out)
}

/// Lane-padded length.
pub fn padded(n: usize) -> usize {
    n.div_ceil(LANES) * LANES
}

#[cfg(test)]
mod tests {
    use super::*;

    /// n lanes of numbers in −1 … 1
    fn lanes(n: usize, seed: u32) -> Vec<Lane> {
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / (1 << 23) as f32 - 1.0
        };
        (0..n).map(|_| std::array::from_fn(|_| next())).collect()
    }

    #[test]
    fn chunks_together_sound_as_one_after_another() {
        // two chunks at a time (and the odd one left over) give the same bits as each by itself
        let x: Vec<f32> = lanes(4, 7).concat();
        for n in 1..=5 {
            let (pr, pi, br, bi) = (lanes(n, 1), lanes(n, 2), lanes(n, 3), lanes(n, 4));
            let pr: Vec<Lane> = pr.iter().map(|p| p.map(|v| 0.7 * v)).collect();
            let pi: Vec<Lane> = pi.iter().map(|p| p.map(|v| 0.7 * v)).collect();
            type Run<'a> = &'a dyn Fn(&mut [Lane], &mut [Lane], std::ops::Range<usize>, &mut [Lane]);
            let runs: [Run; 6] = [
                &|sr, si, c, acc| decay(sr, si, &pr[c.clone()], &pi[c], acc),
                &|sr, si, c, acc| driven(sr, si, &pr[c.clone()], &pi[c.clone()], &br[c.clone()], &bi[c], &x, acc),
                &|sr, si, c, acc| decay_body::<false, true>(sr, si, &pr[c.clone()], &pi[c], acc),
                &|sr, si, c, acc| decay_body::<false, false>(sr, si, &pr[c.clone()], &pi[c], acc),
                &|sr, si, c, acc| driven_body::<false, true>(sr, si, &pr[c.clone()], &pi[c.clone()], &br[c.clone()], &bi[c], &x, acc),
                &|sr, si, c, acc| driven_body::<false, false>(sr, si, &pr[c.clone()], &pi[c.clone()], &br[c.clone()], &bi[c], &x, acc),
            ];
            for (k, run) in runs.iter().enumerate() {
                let state = || (lanes(n, 5), lanes(n, 6), vec![[0.0f32; LANES]; x.len()]);
                let (mut r, mut i, mut acc) = state();
                run(&mut r, &mut i, 0..n, &mut acc);
                let (mut r1, mut i1, mut acc1) = state();
                for c in 0..n {
                    run(&mut r1[c..c + 1], &mut i1[c..c + 1], c..c + 1, &mut acc1);
                }
                assert!(r == r1 && i == i1 && acc == acc1, "kernel {k}, {n} chunks");
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_cmac_matches_scalar_bits() {
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / 16_777_216.0 - 0.5) * 2.0
        };
        for &n in &[1usize, 2, 3, 4, 5, 7, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1025, 2048, 2053] {
            let x: Vec<realfft::num_complex::Complex32> = (0..n).map(|_| realfft::num_complex::Complex32::new(next(), next())).collect();
            let h: Vec<realfft::num_complex::Complex32> = (0..n).map(|_| realfft::num_complex::Complex32::new(next(), next())).collect();
            let a: Vec<realfft::num_complex::Complex32> = (0..n).map(|_| realfft::num_complex::Complex32::new(next(), next())).collect();
            let mut expected = a.clone();
            cmac_body::<true>(&mut expected, &x, &h);
            for f in [cmac_neon, cmac] {
                let mut got = a.clone();
                f(&mut got, &x, &h);
                for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
                    assert_eq!((g.re.to_bits(), g.im.to_bits()), (e.re.to_bits(), e.im.to_bits()), "n={n} k={i}");
                }
            }
        }
    }


    #[cfg(target_arch = "aarch64")]
    #[test]
    fn fused_cmac2_one_matches_separate_channels() {
        let mut s = 0x0dd0_cafe_beef_1234u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / 16_777_216.0 - 0.5) * 2.0
        };
        for &n in &[1usize, 4, 31, 32, 33, 65, 129, 1025, 2053] {
            let x: Vec<realfft::num_complex::Complex32> = (0..n).map(|_| realfft::num_complex::Complex32::new(next(), next())).collect();
            let h0: Vec<realfft::num_complex::Complex32> = (0..n).map(|_| realfft::num_complex::Complex32::new(next(), next())).collect();
            let h1: Vec<realfft::num_complex::Complex32> = (0..n).map(|_| realfft::num_complex::Complex32::new(next(), next())).collect();
            let a0: Vec<realfft::num_complex::Complex32> = (0..n).map(|_| realfft::num_complex::Complex32::new(next(), next())).collect();
            let a1: Vec<realfft::num_complex::Complex32> = (0..n).map(|_| realfft::num_complex::Complex32::new(next(), next())).collect();
            let (mut e0, mut e1) = (a0.clone(), a1.clone());
            cmac(&mut e0, &x, &h0);
            cmac(&mut e1, &x, &h1);
            let (mut g0, mut g1) = (a0, a1);
            unsafe { cmac2_one(&mut g0, &mut g1, &x, &h0, &h1); }
            for i in 0..n {
                assert_eq!((g0[i].re.to_bits(), g0[i].im.to_bits()), (e0[i].re.to_bits(), e0[i].im.to_bits()), "n={n} ch0 i={i}");
                assert_eq!((g1[i].re.to_bits(), g1[i].im.to_bits()), (e1[i].re.to_bits(), e1[i].im.to_bits()), "n={n} ch1 i={i}");
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_decay_matches_portable_bits() {
        let mut s = 0x9182_7364_5abc_def1u64;
        let mut next = || {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            ((s >> 40) as f32 / 16_777_216.0 - 0.5) * 2.0
        };
        for &chunks in &[1usize, 2, 3, 4, 5, 6, 7, 8, 9, 12] {
            for &samples in &[1usize, 2, 3, 7, 16, 63, 64, 65] {
                let pr: Vec<Lane> = (0..chunks).map(|_| std::array::from_fn(|_| next() * 0.99)).collect();
                let pi: Vec<Lane> = (0..chunks).map(|_| std::array::from_fn(|_| next() * 0.09)).collect();
                let sr: Vec<Lane> = (0..chunks).map(|_| std::array::from_fn(|_| next())).collect();
                let si: Vec<Lane> = (0..chunks).map(|_| std::array::from_fn(|_| next())).collect();
                let acc: Vec<Lane> = (0..samples).map(|_| std::array::from_fn(|_| next())).collect();
                let (mut r0, mut i0, mut a0) = (sr.clone(), si.clone(), acc.clone());
                let (mut r1, mut i1, mut a1) = (sr, si, acc);
                unsafe { decay_neon(&mut r0, &mut i0, &pr, &pi, &mut a0) };
                decay_body::<true, false>(&mut r1, &mut i1, &pr, &pi, &mut a1);
                assert!(r0 == r1 && i0 == i1 && a0 == a1, "chunks={chunks} samples={samples}");
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_driven_matches_portable_bits() {
        let mut s = 0x2345_6789_abcd_ef01u64;
        let mut next = || {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            ((s >> 40) as f32 / 16_777_216.0 - 0.5) * 2.0
        };
        for &chunks in &[1usize, 2, 3, 4, 5, 6, 7, 8, 9, 12] {
            for &samples in &[1usize, 2, 3, 7, 16, 63, 64, 65] {
                let pr: Vec<Lane> = (0..chunks).map(|_| std::array::from_fn(|_| next() * 0.99)).collect();
                let pi: Vec<Lane> = (0..chunks).map(|_| std::array::from_fn(|_| next() * 0.09)).collect();
                let br: Vec<Lane> = (0..chunks).map(|_| std::array::from_fn(|_| next() * 0.1)).collect();
                let bi: Vec<Lane> = (0..chunks).map(|_| std::array::from_fn(|_| next() * 0.1)).collect();
                let sr: Vec<Lane> = (0..chunks).map(|_| std::array::from_fn(|_| next())).collect();
                let si: Vec<Lane> = (0..chunks).map(|_| std::array::from_fn(|_| next())).collect();
                let x: Vec<f32> = (0..samples).map(|_| next()).collect();
                let acc: Vec<Lane> = (0..samples).map(|_| std::array::from_fn(|_| next())).collect();
                let (mut r0, mut i0, mut a0) = (sr.clone(), si.clone(), acc.clone());
                let (mut r1, mut i1, mut a1) = (sr, si, acc);
                unsafe { driven_neon(&mut r0, &mut i0, &pr, &pi, &br, &bi, &x, &mut a0) };
                driven_body::<true, false>(&mut r1, &mut i1, &pr, &pi, &br, &bi, &x, &mut a1);
                assert!(r0 == r1 && i0 == i1 && a0 == a1, "driven chunks={chunks} samples={samples}");
                let dbr: Vec<Lane> = (0..chunks).map(|_| std::array::from_fn(|_| next() * 0.01)).collect();
                let dbi: Vec<Lane> = (0..chunks).map(|_| std::array::from_fn(|_| next() * 0.01)).collect();
                let (mut b0r, mut b0i, mut b1r, mut b1i) = (br.clone(), bi.clone(), br, bi);
                let (mut r0, mut i0, mut a0) = (r1.clone(), i1.clone(), a1.clone());
                let (mut r1, mut i1, mut a1) = (r1, i1, a1);
                unsafe { driven_ramp_neon(&mut r0, &mut i0, &pr, &pi, &mut b0r, &mut b0i, &dbr, &dbi, &x, &mut a0) };
                driven_ramp_body::<true>(&mut r1, &mut i1, &pr, &pi, &mut b1r, &mut b1i, &dbr, &dbi, &x, &mut a1);
                assert!(r0 == r1 && i0 == i1 && a0 == a1 && b0r == b1r && b0i == b1i, "ramp chunks={chunks} samples={samples}");
            }
        }
    }

    #[test]
    #[ignore]
    fn decay_bench() {
        use std::time::Instant;
        let samples: usize = std::env::var("DECAY_SAMPLES").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
        let max_chunks: usize = std::env::var("DECAY_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        let iters: usize = std::env::var("DECAY_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(20_000);
        for chunks in 1..=max_chunks {
            let mut x = 0x1234_5678_9abc_def0u64;
            let mut next = || {
                x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                ((x >> 40) as f32 / 16_777_216.0 - 0.5) * 2.0
            };
            let pr: Vec<Lane> = (0..chunks).map(|c| std::array::from_fn(|l| {
                let th = 0.002 + 0.01 * ((c * 16 + l) % 97) as f32;
                th.cos()
            })).collect();
            let pi: Vec<Lane> = (0..chunks).map(|c| std::array::from_fn(|l| {
                let th = 0.002 + 0.01 * ((c * 16 + l) % 97) as f32;
                th.sin()
            })).collect();
            let mut sr: Vec<Lane> = (0..chunks).map(|_| std::array::from_fn(|_| next() * 1e-3)).collect();
            let mut si: Vec<Lane> = (0..chunks).map(|_| std::array::from_fn(|_| next() * 1e-3)).collect();
            let mut acc = vec![[0.0f32; LANES]; samples];
            for _ in 0..64 { decay(&mut sr, &mut si, &pr, &pi, &mut acc); }
            for a in &mut acc { a.fill(0.0); }
            let t0 = Instant::now();
            for _ in 0..iters {
                decay(&mut sr, &mut si, &pr, &pi, &mut acc);
            }
            let dt = t0.elapsed().as_secs_f64();
            let call_ns = dt * 1e9 / iters as f64;
            let ps = call_ns / (chunks * samples) as f64 * 1000.0;
            let h = sr[0][0].to_bits() ^ si[0][0].to_bits() ^ acc[0][0].to_bits();
            println!("chunks={chunks} samples={samples} iters={iters} ns_call={call_ns:.1} ps_chunk_sample={ps:.1} hash={h:08x}");
        }
    }

    #[test]
    #[ignore]
    fn driven_bench() {
        use std::time::Instant;
        let samples: usize = std::env::var("DRIVEN_SAMPLES").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
        let min_chunks: usize = std::env::var("DRIVEN_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        let max_chunks: usize = std::env::var("DRIVEN_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        let iters: usize = std::env::var("DRIVEN_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(10_000);
        let mode = std::env::var("DRIVEN_RAMP").unwrap_or_else(|_| "both".into());
        let ramps: &[bool] = match mode.as_str() { "0" => &[false], "1" => &[true], _ => &[false, true] };
        for &ramp in ramps {
            for chunks in min_chunks..=max_chunks {
                let mut x = 0x1234_5678_9abc_def0u64;
                let mut next = || {
                    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                    ((x >> 40) as f32 / 16_777_216.0 - 0.5) * 2.0
                };
                let pr: Vec<Lane> = (0..chunks).map(|c| std::array::from_fn(|l| {
                    let th = 0.02 + 0.015 * ((c * 16 + l) % 97) as f32;
                    th.cos()
                })).collect();
                let pi: Vec<Lane> = (0..chunks).map(|c| std::array::from_fn(|l| {
                    let th = 0.02 + 0.015 * ((c * 16 + l) % 97) as f32;
                    th.sin()
                })).collect();
                let mut sr: Vec<Lane> = (0..chunks).map(|_| std::array::from_fn(|_| next() * 1e-3)).collect();
                let mut si: Vec<Lane> = (0..chunks).map(|_| std::array::from_fn(|_| next() * 1e-3)).collect();
                let mut br: Vec<Lane> = (0..chunks).map(|_| std::array::from_fn(|_| next() * 1e-3)).collect();
                let mut bi: Vec<Lane> = (0..chunks).map(|_| std::array::from_fn(|_| next() * 1e-3)).collect();
                let dbr: Vec<Lane> = (0..chunks).map(|_| std::array::from_fn(|_| next() * 1e-8)).collect();
                let dbi: Vec<Lane> = (0..chunks).map(|_| std::array::from_fn(|_| next() * 1e-8)).collect();
                let xs: Vec<f32> = (0..samples).map(|_| next() * 1e-2).collect();
                let mut acc = vec![[0.0f32; LANES]; samples];
                let call = |sr: &mut [Lane], si: &mut [Lane], br: &mut [Lane], bi: &mut [Lane], acc: &mut [Lane]| {
                    if ramp {
                        driven_ramp(sr, si, &pr, &pi, br, bi, &dbr, &dbi, &xs, acc);
                    } else {
                        driven(sr, si, &pr, &pi, br, bi, &xs, acc);
                    }
                };
                for _ in 0..16 { call(&mut sr, &mut si, &mut br, &mut bi, &mut acc); }
                for a in &mut acc { a.fill(0.0); }
                let t0 = Instant::now();
                for _ in 0..iters { call(&mut sr, &mut si, &mut br, &mut bi, &mut acc); }
                let dt = t0.elapsed().as_secs_f64();
                let call_ns = dt * 1e9 / iters as f64;
                let ps = call_ns / (chunks * samples) as f64 * 1000.0;
                let mut h = 0xcbf29ce484222325u64;
                for l in sr.iter().chain(si.iter()).chain(br.iter()).chain(bi.iter()).chain(acc.iter()) {
                    for &v in l {
                        h ^= v.to_bits() as u64;
                        h = h.wrapping_mul(0x100_0000_01b3);
                    }
                }
                let name = if ramp { "ramp" } else { "driven" };
                println!("kernel={name} chunks={chunks} samples={samples} iters={iters} ns_call={call_ns:.1} ps_chunk_sample={ps:.1} hash={h:016x}");
            }
        }
    }
}
