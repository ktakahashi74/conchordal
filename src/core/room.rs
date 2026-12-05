//! Finite room responses at 48 kHz. See docs/room-generation.md.

use fearless_simd::{Level, Simd, dispatch, f32x8, prelude::*};
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{FftNum, num_complex::Complex};
use serde::{Deserialize, Serialize};

use std::sync::Arc;

pub(crate) const SAMPLE_RATE: u32 = 48_000;
const FS: f64 = SAMPLE_RATE as f64;
const CENTRES: [f64; 10] = [
    31.5, 63., 125., 250., 500., 1000., 2000., 4000., 8000., 16000.,
];

/// A measured room whose reflected field is synthesized. See docs/room-generation.md.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoomKind {
    MaesHowe,
    StAndrewsLyddington,
    R1ReactorHall,
    #[default]
    YorkMinster,
}

struct Measured {
    /// Octave-band T30 in seconds at `CENTRES`.
    t30: [f64; 10],
    /// First reflected sample.
    delay: usize,
    /// Response length in samples.
    length: usize,
    /// Reflected over direct energy at the measured distance, in dB.
    reflected_db: f64,
    /// Source-receiver distance of the measurement in metres.
    distance_m: f32,
}

// Neolithic stone chamber, about 100 m^3 (space-net, University of York).
const MAES_HOWE: Measured = Measured {
    t30: [0.75, 0.79, 0.87, 0.60, 0.57, 0.51, 0.46, 0.42, 0.37, 0.30],
    delay: 690,
    length: 41_760,
    reflected_db: -5.82,
    distance_m: 2.0,
};

// Village church with acoustic jars, about 2600 m^3 (space-net).
const ST_ANDREWS_LYDDINGTON: Measured = Measured {
    t30: [2.04, 2.01, 1.44, 1.28, 1.23, 1.49, 1.46, 1.24, 0.86, 0.51],
    delay: 124,
    length: 97_920,
    reflected_db: 3.29,
    distance_m: 11.5,
};

// Concrete reactor hall 25 m underground, about 3500 m^3 (OpenAIR, KTH).
const R1_REACTOR_HALL: Measured = Measured {
    t30: [6.98, 5.45, 4.49, 5.15, 5.43, 4.78, 3.60, 2.51, 1.45, 0.98],
    delay: 136,
    length: 335_040,
    reflected_db: 10.45,
    distance_m: 14.88,
};

// Cathedral, about 140000 m^3 (space-net).
const YORK_MINSTER: Measured = Measured {
    t30: [5.90, 6.88, 7.24, 7.22, 6.92, 6.10, 4.75, 3.26, 1.80, 1.03],
    delay: 121,
    length: 351_360,
    reflected_db: 5.16,
    distance_m: 23.5,
};

impl RoomKind {
    pub(crate) const NAMED: [(&'static str, Self); 4] = [
        ("maes_howe", Self::MaesHowe),
        ("st_andrews_lyddington", Self::StAndrewsLyddington),
        ("r1_reactor_hall", Self::R1ReactorHall),
        ("york_minster", Self::YorkMinster),
    ];

    fn measured(self) -> &'static Measured {
        match self {
            Self::MaesHowe => &MAES_HOWE,
            Self::StAndrewsLyddington => &ST_ANDREWS_LYDDINGTON,
            Self::R1ReactorHall => &R1_REACTOR_HALL,
            Self::YorkMinster => &YORK_MINSTER,
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        Self::NAMED.iter().find(|(_, k)| *k == self).unwrap().0
    }

    /// Reflections are scaled by the inverse of this distance, like a direct path.
    pub(crate) fn distance_m(self) -> f32 {
        self.measured().distance_m
    }
}

struct Radix2<T> {
    reverse: Vec<usize>,
    roots: Vec<Complex<T>>,
}

impl<T: FftNum> Radix2<T> {
    fn new(n: usize) -> Self {
        let reverse = (0..n)
            .map(|i| i.reverse_bits() >> (usize::BITS - n.ilog2()))
            .collect();
        let roots = (0..n / 2)
            .map(|k| {
                let phase = -std::f64::consts::TAU * k as f64 / n as f64;
                let (s, c) = phase.sin_cos();
                Complex::new(T::from_f64(c).unwrap(), T::from_f64(s).unwrap())
            })
            .collect();
        Self { reverse, roots }
    }

    fn transform(&self, x: &mut [Complex<T>], inverse: bool) {
        let n = x.len();
        for (i, &j) in self.reverse.iter().enumerate() {
            if j > i {
                x.swap(i, j);
            }
        }
        let mut width = 2;
        while width <= n {
            for chunk in x.chunks_exact_mut(width) {
                let (lo, hi) = chunk.split_at_mut(width / 2);
                for (k, (a, b)) in lo.iter_mut().zip(hi).enumerate() {
                    let mut root = self.roots[k * (n / width)];
                    if inverse {
                        root.im = -root.im;
                    }
                    let t = *b * root;
                    *b = *a - t;
                    *a = *a + t;
                }
            }
            width *= 2;
        }
        if inverse {
            let scale = T::from_f64(1.0 / n as f64).unwrap();
            for z in x {
                *z = *z * scale;
            }
        }
    }
}

// PCG XSL RR 128/64, fixed state and odd increment.
fn phase(state: &mut u128) -> f64 {
    let old = *state;
    *state = old
        .wrapping_mul(47026247687942121848144207491837523525)
        .wrapping_add(1);
    let word = ((old >> 64) as u64 ^ old as u64).rotate_right((old >> 122) as u32);
    (word >> 11) as f64 * (std::f64::consts::TAU / (1u64 << 53) as f64)
}

/// Synthesize the complete impulse response, including its unit direct tap.
pub fn response(kind: RoomKind) -> Vec<f32> {
    synthesize(kind.measured(), false)
}

/// Presentation-only right ear, sharing the left ear's direct tap and decay targets.
pub fn right_response(kind: RoomKind) -> Vec<f32> {
    synthesize(kind.measured(), true)
}

pub fn york_response() -> Vec<f32> {
    response(RoomKind::YorkMinster)
}

pub fn york_right_response() -> Vec<f32> {
    right_response(RoomKind::YorkMinster)
}

fn coherence(hz: f64) -> f64 {
    let table = include_bytes!("room_coherence.f64le");
    let at = hz / 25.;
    let index = at.floor() as usize;
    let value = |i: usize| f64::from_le_bytes(table[i * 8..i * 8 + 8].try_into().unwrap());
    value(index) + at.fract() * (value(index + 1) - value(index))
}

fn synthesize(room: &Measured, right: bool) -> Vec<f32> {
    let m = room.length.next_power_of_two();
    let plan = Radix2::new(m);
    let mut spectrum = vec![Complex::default(); m];
    let mut tail = vec![0.0; room.length - room.delay];
    let mut state = 17;
    let mut independent = 31;
    for (k, (&centre, &rt)) in CENTRES.iter().zip(&room.t30).enumerate() {
        let low = if k == 0 {
            centre / 2f64.sqrt()
        } else {
            (CENTRES[k - 1] * centre).sqrt()
        };
        let high = if k + 1 == CENTRES.len() {
            centre * 2f64.sqrt()
        } else {
            (CENTRES[k + 1] * centre).sqrt()
        };
        let bin = |hz: f64| (hz * m as f64 / FS).ceil() as usize;
        let bins = bin(low)..bin(high);
        // Parseval normalization gives each carrier unit mean square.
        let mut amplitude = m as f64 / (2.0 * bins.len() as f64).sqrt();
        spectrum.fill(Complex::default());
        for j in bins {
            let (s, c) = phase(&mut state).sin_cos();
            spectrum[j] = Complex::new(c, s);
            if right {
                let (s, c) = phase(&mut independent).sin_cos();
                let gamma = coherence(j as f64 * FS / m as f64);
                spectrum[j] =
                    spectrum[j] * gamma + Complex::new(c, s) * (1. - gamma * gamma).sqrt();
            }
            spectrum[m - j] = spectrum[j].conj();
        }
        plan.transform(&mut spectrum, true);
        let decay = 10f64.powf(-3.0 / (FS * rt));
        for (out, z) in tail.iter_mut().zip(&spectrum) {
            *out += z.re * amplitude;
            amplitude *= decay;
        }
    }
    for (i, v) in tail.iter_mut().take(96).enumerate() {
        *v *= 0.5 - 0.5 * (std::f64::consts::PI * (i + 1) as f64 / 96.).cos();
    }
    let gain =
        (10f64.powf(room.reflected_db / 10.0) / tail.iter().map(|x| x * x).sum::<f64>()).sqrt();
    let mut ir = vec![0.; room.length];
    ir[0] = 1.;
    for (h, x) in ir[room.delay..].iter_mut().zip(tail) {
        *h = (gain * x) as f32;
    }
    ir
}

/// Stage k transforms blocks of `STAGE_RATIO^k` hops. Stage 0 covers the first
/// `STAGE_RATIO` hops of the response, each later stage the next `STAGE_RATIO - 1` of
/// its blocks, and the last stage the rest (non-uniform partitions, Gardner 1995).
const STAGES: usize = 4;
const STAGE_RATIO: usize = 4;
const LANES: usize = 8;

/// Immutable non-uniform partition plan. The FIR is supplied independently of the hop size.
pub struct RoomKernel(Arc<RoomPlan>);

struct RoomPlan {
    stages: Vec<Stage>,
    hop: usize,
    length: usize,
    direct: f32,
    fft_len: usize,
    scratch_len: usize,
    stride: usize,
}

/// One block length. Partition `p` holds the `p`-th block-long segment of the stage's
/// part of the response, in split complex form scaled by the inverse transform length.
/// Stage 0 starts at lag 0 and serves the hop that completes its block; a later stage
/// starts one block in, so a completed block's output begins with the next hop (zero
/// latency).
struct Stage {
    block: usize,
    bins: usize,
    stride: usize,
    re: Vec<f32>,
    im: Vec<f32>,
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
}

impl Stage {
    fn parts(&self) -> usize {
        self.re.len() / self.stride
    }
}

impl RoomKernel {
    /// Prepare once, only for an enabled room. Tap zero is added in the time domain.
    pub fn new(response: &[f32], hop: usize) -> Self {
        Self::with_direct(response, hop, response[0])
    }

    pub(crate) fn with_direct(response: &[f32], hop: usize, direct: f32) -> Self {
        assert!(hop > 0 && !response.is_empty());
        let length = response.len();
        let mut planner = RealFftPlanner::<f32>::new();
        let mut stages = Vec::with_capacity(STAGES);
        let (mut start, mut block) = (0, hop);
        while start < length {
            let end = if stages.len() + 1 == STAGES {
                length
            } else {
                (STAGE_RATIO * block).min(length)
            };
            let m = (2 * block).next_power_of_two();
            let forward = planner.plan_fft_forward(m);
            let inverse = planner.plan_fft_inverse(m);
            let bins = m / 2 + 1;
            let stride = bins.next_multiple_of(LANES);
            let parts = (end - start).div_ceil(block);
            let mut re = vec![0.; parts * stride];
            let mut im = vec![0.; parts * stride];
            let mut time = forward.make_input_vec();
            let mut spectrum = forward.make_output_vec();
            let scale = 1. / m as f32;
            for p in 0..parts {
                let segment = start + p * block..(start + (p + 1) * block).min(end);
                time.fill(0.);
                time[..segment.len()].copy_from_slice(&response[segment.clone()]);
                if segment.start == 0 {
                    time[0] = 0.;
                }
                forward.process(&mut time, &mut spectrum).unwrap();
                for ((r, i), z) in re[p * stride..]
                    .iter_mut()
                    .zip(&mut im[p * stride..])
                    .zip(&spectrum)
                {
                    *r = z.re * scale;
                    *i = z.im * scale;
                }
            }
            stages.push(Stage {
                block,
                bins,
                stride,
                re,
                im,
                forward,
                inverse,
            });
            start = end;
            block *= STAGE_RATIO;
        }
        let fft_len = stages.iter().map(|s| s.forward.len()).max().unwrap();
        let scratch_len = stages
            .iter()
            .map(|s| s.forward.get_scratch_len().max(s.inverse.get_scratch_len()))
            .max()
            .unwrap();
        let stride = stages.iter().map(|s| s.stride).max().unwrap();
        Self(Arc::new(RoomPlan {
            stages,
            hop,
            length,
            direct,
            fft_len,
            scratch_len,
            stride,
        }))
    }

    /// Bytes of fixed storage in one source history (including its slot).
    pub(crate) fn stream_bytes(&self) -> usize {
        let plan = &self.0;
        let stages = plan
            .stages
            .iter()
            .map(|s| {
                size_of::<History>() + (2 * s.re.len() + 2 * s.block) * size_of::<f32>() + s.parts()
            })
            .sum::<usize>();
        let floats = plan.stages.last().unwrap().block + plan.hop + plan.fft_len + 2 * plan.stride;
        size_of::<RoomStream>()
            + stages
            + floats * size_of::<f32>()
            + (plan.fft_len / 2 + 1 + plan.scratch_len) * size_of::<Complex<f32>>()
    }

    /// Reserve independently addressable slots for all simultaneous generations.
    pub fn stream_pool(
        &self,
        slots: usize,
        required: usize,
    ) -> Result<Vec<RoomStream>, &'static str> {
        if slots < required {
            return Err("room pool cannot hold all live and retiring streams");
        }
        let mut pool = Vec::new();
        pool.try_reserve_exact(slots)
            .map_err(|_| "room pool allocation failed")?;
        for _ in 0..slots {
            pool.push(RoomStream::try_new(&self.0)?);
        }
        Ok(pool)
    }
}

/// History for one continuous input. Slots share the same immutable plan.
pub struct RoomStream {
    kernel: Arc<RoomPlan>,
    stages: Vec<History>,
    /// The current block of the longest stage; shorter blocks are its aligned tails.
    input: Vec<f32>,
    fill: usize,
    /// This hop's reflected sum.
    mix: Vec<f32>,
    work: Work,
    remaining: usize,
}

/// Input spectra of one stage, newest at `head`, and its overlap-added output: the first
/// block is due over the current block period, the second after it.
struct History {
    re: Vec<f32>,
    im: Vec<f32>,
    nonzero: Vec<bool>,
    head: usize,
    valid: usize,
    /// The block being filled has a nonzero sample.
    live: bool,
    output: Vec<f32>,
    /// `output` holds a completed block.
    pending: bool,
}

/// Transform buffers shared by the stages of one stream.
struct Work {
    time: Vec<f32>,
    spectrum: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
    acc_re: Vec<f32>,
    acc_im: Vec<f32>,
}

impl RoomStream {
    fn try_new(kernel: &Arc<RoomPlan>) -> Result<Self, &'static str> {
        fn zeroed<T: Default + Clone>(len: usize) -> Result<Vec<T>, &'static str> {
            let mut v = Vec::new();
            v.try_reserve_exact(len)
                .map_err(|_| "room history allocation failed")?;
            v.resize(len, T::default());
            Ok(v)
        }
        let mut stages = Vec::new();
        stages
            .try_reserve_exact(kernel.stages.len())
            .map_err(|_| "room history allocation failed")?;
        for s in &kernel.stages {
            stages.push(History {
                re: zeroed(s.re.len())?,
                im: zeroed(s.re.len())?,
                nonzero: zeroed(s.parts())?,
                head: 0,
                valid: 0,
                live: false,
                output: zeroed(2 * s.block)?,
                pending: false,
            });
        }
        Ok(Self {
            kernel: Arc::clone(kernel),
            stages,
            input: zeroed(kernel.stages.last().unwrap().block)?,
            fill: 0,
            mix: zeroed(kernel.hop)?,
            work: Work {
                time: zeroed(kernel.fft_len)?,
                spectrum: zeroed(kernel.fft_len / 2 + 1)?,
                scratch: zeroed(kernel.scratch_len)?,
                acc_re: zeroed(kernel.stride)?,
                acc_im: zeroed(kernel.stride)?,
            },
            remaining: 0,
        })
    }

    /// After processing a hop, no sample of the current FIR support lies beyond it.
    pub(crate) fn drained(&self) -> bool {
        self.remaining == 0
    }

    /// Reuse a retired slot for an unrelated input. Stale spectra and outputs stay
    /// masked by `valid` and `pending`, so the slot matches a fresh one bit for bit.
    pub fn reset(&mut self) {
        self.remaining = 0;
        self.fill = 0;
        for h in &mut self.stages {
            h.valid = 0;
            h.live = false;
            h.pending = false;
        }
    }

    /// Continue from another stream of the same kernel, as if this one had received its
    /// input. Copies in place; transform buffers are per-hop scratch and stay as they are.
    pub(crate) fn copy_state_from(&mut self, other: &Self) {
        assert!(Arc::ptr_eq(&self.kernel, &other.kernel));
        self.input.copy_from_slice(&other.input);
        self.fill = other.fill;
        self.mix.copy_from_slice(&other.mix);
        self.remaining = other.remaining;
        for (h, o) in self.stages.iter_mut().zip(&other.stages) {
            h.re.copy_from_slice(&o.re);
            h.im.copy_from_slice(&o.im);
            h.nonzero.copy_from_slice(&o.nonzero);
            h.head = o.head;
            h.valid = o.valid;
            h.live = o.live;
            h.output.copy_from_slice(&o.output);
            h.pending = o.pending;
        }
    }

    pub fn process(&mut self, input: &[f32], output: &mut [f32]) {
        let hop = self.kernel.hop;
        let length = self.kernel.length;
        assert_eq!(input.len(), hop);
        assert_eq!(output.len(), hop);
        // A tail and a fresh input can meet inside the same external hop.
        let mut start = 0;
        let mut end = self.remaining;
        if end < hop {
            for (i, &x) in input.iter().enumerate() {
                if x == 0. {
                    continue;
                }
                if end > start && i >= end {
                    self.render_part(start, &input[start..i], &mut output[start..i]);
                    start = i;
                }
                end = i.saturating_add(length);
                if end >= hop {
                    break;
                }
            }
        }
        self.render_part(start, &input[start..], &mut output[start..]);
    }

    /// Convolve one hop whose input is `input` at `offset` and zero elsewhere.
    fn render_part(&mut self, offset: usize, input: &[f32], output: &mut [f32]) {
        let live = input.iter().any(|&x| x != 0.);
        if !live && self.remaining == 0 {
            output.fill(0.);
            return;
        }
        let hop = self.kernel.hop;
        let block = &mut self.input[self.fill..self.fill + hop];
        block[..offset].fill(0.);
        block[offset..offset + input.len()].copy_from_slice(input);
        block[offset + input.len()..].fill(0.);
        self.convolve(live);
        let k = &self.kernel;
        for (i, (&x, y)) in input.iter().zip(output).enumerate() {
            if x != 0. {
                self.remaining = k.length;
            }
            *y = if self.remaining > 0 {
                self.remaining -= 1;
                x * k.direct + self.mix[offset + i]
            } else {
                0.
            };
        }
        if self.remaining == 0 {
            self.reset();
        }
    }

    /// Take the hop at `fill` into every stage and sum this hop's reflections into `mix`.
    fn convolve(&mut self, live: bool) {
        let level = Level::new();
        let Self {
            kernel,
            stages,
            input,
            fill,
            mix,
            work,
            ..
        } = self;
        let hop = kernel.hop;
        let end = *fill + hop;
        for (k, (stage, history)) in kernel.stages.iter().zip(stages.iter_mut()).enumerate() {
            history.live |= live;
            if k == 0 {
                history.complete(stage, &input[*fill..end], work, level);
                if history.pending {
                    mix.copy_from_slice(&history.output[..hop]);
                } else {
                    mix.fill(0.);
                }
                continue;
            }
            if history.pending {
                let at = *fill % stage.block;
                for (m, &y) in mix.iter_mut().zip(&history.output[at..at + hop]) {
                    *m += y;
                }
            }
            if end % stage.block == 0 {
                history.complete(stage, &input[end - stage.block..end], work, level);
            }
        }
        *fill = end % input.len();
    }
}

impl History {
    /// Transform a completed block and overlap-add its convolution with every partition.
    fn complete(&mut self, stage: &Stage, block: &[f32], work: &mut Work, level: Level) {
        let m = stage.forward.len();
        let slots = self.nonzero.len();
        let stride = stage.stride;
        self.nonzero[self.head] = self.live;
        if self.live {
            let time = &mut work.time[..m];
            time[..block.len()].copy_from_slice(block);
            time[block.len()..].fill(0.);
            let spectrum = &mut work.spectrum[..stage.bins];
            stage
                .forward
                .process_with_scratch(time, spectrum, &mut work.scratch)
                .unwrap();
            let row = self.head * stride..(self.head + 1) * stride;
            for ((r, i), z) in self.re[row.clone()]
                .iter_mut()
                .zip(&mut self.im[row])
                .zip(spectrum.iter())
            {
                *r = z.re;
                *i = z.im;
            }
        }
        self.live = false;
        self.valid = (self.valid + 1).min(slots);
        let acc_re = &mut work.acc_re[..stride];
        let acc_im = &mut work.acc_im[..stride];
        acc_re.fill(0.);
        acc_im.fill(0.);
        let mut any = false;
        let mut slot = self.head;
        for p in 0..self.valid {
            if self.nonzero[slot] {
                let x = slot * stride..(slot + 1) * stride;
                let h = p * stride..(p + 1) * stride;
                dispatch!(level, simd => complex_mac(
                    simd,
                    [&mut *acc_re, &mut *acc_im],
                    [&self.re[x.clone()], &self.im[x]],
                    [&stage.re[h.clone()], &stage.im[h]],
                ));
                any = true;
            }
            slot = if slot == 0 { slots - 1 } else { slot - 1 };
        }
        self.head = (self.head + 1) % slots;
        let b = stage.block;
        if any {
            let spectrum = &mut work.spectrum[..stage.bins];
            for ((z, &re), &im) in spectrum.iter_mut().zip(&*acc_re).zip(&*acc_im) {
                *z = Complex::new(re, im);
            }
            // Real inputs leave both edge bins real; drop their rounding residue.
            spectrum[0].im = 0.;
            spectrum[stage.bins - 1].im = 0.;
            let time = &mut work.time[..m];
            stage
                .inverse
                .process_with_scratch(spectrum, time, &mut work.scratch)
                .unwrap();
            let (now, later) = self.output.split_at_mut(b);
            if self.pending {
                for ((y, &tail), &t) in now.iter_mut().zip(&*later).zip(&time[..b]) {
                    *y = tail + t;
                }
            } else {
                now.copy_from_slice(&time[..b]);
            }
            later.copy_from_slice(&time[b..2 * b]);
            self.pending = true;
        } else if self.pending {
            self.output.copy_within(b.., 0);
            self.output[b..].fill(0.);
        }
    }
}

/// `acc += x * h` over split complex rows whose length is a multiple of `LANES`.
/// Without `mul_add`, every level performs the scalar operations in the same order.
#[inline(always)]
fn complex_mac<S: Simd>(simd: S, acc: [&mut [f32]; 2], x: [&[f32]; 2], h: [&[f32]; 2]) {
    let [acc_re, acc_im] = acc;
    for (((((ar, ai), xr), xi), hr), hi) in acc_re
        .as_chunks_mut::<LANES>()
        .0
        .iter_mut()
        .zip(acc_im.as_chunks_mut::<LANES>().0)
        .zip(x[0].as_chunks::<LANES>().0)
        .zip(x[1].as_chunks::<LANES>().0)
        .zip(h[0].as_chunks::<LANES>().0)
        .zip(h[1].as_chunks::<LANES>().0)
    {
        let xr = f32x8::load_array(simd, *xr);
        let xi = f32x8::load_array(simd, *xi);
        let hr = f32x8::load_array(simd, *hr);
        let hi = f32x8::load_array(simd, *hi);
        let re = f32x8::load_array(simd, *ar) + (xr * hr - xi * hi);
        let im = f32x8::load_array(simd, *ai) + (xr * hi + xi * hr);
        *ar = re.to_array();
        *ai = im.to_array();
    }
}

#[cfg(test)]
#[path = "room_tests.rs"]
mod tests;
