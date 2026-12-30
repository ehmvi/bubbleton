//! RL-Clear speech-preserving noise reduction.
//!
//! The audio path stays at the host sample rate. A mono sum of the undelayed input is
//! resampled to 48 kHz for the 22-band neural detector, whose gains are mapped onto an
//! overlap-corrected third-octave filterbank applied to the delayed stereo audio.

use std::f64::consts::{FRAC_1_SQRT_2, PI, TAU};
use std::sync::atomic::{AtomicUsize, Ordering};

pub(crate) const BANDS: usize = 22;
pub(crate) const FRAME: usize = 480;
const DETECTOR_SR: f64 = 48_000.0;
const MAX_BANDS: usize = 30;
const CMD_MIN: f64 = -96.0;
const CMD_MAX: f64 = 24.0;
const GAINS: usize = 121;
const REF_GAIN_INDEX: usize = 84;
const COEFF_STRIDE: usize = 16;
const GAIN_FLOOR: f32 = 0.01;
const OPEN_MS: f64 = 5.0;
const CLOSE_MS: f64 = 40.0;
const AMOUNT_MS: f64 = 8.0;
const SILENCE_POWER: f64 = 1e-8;
const METER_RATE: f64 = 40.0;

static NEXT_PHASE: AtomicUsize = AtomicUsize::new(0);

const CENTRES: [f64; MAX_BANDS] = [
    20., 25., 31.5, 40., 50., 63., 80., 100., 125., 160., 200., 250., 315., 400., 500., 630., 800., 1000., 1250.,
    1600., 2000., 2500., 3150., 4000., 5000., 6300., 8000., 10000., 12500., 16000.,
];

const BARK_EDGES: [f64; BANDS + 1] = [
    0.0, 200.0, 400.0, 600.0, 800.0, 1000.0, 1200.0, 1400.0, 1600.0, 2000.0, 2400.0, 2800.0, 3200.0, 4000.0, 4800.0,
    5600.0, 6800.0, 8000.0, 9600.0, 12000.0, 15600.0, 20000.0, 24000.0,
];

type Row = [f64; MAX_BANDS];

pub(crate) trait BandModel: Send {
    fn reset(&mut self);
    fn predict(&mut self, frame: &[f32; FRAME], gains_out: &mut [f32; BANDS]) -> f32;
}

impl BandModel for super::rnnoise::Rnnoise {
    fn reset(&mut self) {
        super::rnnoise::Rnnoise::reset(self);
    }

    fn predict(&mut self, frame: &[f32; FRAME], gains_out: &mut [f32; BANDS]) -> f32 {
        self.analyze_frame(frame, gains_out)
    }
}

/// Sanitizes sample rate: finite and in 8_000.0..=384_000.0, else 48_000.0.
pub fn sanitize_sr(sr: f64) -> f64 {
    if sr.is_finite() && (8_000.0..=384_000.0).contains(&sr) {
        sr
    } else {
        DETECTOR_SR
    }
}

fn host_hop(sr: f64) -> usize {
    ((sr * 0.010).ceil() as usize).max(1)
}

fn resampler_geometry(sr: f64) -> (usize, f64) {
    if sr == DETECTOR_SR {
        return (0, 0.97);
    }
    let r = DETECTOR_SR / sr;
    let fc = r.min(1.0) * 0.97;
    let w = (32.0 / fc).ceil() as usize;
    (w, fc)
}

/// Exact integer latency in host samples at sample rate `sr`.
/// At 48 kHz: 480 samples (10.0 ms).
/// At non-48 kHz: ceil(sr * 0.010) + detector_resampler_group_delay(sr).
pub fn latency_samples(sr: f64) -> usize {
    let sr = sanitize_sr(sr);
    let (w, _) = resampler_geometry(sr);
    host_hop(sr) + w
}

#[inline]
fn finite_sample(x: f32) -> f32 {
    if x.is_finite() && !x.is_subnormal() { x } else { 0.0 }
}

#[inline]
fn final_sample(x: f64) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let v = x as f32;
    if v.is_finite() && !v.is_subnormal() { v } else { 0.0 }
}

#[inline]
fn flush64(x: f64) -> f64 {
    if x.is_finite() && x.abs() >= 1e-30 { x } else { 0.0 }
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn rational_ratio(from: f64, to: f64) -> Option<(usize, usize)> {
    if from.fract() != 0.0 || to.fract() != 0.0 || from <= 0.0 || to <= 0.0 || from > 1e9 || to > 1e9 {
        return None;
    }
    let f = from as u64;
    let t = to as u64;
    let g = gcd(f, t);
    let p = usize::try_from(t / g).ok()?;
    let q = usize::try_from(f / g).ok()?;
    (p <= 512).then_some((p, q))
}

fn kernel(d: f64, w: f64, fc: f64) -> f64 {
    if d.abs() > w {
        return 0.0;
    }
    let x = PI * d / w;
    let c = x.cos();
    let win = 0.42 + 0.5 * c + 0.08 * (2.0 * c * c - 1.0);
    let u = PI * fc * d;
    let sinc = if u.abs() < 1e-9 { 1.0 } else { u.sin() / u };
    fc * win * sinc
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ResampleMode {
    Bypass,
    Rational,
    Lut,
    Direct,
}

struct Resampler {
    mode: ResampleMode,
    w: usize,
    fc: f64,
    taps: usize,
    p: usize,
    q: usize,
    ratio: f64,
    hist: Vec<f64>,
    poly: Vec<f64>,
    lut_diff: Vec<f64>,
    host_pos: usize,
    base: usize,
    phase: usize,
    out_m: u64,
    active: bool,
    bypass_sample: f64,
    bypass_ready: bool,
}

impl Resampler {
    fn new() -> Self {
        Self {
            mode: ResampleMode::Bypass,
            w: 0,
            fc: 0.97,
            taps: 1,
            p: 1,
            q: 1,
            ratio: 1.0,
            hist: vec![0.0],
            poly: Vec::new(),
            lut_diff: Vec::new(),
            host_pos: 0,
            base: 0,
            phase: 0,
            out_m: 0,
            active: false,
            bypass_sample: 0.0,
            bypass_ready: false,
        }
    }

    fn prepare(&mut self, sr: f64) {
        let (w, fc) = resampler_geometry(sr);
        self.w = w;
        self.fc = fc;
        self.taps = 2 * w + 1;
        self.ratio = sr / DETECTOR_SR;
        self.poly.clear();
        self.lut_diff.clear();
        if w == 0 {
            self.mode = ResampleMode::Bypass;
            self.hist = vec![0.0];
        } else if let Some((p, q)) = rational_ratio(sr, DETECTOR_SR) {
            self.mode = ResampleMode::Rational;
            self.p = p;
            self.q = q;
            let wf = w as f64;
            let taps = self.taps;
            self.hist = vec![0.0; taps];
            self.poly = vec![0.0; p * taps];
            for ph in 0..p {
                let frac = ph as f64 / p as f64;
                let row = &mut self.poly[ph * taps..(ph + 1) * taps];
                for (j, slot) in row.iter_mut().enumerate() {
                    let d = wf + frac - j as f64;
                    *slot = kernel(d, wf, fc);
                }
            }
        } else if w <= 512 {
            const PHASES: usize = 1024;
            self.mode = ResampleMode::Lut;
            let wf = w as f64;
            let taps = self.taps;
            self.hist = vec![0.0; taps];
            let mut rows = vec![0.0f64; (PHASES + 1) * taps];
            for ph in 0..=PHASES {
                let frac = ph as f64 / PHASES as f64;
                let row = &mut rows[ph * taps..(ph + 1) * taps];
                for (j, slot) in row.iter_mut().enumerate() {
                    let d = wf + frac - j as f64;
                    *slot = kernel(d, wf, fc);
                }
            }
            let mut diff = vec![0.0f64; PHASES * taps];
            for ph in 0..PHASES {
                let (lo, hi) = rows.split_at((ph + 1) * taps);
                let next = &hi[..taps];
                let prev = &lo[ph * taps..(ph + 1) * taps];
                let out = &mut diff[ph * taps..(ph + 1) * taps];
                for j in 0..taps {
                    out[j] = next[j] - prev[j];
                }
            }
            self.poly = rows;
            self.lut_diff = diff;
        } else {
            self.mode = ResampleMode::Direct;
            self.hist = vec![0.0; self.taps];
        }
        self.reset();
    }

    fn reset(&mut self) {
        self.hist.fill(0.0);
        self.host_pos = 0;
        self.base = 0;
        self.phase = 0;
        self.out_m = 0;
        self.active = false;
        self.bypass_sample = 0.0;
        self.bypass_ready = false;
    }

    fn start_host(&mut self, x: f64) {
        let x = flush64(x);
        if self.mode == ResampleMode::Bypass {
            self.bypass_sample = x;
            self.bypass_ready = true;
            return;
        }
        let len = self.hist.len();
        let pos = self.host_pos % len;
        self.hist[pos] = x;
        self.active = true;
    }

    fn current_base(&self) -> usize {
        match self.mode {
            ResampleMode::Rational => self.base,
            _ => (self.out_m as f64 * self.ratio).floor() as usize,
        }
    }

    fn advance(&mut self) {
        match self.mode {
            ResampleMode::Rational => {
                self.base += self.q / self.p;
                self.phase += self.q % self.p;
                if self.phase >= self.p {
                    self.phase -= self.p;
                    self.base += 1;
                }
            }
            _ => self.out_m += 1,
        }
    }

    fn variant_sample(&self, frac: f64) -> f64 {
        let len = self.hist.len();
        let wr = self.host_pos % len;
        let mut pos = (wr + 1) % len;
        let taps = self.taps;
        let mut acc = 0.0f64;
        match self.mode {
            ResampleMode::Rational => {
                let row = &self.poly[self.phase * taps..(self.phase + 1) * taps];
                for &coeff in row {
                    acc += coeff * self.hist[pos];
                    pos += 1;
                    if pos == len {
                        pos = 0;
                    }
                }
            }
            ResampleMode::Lut => {
                const PHASES: usize = 1024;
                let scaled = frac * PHASES as f64;
                let ph = (scaled as usize).min(PHASES - 1);
                let alpha = scaled - ph as f64;
                let lo = &self.poly[ph * taps..(ph + 1) * taps];
                let diff = &self.lut_diff[ph * taps..(ph + 1) * taps];
                for j in 0..taps {
                    let coeff = lo[j] + alpha * diff[j];
                    acc += coeff * self.hist[pos];
                    pos += 1;
                    if pos == len {
                        pos = 0;
                    }
                }
            }
            ResampleMode::Direct => {
                let wf = self.w as f64;
                let fc = self.fc;
                let mut d = wf + frac;
                let (mut sa, mut ca) = (PI * d / wf).sin_cos();
                let da = -PI / wf;
                let (dsa, dca) = da.sin_cos();
                let mut u = PI * fc * d;
                let du = -PI * fc;
                let (mut su, mut cu) = u.sin_cos();
                let (dsu, dcu) = du.sin_cos();
                for _ in 0..taps {
                    if d.abs() <= wf {
                        let win = 0.42 + 0.5 * ca + 0.08 * (2.0 * ca * ca - 1.0);
                        let sinc = if u.abs() < 1e-9 { 1.0 } else { su / u };
                        acc += fc * win * sinc * self.hist[pos];
                    }
                    let nca = ca * dca - sa * dsa;
                    let nsa = sa * dca + ca * dsa;
                    ca = nca;
                    sa = nsa;
                    let ncu = cu * dcu - su * dsu;
                    let nsu = su * dcu + cu * dsu;
                    cu = ncu;
                    su = nsu;
                    u += du;
                    d -= 1.0;
                    pos += 1;
                    if pos == len {
                        pos = 0;
                    }
                }
            }
            ResampleMode::Bypass => {}
        }
        flush64(acc)
    }

    fn next_output(&mut self) -> Option<f64> {
        if self.mode == ResampleMode::Bypass {
            if self.bypass_ready {
                self.bypass_ready = false;
                return Some(self.bypass_sample);
            }
            return None;
        }
        loop {
            if !self.active {
                return None;
            }
            let base = self.current_base();
            if base > self.host_pos {
                self.active = false;
                self.host_pos += 1;
                return None;
            }
            if base < self.host_pos {
                self.advance();
                continue;
            }
            let frac = match self.mode {
                ResampleMode::Rational => self.phase as f64 / self.p as f64,
                _ => {
                    let t = self.out_m as f64 * self.ratio;
                    t - base as f64
                }
            };
            let y = self.variant_sample(frac);
            self.advance();
            return Some(y);
        }
    }
}

#[derive(Clone, Copy, Default)]
struct State {
    z1: f64,
    z2: f64,
}

#[derive(Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl Default for Biquad {
    fn default() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
        }
    }
}

impl Biquad {
    fn new(b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) -> Self {
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
        }
    }

    #[inline]
    fn run(&self, x: f64, s: &mut State) -> f64 {
        if !x.is_finite() {
            *s = State::default();
            return 0.0;
        }
        let y = self.b0 * x + s.z1;
        s.z1 = self.b1 * x - self.a1 * y + s.z2;
        s.z2 = self.b2 * x - self.a2 * y;
        if !y.is_finite() || !s.z1.is_finite() || !s.z2.is_finite() {
            *s = State::default();
            return 0.0;
        }
        if s.z1.abs() < 1e-30 {
            s.z1 = 0.0;
        }
        if s.z2.abs() < 1e-30 {
            s.z2 = 0.0;
        }
        flush64(y)
    }

    fn power(&self, omega: f64) -> f64 {
        let (sin, cos) = omega.sin_cos();
        let norm = |x: f64, y: f64, z: f64| ((x + z) * cos + y).powi(2) + ((x - z) * sin).powi(2);
        norm(self.b0, self.b1, self.b2) / norm(1.0, self.a1, self.a2)
    }
}

#[derive(Clone, Copy)]
enum Shape {
    Low,
    Mid,
    High,
}

#[derive(Clone, Copy)]
struct Design {
    shape: Shape,
    sin: f64,
    cos: f64,
}

impl Design {
    fn new(shape: Shape, freq: f64, sr: f64) -> Self {
        let (sin, cos) = (TAU * freq / sr).sin_cos();
        Self { shape, sin, cos }
    }

    fn band(i: usize, n: usize, sr: f64) -> Self {
        if i == 0 {
            Self::new(Shape::Low, 22.4, sr)
        } else if i + 1 == n {
            Self::new(Shape::High, CENTRES[i] / 1.12, sr)
        } else {
            Self::new(Shape::Mid, CENTRES[i], sr)
        }
    }

    fn eq(&self, db: f64) -> Biquad {
        let a = 10f64.powf(db / 40.0);
        let c = self.cos;
        if matches!(self.shape, Shape::Mid) {
            let alpha = self.sin / 6.0;
            return Biquad::new(
                1.0 + alpha * a,
                -2.0 * c,
                1.0 - alpha * a,
                1.0 + alpha / a,
                -2.0 * c,
                1.0 - alpha / a,
            );
        }
        let sign = if matches!(self.shape, Shape::Low) { -1.0 } else { 1.0 };
        let p = a + 1.0;
        let q = a - 1.0;
        let beta = 2.0 * a.sqrt() * self.sin * FRAC_1_SQRT_2;
        let b = p + sign * q * c;
        let d = p - sign * q * c;
        Biquad::new(
            a * (b + beta),
            -2.0 * a * (sign * q + p * c),
            a * (b - beta),
            d + beta,
            2.0 * (sign * q - p * c),
            d - beta,
        )
    }
}

fn overlap_weights(n: usize) -> Vec<[f64; BANDS]> {
    let mut rows = Vec::with_capacity(n);
    for &centre in &CENTRES[..n] {
        let lo_c = centre * 2f64.powf(-1.0 / 6.0);
        let hi_c = centre * 2f64.powf(1.0 / 6.0);
        let mut row = [0.0f64; BANDS];
        let mut sum = 0.0;
        for i in 0..BANDS {
            let lo = lo_c.max(BARK_EDGES[i]);
            let hi = hi_c.min(BARK_EDGES[i + 1]);
            let area = if hi > lo { (hi / lo).ln() } else { 0.0 };
            row[i] = area;
            sum += area;
        }
        if sum > 0.0 {
            for v in &mut row {
                *v /= sum;
            }
        }
        rows.push(row);
    }
    rows
}

/// Stereo noise reduction engine.
pub struct Clear {
    sr: f64,
    hop: usize,
    delay_len: usize,
    delay_l: Vec<f32>,
    delay_r: Vec<f32>,
    delay_write: usize,
    host_index: usize,
    phase: usize,
    model: Box<dyn BandModel>,
    resampler: Resampler,
    det_origin_host: usize,
    frame_buf: [f32; FRAME],
    frame_count: usize,
    frame_number: u64,
    nb: usize,
    designs: Vec<Design>,
    biquads: [Biquad; MAX_BANDS],
    states: [[State; MAX_BANDS]; 2],
    responses: Vec<Row>,
    inverse: [Row; MAX_BANDS],
    weights: Vec<[f64; BANDS]>,
    cmd_start: Row,
    cmd_target: Row,
    cmd_solved: Row,
    ramp_pos: usize,
    ramp_active: bool,
    pending_due: usize,
    pending_cmd: Row,
    pending_valid: bool,
    smooth22: [f64; BANDS],
    smoothed_amount: f64,
    amount_coef: f64,
    bypassed: bool,
    meter_db: f64,
    meter_target: f64,
    meter_step: f64,
    meter_dry: f64,
    meter_out: f64,
    meter_count: usize,
    meter_silent: usize,
}

impl Clear {
    /// Creates a new RL-Clear DSP engine using the built-in RNNoise model and
    /// registering a staggered multi-mic detector frame phase (0, 120, 240, 360 mod 480).
    pub fn new(sr: f64) -> Self {
        Self::with_model(sr, Box::new(super::rnnoise::Rnnoise::new()))
    }

    /// Creates a new engine with an injected model (for deterministic unit tests).
    pub(crate) fn with_model(sr: f64, model: Box<dyn BandModel>) -> Self {
        let phase = (NEXT_PHASE.fetch_add(1, Ordering::Relaxed) % 4) * 120;
        Self::build(sr, model, phase)
    }

    fn build(sr: f64, model: Box<dyn BandModel>, phase: usize) -> Self {
        let mut clear = Self {
            sr: DETECTOR_SR,
            hop: 480,
            delay_len: 480,
            delay_l: vec![0.0; 480],
            delay_r: vec![0.0; 480],
            delay_write: 0,
            host_index: 0,
            phase,
            model,
            resampler: Resampler::new(),
            det_origin_host: 0,
            frame_buf: [0.0; FRAME],
            frame_count: phase,
            frame_number: 0,
            nb: 0,
            designs: Vec::new(),
            biquads: [Biquad::default(); MAX_BANDS],
            states: [[State::default(); MAX_BANDS]; 2],
            responses: Vec::new(),
            inverse: [[0.0; MAX_BANDS]; MAX_BANDS],
            weights: Vec::new(),
            cmd_start: [0.0; MAX_BANDS],
            cmd_target: [0.0; MAX_BANDS],
            cmd_solved: [0.0; MAX_BANDS],
            ramp_pos: 0,
            ramp_active: false,
            pending_due: 0,
            pending_cmd: [0.0; MAX_BANDS],
            pending_valid: false,
            smooth22: [0.0; BANDS],
            smoothed_amount: 0.0,
            amount_coef: 0.0,
            bypassed: true,
            meter_db: 0.0,
            meter_target: 0.0,
            meter_step: 0.0,
            meter_dry: 0.0,
            meter_out: 0.0,
            meter_count: 0,
            meter_silent: 0,
        };
        clear.prepare(sr, 480);
        clear
    }

    /// Pre-allocates all tables/rings for `(sr, max_block)`. Preserves stagger phase; resets audio, model, and meter.
    pub fn prepare(&mut self, sr: f64, _max_block: usize) {
        let sr = sanitize_sr(sr);
        self.sr = sr;
        self.hop = host_hop(sr);
        self.delay_len = latency_samples(sr);
        self.delay_l = vec![0.0; self.delay_len];
        self.delay_r = vec![0.0; self.delay_len];
        self.delay_write = 0;
        self.host_index = 0;
        self.resampler.prepare(sr);
        self.amount_coef = 1.0 - (-1.0 / (sr * (AMOUNT_MS / 1000.0))).exp();
        self.meter_step = METER_RATE / sr;
        self.nb = CENTRES.partition_point(|&f| f < 0.42 * sr);
        self.designs.clear();
        for i in 0..self.nb {
            self.designs.push(Design::band(i, self.nb, sr));
        }
        self.build_correction(sr);
        self.weights = overlap_weights(self.nb);
        self.biquads = [Biquad::default(); MAX_BANDS];
        self.states = [[State::default(); MAX_BANDS]; 2];
        self.cmd_start = [0.0; MAX_BANDS];
        self.cmd_target = [0.0; MAX_BANDS];
        self.cmd_solved = [0.0; MAX_BANDS];
        self.ramp_pos = 0;
        self.ramp_active = false;
        self.pending_due = 0;
        self.pending_cmd = [0.0; MAX_BANDS];
        self.pending_valid = false;
        self.smooth22 = [0.0; BANDS];
        self.smoothed_amount = 0.0;
        self.bypassed = true;
        self.meter_db = 0.0;
        self.meter_target = 0.0;
        self.meter_dry = 0.0;
        self.meter_out = 0.0;
        self.meter_count = 0;
        self.meter_silent = 0;
        self.frame_buf = [0.0; FRAME];
        self.frame_count = self.phase;
        self.frame_number = 0;
        self.det_origin_host = 0;
        self.model.reset();
    }

    fn build_correction(&mut self, sr: f64) {
        let n = self.nb;
        self.responses.clear();
        self.responses.reserve(n * GAINS);
        let mut matrix = [[0.0f64; MAX_BANDS]; MAX_BANDS];
        let mut inverse = [[0.0f64; MAX_BANDS]; MAX_BANDS];
        for (i, row) in inverse.iter_mut().enumerate().take(n) {
            row[i] = 1.0;
        }
        let mut responses = Vec::with_capacity(n * GAINS);
        for (j, &design) in self.designs.iter().take(n).enumerate() {
            for k in 0..GAINS {
                let eq = design.eq(CMD_MIN + k as f64);
                let mut row = [0.0f64; MAX_BANDS];
                for (i, slot) in row.iter_mut().enumerate().take(n) {
                    *slot = 10.0 * eq.power(TAU * CENTRES[i] / sr).log10();
                    if k == REF_GAIN_INDEX {
                        matrix[i][j] = *slot / -12.0;
                    }
                }
                responses.push(row);
            }
        }
        for i in 0..n {
            let mut pivot_row = i;
            let mut best = matrix[i][i].abs();
            for (r, row) in matrix.iter().enumerate().take(n).skip(i + 1) {
                let v = row[i].abs();
                if v > best {
                    best = v;
                    pivot_row = r;
                }
            }
            if pivot_row != i {
                matrix.swap(i, pivot_row);
                inverse.swap(i, pivot_row);
            }
            let pivot = if matrix[i][i].abs() < 1e-12 {
                1e-12
            } else {
                matrix[i][i]
            };
            {
                let (mrow, irow) = (&mut matrix[i], &mut inverse[i]);
                for (a, b) in mrow.iter_mut().zip(irow.iter_mut()).take(n) {
                    *a /= pivot;
                    *b /= pivot;
                }
            }
            let pivot_row_values = matrix[i];
            let pivot_inv_values = inverse[i];
            for (k, row) in matrix.iter_mut().enumerate().take(n) {
                if k == i {
                    continue;
                }
                let factor = row[i];
                if factor == 0.0 {
                    continue;
                }
                let inv_row = &mut inverse[k];
                for (((a, b), m), p) in row
                    .iter_mut()
                    .take(n)
                    .zip(inv_row.iter_mut())
                    .zip(pivot_row_values.iter())
                    .zip(pivot_inv_values.iter())
                {
                    *a -= factor * m;
                    *b -= factor * p;
                }
            }
        }
        self.responses = responses;
        self.inverse = inverse;
    }

    fn solve_commands(&mut self, target: &Row, out: &mut Row) {
        let n = self.nb;
        *out = [0.0; MAX_BANDS];
        if n == 0 {
            self.cmd_solved = [0.0; MAX_BANDS];
            return;
        }
        if target[..n].iter().all(|&v| v == 0.0) {
            self.cmd_solved = [0.0; MAX_BANDS];
            return;
        }
        let mut cmd = self.cmd_solved;
        for _ in 0..6 {
            let mut err = [0.0f64; MAX_BANDS];
            err[..n].copy_from_slice(&target[..n]);
            for (j, &cmd_j) in cmd.iter().enumerate().take(n) {
                let u = (cmd_j - CMD_MIN).clamp(0.0, GAINS as f64 - 1.001);
                let k = u as usize;
                let frac = u - k as f64;
                let base = j * GAINS;
                let lo = self.responses[base + k];
                let hi = self.responses[base + k + 1];
                for (c, e) in err[..n].iter_mut().enumerate() {
                    *e -= lo[c] + frac * (hi[c] - lo[c]);
                }
            }
            if err[..n].iter().all(|e| e.abs() < 0.05) {
                break;
            }
            for (j, slot) in cmd.iter_mut().enumerate().take(n) {
                let mut delta = 0.0;
                let inv = self.inverse[j];
                for (c, &e) in err[..n].iter().enumerate() {
                    delta += inv[c] * e;
                }
                *slot = (*slot + delta).clamp(CMD_MIN, CMD_MAX);
            }
        }
        self.cmd_solved = cmd;
        out[..n].copy_from_slice(&cmd[..n]);
    }

    fn update_biquads(&mut self, t: f64) {
        for (j, slot) in self.biquads.iter_mut().enumerate().take(self.nb) {
            let cmd = self.cmd_start[j] + (self.cmd_target[j] - self.cmd_start[j]) * t;
            *slot = self.designs[j].eq(cmd);
        }
    }

    fn update_controls(&mut self, n: usize) {
        let mut started = false;
        if self.pending_valid && n >= self.pending_due {
            self.pending_valid = false;
            let target = self.pending_cmd;
            self.pending_cmd = [0.0; MAX_BANDS];
            let t = if self.ramp_active {
                self.ramp_pos as f64 / self.hop as f64
            } else {
                1.0
            };
            let mut start = [0.0; MAX_BANDS];
            for (j, slot) in start.iter_mut().enumerate().take(self.nb) {
                *slot = self.cmd_start[j] + (self.cmd_target[j] - self.cmd_start[j]) * t;
            }
            let same = (0..self.nb).all(|j| (start[j] - target[j]).abs() < 1e-12);
            self.cmd_start = start;
            self.cmd_target = target;
            self.ramp_pos = 0;
            started = true;
            if same || self.hop == 0 {
                self.ramp_active = false;
                self.cmd_start = target;
                self.update_biquads(1.0);
            } else {
                self.ramp_active = true;
                self.update_biquads(0.0);
            }
        }
        if self.ramp_active && !started {
            if self.ramp_pos < self.hop {
                self.ramp_pos += 1;
                let k = self.ramp_pos;
                if k >= self.hop {
                    self.update_biquads(1.0);
                    self.cmd_start = self.cmd_target;
                    self.ramp_pos = self.hop;
                    self.ramp_active = false;
                } else if k.is_multiple_of(COEFF_STRIDE) {
                    self.update_biquads(k as f64 / self.hop as f64);
                }
            } else {
                self.ramp_active = false;
            }
        }
    }

    fn ensure_zero_ramp(&mut self, n: usize) {
        let n_b = self.nb;
        let target_zero = self.cmd_target[..n_b].iter().all(|&v| v == 0.0);
        let pending_zero = self.pending_cmd[..n_b].iter().all(|&v| v == 0.0);
        if self.ramp_active && target_zero {
            if self.pending_valid && !pending_zero {
                self.pending_valid = false;
            }
            return;
        }
        if self.pending_valid {
            if !pending_zero {
                self.pending_cmd = [0.0; MAX_BANDS];
            }
            self.pending_due = n;
            return;
        }
        let already_zero = !self.ramp_active && target_zero && self.cmd_start[..n_b].iter().all(|&v| v == 0.0);
        if !already_zero {
            self.pending_cmd = [0.0; MAX_BANDS];
            self.pending_due = n;
            self.pending_valid = true;
        }
    }

    fn settled_zero(&self) -> bool {
        !self.ramp_active && !self.pending_valid && self.cmd_target[..self.nb].iter().all(|&v| v == 0.0)
    }

    fn enter_active(&mut self, host_n: usize) {
        self.bypassed = false;
        self.model.reset();
        self.resampler.reset();
        self.det_origin_host = host_n;
        self.frame_buf = [0.0; FRAME];
        self.frame_count = self.phase;
        self.frame_number = 0;
        self.smooth22 = [0.0; BANDS];
        self.cmd_start = [0.0; MAX_BANDS];
        self.cmd_target = [0.0; MAX_BANDS];
        self.cmd_solved = [0.0; MAX_BANDS];
        self.ramp_pos = 0;
        self.ramp_active = false;
        self.pending_valid = false;
        self.pending_cmd = [0.0; MAX_BANDS];
        self.biquads = [Biquad::default(); MAX_BANDS];
        self.states = [[State::default(); MAX_BANDS]; 2];
        self.meter_target = 0.0;
        self.meter_dry = 0.0;
        self.meter_out = 0.0;
        self.meter_count = 0;
        self.meter_silent = 0;
    }

    fn enter_bypass(&mut self) {
        self.bypassed = true;
        self.biquads = [Biquad::default(); MAX_BANDS];
        self.states = [[State::default(); MAX_BANDS]; 2];
        self.cmd_start = [0.0; MAX_BANDS];
        self.cmd_target = [0.0; MAX_BANDS];
        self.cmd_solved = [0.0; MAX_BANDS];
        self.ramp_pos = 0;
        self.ramp_active = false;
        self.pending_valid = false;
        self.pending_cmd = [0.0; MAX_BANDS];
        self.smooth22 = [0.0; BANDS];
        self.meter_target = 0.0;
        self.meter_dry = 0.0;
        self.meter_out = 0.0;
        self.meter_count = 0;
        self.model.reset();
        self.resampler.reset();
        self.frame_buf = [0.0; FRAME];
        self.frame_count = self.phase;
        self.frame_number = 0;
    }

    fn detector_feed(&mut self, mono: f64, host_n: usize) {
        self.resampler.start_host(mono);
        while let Some(y) = self.resampler.next_output() {
            let sample = if y.is_finite() { finite_sample(y as f32) } else { 0.0 };
            if self.frame_count < FRAME {
                self.frame_buf[self.frame_count] = sample;
                self.frame_count += 1;
            }
            if self.frame_count == FRAME {
                self.frame_count = 0;
                let start_det = self.frame_number as f64 * FRAME as f64 - self.phase as f64;
                self.frame_number = self.frame_number.wrapping_add(1);
                self.on_frame(start_det, host_n);
            }
        }
    }

    fn on_frame(&mut self, start_det: f64, host_n: usize) {
        let mut power = 0.0f64;
        for &v in &self.frame_buf {
            let x = f64::from(v);
            power += x * x;
        }
        power /= FRAME as f64;
        let silent = !power.is_finite() || power < SILENCE_POWER;
        let mut gains = [1.0f32; BANDS];
        if silent {
            let zero = [0.0f32; FRAME];
            let _ = self.model.predict(&zero, &mut gains);
        } else {
            let _ = self.model.predict(&self.frame_buf, &mut gains);
        }
        let frame_secs = FRAME as f64 / DETECTOR_SR;
        let open_coef = 1.0 - (-frame_secs / (OPEN_MS / 1000.0)).exp();
        let close_coef = 1.0 - (-frame_secs / (CLOSE_MS / 1000.0)).exp();
        if silent {
            self.smooth22 = [0.0; BANDS];
        } else {
            for (&gain, cur) in gains.iter().zip(self.smooth22.iter_mut()) {
                let mut g = gain;
                if !g.is_finite() {
                    g = 1.0;
                }
                let g = f64::from(g.clamp(GAIN_FLOOR, 1.0));
                let target_db = (20.0 * g.log10()).clamp(-40.0, 0.0);
                let coef = if target_db > *cur { open_coef } else { close_coef };
                *cur += (target_db - *cur) * coef;
            }
        }
        let a = self.smoothed_amount;
        let mut eff22 = [0.0f64; BANDS];
        for (dst, &src) in eff22.iter_mut().zip(self.smooth22.iter()) {
            *dst = a * src;
        }
        let mut target30 = [0.0f64; MAX_BANDS];
        for (slot, w) in target30.iter_mut().zip(self.weights.iter()) {
            let mut sum = 0.0;
            for (&wi, &ei) in w.iter().zip(eff22.iter()) {
                sum += wi * ei;
            }
            *slot = sum.min(0.0);
        }
        let mut solved = [0.0; MAX_BANDS];
        self.solve_commands(&target30, &mut solved);
        let solved_zero = solved[..self.nb].iter().all(|&v| v == 0.0);
        let target_zero = self.cmd_target[..self.nb].iter().all(|&v| v == 0.0);
        let pending_ok = !self.pending_valid || self.pending_cmd[..self.nb].iter().all(|&v| v == 0.0);
        if solved_zero && !self.ramp_active && target_zero && pending_ok {
            self.pending_valid = false;
            return;
        }
        let due_f = self.det_origin_host as f64 + (start_det * (self.sr / DETECTOR_SR)).ceil() + self.hop as f64;
        let due = (due_f.max(0.0) as usize).max(host_n + 1);
        self.pending_cmd = solved;
        self.pending_due = due;
        self.pending_valid = true;
    }

    fn filter(&mut self, l: f32, r: f32) -> (f32, f32) {
        let mut yl = f64::from(l);
        let mut yr = f64::from(r);
        for j in 0..self.nb {
            let bq = self.biquads[j];
            yl = bq.run(yl, &mut self.states[0][j]);
            yr = bq.run(yr, &mut self.states[1][j]);
        }
        (final_sample(yl), final_sample(yr))
    }

    fn update_meter(&mut self, dl: f32, dr: f32, yl: f32, yr: f32) {
        let dry = f64::from(dl) * f64::from(dl) + f64::from(dr) * f64::from(dr);
        let out = f64::from(yl) * f64::from(yl) + f64::from(yr) * f64::from(yr);
        self.meter_dry += dry;
        self.meter_out += out;
        self.meter_count += 1;
        if self.meter_count >= self.hop {
            let dry_avg = self.meter_dry / self.meter_count as f64;
            let out_avg = self.meter_out / self.meter_count as f64;
            self.meter_target = if dry_avg >= SILENCE_POWER && dry_avg.is_finite() && out_avg.is_finite() {
                let ratio = (out_avg / dry_avg).clamp(1e-4, 1.0);
                (10.0 * ratio.log10()).clamp(-40.0, 0.0)
            } else {
                0.0
            };
            self.meter_dry = 0.0;
            self.meter_out = 0.0;
            self.meter_count = 0;
        }
    }

    fn slew_meter(&mut self) {
        if self.meter_silent >= self.sr as usize {
            self.meter_target = 0.0;
            self.meter_db = 0.0;
        }
        let target = self.meter_target;
        if target < self.meter_db {
            self.meter_db = target;
        } else {
            self.meter_db = (self.meter_db + self.meter_step).min(target);
        }
        if target >= 0.0 && self.meter_db >= 0.0 {
            self.meter_db = 0.0;
        }
        self.meter_db = self.meter_db.clamp(-40.0, 0.0);
        if self.meter_db > -1e-9 {
            self.meter_db = 0.0;
        }
    }

    /// Processes stereo audio in place. `amount` is in 0.0..=100.0 (%).
    /// Zero heap allocations, zero blocking, zero I/O, no panics.
    /// Returns effective applied reduction in dB (-40.0..=0.0).
    pub fn process(&mut self, l: &mut [f32], r: &mut [f32], amount: f32) -> f32 {
        let target_a = if amount.is_finite() {
            (f64::from(amount) / 100.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        for (i, left) in l.iter_mut().enumerate() {
            let n = self.host_index;
            let cur_a = self.smoothed_amount;
            let next_a = if target_a == 0.0 && cur_a < 1e-4 {
                0.0
            } else {
                let v = cur_a + (target_a - cur_a) * self.amount_coef;
                if target_a == 0.0 && v < 1e-4 {
                    0.0
                } else {
                    v.clamp(0.0, 1.0)
                }
            };
            self.smoothed_amount = next_a;
            let want_active = next_a > 0.0 && self.nb > 0;
            if self.bypassed && want_active {
                self.enter_active(n);
            }
            let xl_in = finite_sample(*left);
            let xr_raw = r.get(i).copied().unwrap_or(xl_in);
            let xr_in = finite_sample(xr_raw);
            let in_energy = f64::from(xl_in) * f64::from(xl_in) + f64::from(xr_in) * f64::from(xr_in);
            if in_energy <= 2.0 * SILENCE_POWER {
                self.meter_silent = self.meter_silent.saturating_add(1);
            } else {
                self.meter_silent = 0;
            }
            let idx = self.delay_write;
            let dl = self.delay_l[idx];
            let dr = self.delay_r[idx];
            self.delay_l[idx] = xl_in;
            self.delay_r[idx] = xr_in;
            self.delay_write = if idx + 1 == self.delay_len { 0 } else { idx + 1 };
            if self.bypassed {
                *left = dl;
                if let Some(slot) = r.get_mut(i) {
                    *slot = dr;
                }
                self.meter_target = 0.0;
                self.meter_dry = 0.0;
                self.meter_out = 0.0;
                self.meter_count = 0;
                self.slew_meter();
                self.host_index += 1;
                continue;
            }
            let mono = (f64::from(xl_in) + f64::from(xr_in)) * 0.5;
            if want_active {
                self.detector_feed(mono, n);
            } else {
                self.smooth22 = [0.0; BANDS];
                self.meter_target = 0.0;
                self.ensure_zero_ramp(n);
            }
            self.update_controls(n);
            if self.settled_zero() {
                self.states = [[State::default(); MAX_BANDS]; 2];
                if !want_active {
                    self.enter_bypass();
                }
                *left = dl;
                if let Some(slot) = r.get_mut(i) {
                    *slot = dr;
                }
                self.update_meter(dl, dr, dl, dr);
                self.slew_meter();
                self.host_index += 1;
                continue;
            }
            let (yl, yr) = self.filter(dl, dr);
            *left = yl;
            if let Some(slot) = r.get_mut(i) {
                *slot = yr;
            }
            self.update_meter(dl, dr, yl, yr);
            self.slew_meter();
            self.host_index += 1;
        }
        self.removing()
    }

    /// Latest effective reduction in dB (-40.0..=0.0).
    pub fn removing(&self) -> f32 {
        if self.meter_db.is_finite() {
            self.meter_db as f32
        } else {
            0.0
        }
    }

    /// Staggered detector frame phase offset (0, 120, 240, or 360).
    pub fn phase(&self) -> usize {
        self.phase
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: f64 = 48_000.0;

    struct UnityModel;

    impl BandModel for UnityModel {
        fn reset(&mut self) {}

        fn predict(&mut self, _frame: &[f32; FRAME], gains_out: &mut [f32; BANDS]) -> f32 {
            gains_out.fill(1.0);
            0.0
        }
    }

    struct FixedModel(f32);

    impl BandModel for FixedModel {
        fn reset(&mut self) {}

        fn predict(&mut self, _frame: &[f32; FRAME], gains_out: &mut [f32; BANDS]) -> f32 {
            gains_out.fill(self.0);
            0.0
        }
    }

    struct BadGainModel;

    impl BandModel for BadGainModel {
        fn reset(&mut self) {}

        fn predict(&mut self, _frame: &[f32; FRAME], gains_out: &mut [f32; BANDS]) -> f32 {
            for (i, g) in gains_out.iter_mut().enumerate() {
                *g = match i % 4 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    _ => 1.0,
                };
            }
            0.0
        }
    }

    fn deterministic_noise(n: usize, amp: f32) -> Vec<f32> {
        let mut seed = 1234u32;
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                amp * ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5)
            })
            .collect()
    }

    fn achieved_response(clear: &Clear, centre: usize, cmd: &Row) -> f64 {
        let mut sum = 0.0;
        for (j, &value) in cmd.iter().enumerate().take(clear.nb) {
            let u = (value - CMD_MIN).clamp(0.0, GAINS as f64 - 1.001);
            let k = u as usize;
            let frac = u - k as f64;
            let base = j * GAINS;
            let lo = clear.responses[base + k][centre];
            let hi = clear.responses[base + k + 1][centre];
            sum += lo + frac * (hi - lo);
        }
        sum
    }

    #[test]
    fn overlap_weights_are_normalized_and_match_bark_splits() {
        let clear = Clear::build(SR, Box::new(UnityModel), 0);
        assert_eq!(clear.nb, 30);
        for (c, row) in clear.weights.iter().enumerate() {
            let sum: f64 = row.iter().sum();
            assert!((sum - 1.0).abs() < 1e-12, "centre {c} sum {sum}");
            assert!(row.iter().all(|&v| v >= 0.0));
        }
        for c in 0..10 {
            assert!((clear.weights[c][0] - 1.0).abs() < 1e-12);
        }
        for (idx, low, high) in [
            (10usize, 0usize, 1usize),
            (13, 1, 2),
            (16, 3, 4),
            (17, 4, 5),
            (19, 7, 8),
            (20, 8, 9),
            (23, 12, 13),
            (26, 16, 17),
        ] {
            assert!((clear.weights[idx][low] - 0.5).abs() < 1e-9, "centre {idx}");
            assert!((clear.weights[idx][high] - 0.5).abs() < 1e-9, "centre {idx}");
        }
        let w = &clear.weights[29];
        assert!((w[19] - 0.390422).abs() < 1e-5, "{}", w[19]);
        assert!((w[20] - 0.609578).abs() < 1e-5, "{}", w[20]);
    }

    #[test]
    fn overlap_correction_matches_isolated_band_cut_without_double_cutting() {
        let mut clear = Clear::build(SR, Box::new(UnityModel), 0);
        let mut target = [0.0f64; MAX_BANDS];
        target[17] = -20.0;
        let mut out = [0.0f64; MAX_BANDS];
        clear.solve_commands(&target, &mut out);
        clear.solve_commands(&target, &mut out);
        assert!(out[17] < -20.0, "band command {}", out[17]);
        assert!(out[16] > 1.0, "neighbour compensation {}", out[16]);
        assert!(out[18] > 1.0, "neighbour compensation {}", out[18]);
        for (c, cmd) in out.iter().enumerate().take(clear.nb) {
            assert!((*cmd).is_finite());
            assert!((CMD_MIN..=CMD_MAX).contains(cmd));
            let achieved = achieved_response(&clear, c, &out);
            let expected = if c == 17 { -20.0 } else { 0.0 };
            assert!(
                (achieved - expected).abs() < 0.05,
                "centre {c}: target {expected} achieved {achieved}"
            );
        }
        let mut extreme = [0.0f64; MAX_BANDS];
        for slot in extreme.iter_mut().take(clear.nb) {
            *slot = -40.0;
        }
        let mut extreme_out = [0.0f64; MAX_BANDS];
        clear.cmd_solved = [0.0; MAX_BANDS];
        clear.solve_commands(&extreme, &mut extreme_out);
        clear.solve_commands(&extreme, &mut extreme_out);
        for &cmd in extreme_out.iter().take(clear.nb) {
            assert!((CMD_MIN..=CMD_MAX).contains(&cmd));
        }
        for c in 0..clear.nb {
            let achieved = achieved_response(&clear, c, &extreme_out);
            assert!((achieved + 40.0).abs() < 0.5, "centre {c}: achieved {achieved}");
        }
    }

    #[test]
    fn model_gains_clamp_and_amount_scales_db() {
        let mut clear = Clear::build(SR, Box::new(FixedModel(0.0001)), 0);
        clear.prepare(SR, 512);
        let mut l = deterministic_noise(48_000, 0.25);
        let mut r = l.clone();
        for (lc, rc) in l.chunks_mut(128).zip(r.chunks_mut(128)) {
            clear.process(lc, rc, 100.0);
        }
        assert!(clear.smooth22.iter().all(|&v| (-40.0..=0.0).contains(&v)));
        assert!(clear.smooth22.iter().all(|&v| v < -39.5), "{:?}", clear.smooth22);
        assert!(clear.removing() < -39.0 && clear.removing() >= -40.0);

        let mut half = Clear::build(SR, Box::new(FixedModel(0.01)), 0);
        half.prepare(SR, 512);
        let mut l = deterministic_noise(48_000, 0.25);
        let mut r = l.clone();
        for (lc, rc) in l.chunks_mut(128).zip(r.chunks_mut(128)) {
            half.process(lc, rc, 50.0);
        }
        assert!(half.smooth22.iter().all(|&v| v > -40.5));
        assert!(
            half.removing() < -19.0 && half.removing() > -21.0,
            "{}",
            half.removing()
        );
    }

    #[test]
    fn resampler_dc_gain_and_exact_impulse_group_delay() {
        for sr in [44_100.0, 48_000.0, 88_200.0, 96_000.0, 192_000.0] {
            let mut rs = Resampler::new();
            rs.prepare(sr);
            let w = rs.w;
            let expected_w = resampler_geometry(sr).0;
            assert_eq!(w, expected_w);
            let mut out = Vec::new();
            let n_host = (sr as usize / 20).max(4800) + 2 * w + 400;
            for _ in 0..n_host {
                rs.start_host(1.0);
                while let Some(y) = rs.next_output() {
                    out.push(y);
                }
            }
            let tail = &out[out.len() / 2..];
            let mean = tail.iter().sum::<f64>() / tail.len() as f64;
            assert!((mean - 1.0).abs() < 2e-3, "sr {sr}: dc {mean}");

            let mut rs = Resampler::new();
            rs.prepare(sr);
            let k0 = 400usize;
            let mut out = Vec::new();
            let n_host = k0 + 6 * w + 600;
            for n in 0..n_host {
                let x = if n == k0 { 1.0 } else { 0.0 };
                rs.start_host(x);
                while let Some(y) = rs.next_output() {
                    out.push(y);
                }
            }
            let mut wsum = 0.0;
            let mut msum = 0.0;
            for (m, &y) in out.iter().enumerate() {
                let p = y * y;
                wsum += p;
                msum += p * m as f64;
            }
            let centroid = msum / wsum;
            let expected = (k0 as f64 + w as f64) * DETECTOR_SR / sr;
            assert!(
                (centroid - expected).abs() < 0.05,
                "sr {sr}: w {w} centroid {centroid} expected {expected}"
            );
            if sr == 48_000.0 {
                assert_eq!(w, 0);
                assert_eq!(out[k0], 1.0);
                assert!(out.iter().enumerate().all(|(m, &y)| m == k0 || y == 0.0));
            }
        }
    }

    #[test]
    fn latency_is_exact_across_blocks_and_phases() {
        let blocks = [32usize, 33, 64, 127, 128, 256, 480, 512, 1024];
        for sr in [44_100.0, 44_101.0, 48_000.0, 88_200.0, 96_000.0, 192_000.0] {
            let latency = latency_samples(sr);
            for phase in [0usize, 120, 240, 360] {
                let mut clear = Clear::build(sr, Box::new(UnityModel), phase);
                clear.prepare(sr, 1024);
                assert_eq!(clear.phase(), phase);
                for &block in &blocks {
                    clear.prepare(sr, block);
                    let total = latency + 2 * block + 200;
                    let at = 37usize;
                    let mut l = vec![0.0f32; total];
                    let mut r = vec![0.0f32; total];
                    l[at] = 0.75;
                    r[at] = -0.25;
                    let mut offset = 0;
                    while offset < total {
                        let end = (offset + block).min(total);
                        clear.process(&mut l[offset..end], &mut r[offset..end], 100.0);
                        offset = end;
                    }
                    let peak_l = l
                        .iter()
                        .enumerate()
                        .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
                        .map(|(i, _)| i)
                        .unwrap();
                    let peak_r = r
                        .iter()
                        .enumerate()
                        .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
                        .map(|(i, _)| i)
                        .unwrap();
                    assert_eq!(peak_l, latency + at, "sr {sr} phase {phase} block {block}");
                    assert_eq!(peak_r, latency + at, "sr {sr} phase {phase} block {block}");
                    assert!((l[latency + at] - 0.75).abs() < 1e-6);
                    assert!((r[latency + at] + 0.25).abs() < 1e-6);
                }
            }
        }
        assert_eq!(latency_samples(44_100.0), 474);
        assert_eq!(latency_samples(44_101.0), 475);
        assert_eq!(latency_samples(88_200.0), 943);
        assert_eq!(latency_samples(96_000.0), 1026);
        assert_eq!(latency_samples(192_000.0), 2052);
        assert_eq!(latency_samples(32_000.0), 353);
        assert_eq!(latency_samples(f64::NAN), 480);
        assert_eq!(sanitize_sr(f64::INFINITY), 48_000.0);
        assert_eq!(sanitize_sr(0.0), 48_000.0);
        assert_eq!(sanitize_sr(-44_100.0), 48_000.0);
        assert_eq!(sanitize_sr(7_999.0), 48_000.0);
        assert_eq!(sanitize_sr(8_000.0), 8_000.0);
        assert_eq!(sanitize_sr(384_000.0), 384_000.0);
        assert_eq!(sanitize_sr(384_001.0), 48_000.0);
        assert_eq!(sanitize_sr(1_000_001.0), 48_000.0);
        assert_eq!(sanitize_sr(96_000.0), 96_000.0);
    }

    #[test]
    fn phase_stagger_values_and_prepare_preserves_phase() {
        for phase in [0usize, 120, 240, 360] {
            let mut clear = Clear::build(44_100.0, Box::new(UnityModel), phase);
            assert_eq!(clear.phase(), phase);
            clear.prepare(96_000.0, 128);
            assert_eq!(clear.phase(), phase);
        }
        let mut clear = Clear::new(48_000.0);
        let phase = clear.phase();
        assert!(matches!(phase, 0 | 120 | 240 | 360));
        clear.prepare(48_000.0, 128);
        assert_eq!(clear.phase(), phase);
    }

    #[test]
    fn amount_zero_is_bit_exact_delayed_dry() {
        for sr in [48_000.0, 44_100.0] {
            let mut clear = Clear::build(sr, Box::new(FixedModel(0.01)), 0);
            clear.prepare(sr, 128);
            let latency = latency_samples(sr);
            let len = latency + 10_000;
            let input: Vec<f32> = (0..len)
                .map(|i| (((i * 37) % 2000) as f32 / 1000.0 - 1.0) * 0.5)
                .collect();
            let input_r: Vec<f32> = input.iter().map(|&v| v * -0.375).collect();
            let mut l = input.clone();
            let mut r = input_r.clone();
            let mut offset = 0;
            while offset < len {
                let end = (offset + 61).min(len);
                let removed = clear.process(&mut l[offset..end], &mut r[offset..end], 0.0);
                assert_eq!(removed, 0.0);
                offset = end;
            }
            for i in 0..len {
                let exp_l = if i >= latency { input[i - latency] } else { 0.0 };
                let exp_r = if i >= latency { input_r[i - latency] } else { 0.0 };
                assert_eq!(l[i].to_bits(), exp_l.to_bits(), "sr {sr} left {i}");
                assert_eq!(r[i].to_bits(), exp_r.to_bits(), "sr {sr} right {i}");
            }
        }
    }

    #[test]
    fn meter_release_reaches_exact_zero_within_one_second() {
        let mut clear = Clear::build(SR, Box::new(FixedModel(0.01)), 0);
        clear.prepare(SR, 512);
        let mut l = deterministic_noise(48_000, 0.25);
        let mut r = l.clone();
        for (lc, rc) in l.chunks_mut(128).zip(r.chunks_mut(128)) {
            clear.process(lc, rc, 100.0);
        }
        assert!(clear.removing() < -30.0, "{}", clear.removing());
        let mut zeros_l = vec![0.0f32; 48_000];
        let mut zeros_r = vec![0.0f32; 48_000];
        for (lc, rc) in zeros_l.chunks_mut(512).zip(zeros_r.chunks_mut(512)) {
            clear.process(lc, rc, 100.0);
        }
        assert_eq!(clear.removing(), 0.0);
        assert_eq!(clear.meter_db, 0.0);
    }

    #[test]
    fn silence_and_auto_bypass_reach_clean_rest() {
        let mut clear = Clear::build(SR, Box::new(FixedModel(0.01)), 0);
        clear.prepare(SR, 256);
        let mut l = deterministic_noise(24_000, 0.2);
        let mut r = l.clone();
        for (lc, rc) in l.chunks_mut(256).zip(r.chunks_mut(256)) {
            clear.process(lc, rc, 100.0);
        }
        assert!(!clear.bypassed);
        let mut zeros_l = vec![0.0f32; 48_000];
        let mut zeros_r = vec![0.0f32; 48_000];
        for (lc, rc) in zeros_l.chunks_mut(256).zip(zeros_r.chunks_mut(256)) {
            clear.process(lc, rc, 100.0);
        }
        assert!(clear.settled_zero(), "commands must settle at zero");
        assert!(clear.states.iter().flatten().all(|s| s.z1 == 0.0 && s.z2 == 0.0));
        assert!(clear.smooth22.iter().all(|&v| v == 0.0));
        assert_eq!(clear.removing(), 0.0);
    }

    #[test]
    fn nonfinite_subnormal_and_bad_gains_are_sanitized() {
        let mut clear = Clear::build(SR, Box::new(BadGainModel), 0);
        clear.prepare(SR, 256);
        let mut l = vec![0.0f32; 12_000];
        let mut r = vec![0.0f32; 12_000];
        for i in 0..l.len() {
            l[i] = match i % 7 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                3 => f32::from_bits(1),
                4 => f32::MAX,
                5 => -f32::MAX,
                _ => (i as f32 * 0.01).sin() * 0.2,
            };
            r[i] = l[i];
        }
        for (lc, rc) in l.chunks_mut(256).zip(r.chunks_mut(256)) {
            let removed = clear.process(lc, rc, 100.0);
            assert!(removed.is_finite());
            assert!((-40.0..=0.0).contains(&removed));
        }
        assert!(
            l.iter().chain(r.iter()).all(|v| v.is_finite() && !v.is_subnormal()),
            "output must be finite and non-subnormal"
        );
        assert!(clear.smooth22.iter().all(|&v| v == 0.0), "{:?}", clear.smooth22);
        assert!(clear.removing() == 0.0);
    }

    #[test]
    fn biquads_stay_stable_over_full_gain_range() {
        for sr in [
            8_000.0, 44_100.0, 44_101.0, 48_000.0, 88_200.0, 96_000.0, 192_000.0, 384_000.0,
        ] {
            let nb = CENTRES.partition_point(|&f| f < 0.42 * sr);
            for i in 0..nb {
                let design = Design::band(i, nb, sr);
                for step in 0..=(GAINS - 1) {
                    let db = CMD_MIN + step as f64;
                    let bq = design.eq(db);
                    assert!(
                        bq.b0.is_finite()
                            && bq.b1.is_finite()
                            && bq.b2.is_finite()
                            && bq.a1.is_finite()
                            && bq.a2.is_finite(),
                        "non-finite coefficients sr {sr} band {i} db {db}"
                    );
                    assert!(bq.a2.abs() < 1.0, "a2 unstable sr {sr} band {i} db {db}: {}", bq.a2);
                    assert!(
                        1.0 + bq.a1 + bq.a2 > 0.0 && 1.0 - bq.a1 + bq.a2 > 0.0,
                        "denominator unstable sr {sr} band {i} db {db}: a1 {} a2 {}",
                        bq.a1,
                        bq.a2
                    );
                }
            }
        }
    }

    fn lowpass_noise(sr: f64, n: usize, amp: f32) -> Vec<f32> {
        let raw = deterministic_noise(n, amp);
        let a = 1.0 - (-std::f64::consts::TAU * 600.0 / sr).exp();
        let mut y = 0.0f64;
        raw.into_iter()
            .map(|x| {
                y += a * (f64::from(x) - y);
                y as f32
            })
            .collect()
    }

    #[test]
    fn overlap_solver_hits_deep_targets_for_steady_lowpass_noise() {
        for sr in [44_100.0, 48_000.0, 96_000.0] {
            let mut clear = Clear::new(sr);
            clear.prepare(sr, 256);
            let n = (sr * 1.5) as usize;
            let mut l = lowpass_noise(sr, n, 0.1);
            let mut r = l.clone();
            for (lc, rc) in l.chunks_mut(256).zip(r.chunks_mut(256)) {
                clear.process(lc, rc, 100.0);
            }
            let a = clear.smoothed_amount;
            let mut target = [0.0f64; MAX_BANDS];
            for (c, slot) in target.iter_mut().enumerate().take(clear.nb) {
                let mut sum = 0.0;
                for (i, &w) in clear.weights[c].iter().enumerate().take(BANDS) {
                    sum += w * a * clear.smooth22[i];
                }
                *slot = sum.min(0.0);
            }
            assert!(
                target[..clear.nb].iter().any(|&v| v < -35.0),
                "sr {sr}: no deep cuts {target:?}"
            );
            let mut max_err = 0.0f64;
            for (c, &want) in target.iter().enumerate().take(clear.nb) {
                let achieved = achieved_response(&clear, c, &clear.cmd_solved);
                max_err = max_err.max((achieved - want).abs());
            }
            assert!(max_err < 0.5, "sr {sr}: max centre-band error {max_err} dB");
        }
    }

    #[test]
    fn removing_matches_measured_output_attenuation() {
        for sr in [44_100.0, 48_000.0, 96_000.0] {
            for (amount, expect_low) in [(100.0f32, -39.0f64), (50.0, -19.5)] {
                let mut clear = Clear::build(sr, Box::new(FixedModel(0.01)), 0);
                clear.prepare(sr, 256);
                let latency = latency_samples(sr);
                let hop = host_hop(sr);
                let settle = (sr * 0.4) as usize;
                let measure = hop * 12;
                let total = settle + measure;
                let input = deterministic_noise(total, 0.25);
                let mut l = input.clone();
                let mut r = input.clone();
                for (lc, rc) in l.chunks_mut(256).zip(r.chunks_mut(256)) {
                    clear.process(lc, rc, amount);
                }
                let mut dry_energy = 0.0f64;
                let mut out_energy = 0.0f64;
                for i in settle..total {
                    let dry = f64::from(input[i - latency]);
                    let out = f64::from(l[i]);
                    dry_energy += dry * dry;
                    out_energy += out * out;
                }
                let measured = (10.0 * (out_energy / dry_energy).log10()).clamp(-40.0, 0.0);
                let reported = f64::from(clear.removing());
                assert!(
                    (reported - measured).abs() < 1.0,
                    "sr {sr} amount {amount}: reported {reported} measured {measured}"
                );
                assert!(reported <= expect_low, "sr {sr} amount {amount}: {reported}");
            }
            let mut zero = Clear::build(sr, Box::new(FixedModel(0.01)), 0);
            zero.prepare(sr, 256);
            let mut l = deterministic_noise((sr * 0.1) as usize, 0.25);
            let mut r = l.clone();
            for (lc, rc) in l.chunks_mut(256).zip(r.chunks_mut(256)) {
                assert_eq!(zero.process(lc, rc, 0.0), 0.0);
            }
            assert_eq!(zero.removing(), 0.0);

            let mut release = Clear::build(sr, Box::new(FixedModel(0.01)), 0);
            release.prepare(sr, 256);
            let mut l = deterministic_noise(sr as usize / 2, 0.25);
            let mut r = l.clone();
            for (lc, rc) in l.chunks_mut(256).zip(r.chunks_mut(256)) {
                release.process(lc, rc, 100.0);
            }
            assert!(release.removing() < -30.0);
            let mut zeros_l = vec![0.0f32; sr as usize];
            let mut zeros_r = vec![0.0f32; sr as usize];
            for (lc, rc) in zeros_l.chunks_mut(256).zip(zeros_r.chunks_mut(256)) {
                release.process(lc, rc, 100.0);
            }
            assert_eq!(release.removing(), 0.0, "sr {sr}: silence release did not snap");
        }
    }
}
