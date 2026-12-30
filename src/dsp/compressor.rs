//! RL-8: fast zero-latency stereo-linked compressor with eight ratios (1:1 to NUKE),
//! optional sidechain high-pass filter, and antialiased harmonic saturation (Dist 2 / Dist 3).
use std::f64::consts::{LN_2, PI, SQRT_2};

/// Number of selectable compression ratios.
pub const RATIO_COUNT: usize = 8;

/// Display labels of the eight ratios, in parameter index order.
pub const RATIO_LABELS: [&str; RATIO_COUNT] = ["1:1", "2:1", "3:1", "4:1", "6:1", "10:1", "20:1", "NUKE"];

/// Harmonic distortion mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DistMode {
    Off = 0,
    /// Warm even-order (2nd harmonic) tube-style saturation.
    Dist2 = 1,
    /// Gritty odd-order (3rd harmonic) tape-style saturation.
    Dist3 = 2,
}

impl DistMode {
    pub fn from_param(v: f32) -> Self {
        match v.round() as i32 {
            1 => Self::Dist2,
            2 => Self::Dist3,
            _ => Self::Off,
        }
    }
}

/// Runtime settings read once per audio block.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// Input drive (0..=10).
    pub input: f32,
    /// Attack time scale (0..=10; 0 fastest, 10 slowest).
    pub attack: f32,
    /// Release time scale (0..=10; 0 fastest, 10 slowest).
    pub release: f32,
    /// Output makeup gain (0..=10; 5 is unity).
    pub output: f32,
    /// Ratio index (0..=7).
    pub ratio: usize,
    /// Distortion mode.
    pub dist: DistMode,
    /// 80 Hz sidechain high-pass filter.
    pub hp: bool,
    /// Dry/wet parallel blend in percent (0..=100).
    pub mix: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            input: 5.0,
            attack: 4.0,
            release: 4.0,
            output: 5.0,
            ratio: 3, // 4:1
            dist: DistMode::Off,
            hp: false,
            mix: 100.0,
        }
    }
}

/// Per-ratio compressor curve definition.
struct RatioSpec {
    /// `1.0 - 1.0 / ratio`. Zero for 1:1 (no compression, warmth only).
    slope: f32,
    /// Threshold in dBFS.
    threshold_db: f32,
    /// Soft knee width in dB.
    knee_db: f32,
    /// Extra internal drive into the saturation stage (linear) so heavy limiting still warms up.
    sat_makeup: f32,
    /// Dual-stage optical release (10:1 Opto).
    opto: bool,
    /// Brickwall limiting behaviour (NUKE).
    nuke: bool,
}

const RATIOS: [RatioSpec; RATIO_COUNT] = [
    // 1:1 — no compression, analog warmth only
    RatioSpec {
        slope: 0.0,
        threshold_db: 0.0,
        knee_db: 0.0,
        sat_makeup: 1.0,
        opto: false,
        nuke: false,
    },
    // 2:1
    RatioSpec {
        slope: 1.0 - 1.0 / 2.0,
        threshold_db: -18.0,
        knee_db: 6.0,
        sat_makeup: 1.0,
        opto: false,
        nuke: false,
    },
    // 3:1
    RatioSpec {
        slope: 1.0 - 1.0 / 3.0,
        threshold_db: -18.0,
        knee_db: 5.0,
        sat_makeup: 1.05,
        opto: false,
        nuke: false,
    },
    // 4:1
    RatioSpec {
        slope: 1.0 - 1.0 / 4.0,
        threshold_db: -18.0,
        knee_db: 4.0,
        sat_makeup: 1.12,
        opto: false,
        nuke: false,
    },
    // 6:1
    RatioSpec {
        slope: 1.0 - 1.0 / 6.0,
        threshold_db: -18.0,
        knee_db: 3.0,
        sat_makeup: 1.25,
        opto: false,
        nuke: false,
    },
    // 10:1 (Opto)
    RatioSpec {
        slope: 1.0 - 1.0 / 10.0,
        threshold_db: -18.0,
        knee_db: 3.0,
        sat_makeup: 1.4,
        opto: true,
        nuke: false,
    },
    // 20:1
    RatioSpec {
        slope: 1.0 - 1.0 / 20.0,
        threshold_db: -18.0,
        knee_db: 1.5,
        sat_makeup: 1.6,
        opto: false,
        nuke: false,
    },
    // NUKE
    RatioSpec {
        slope: 1.0 - 1.0 / 100.0,
        threshold_db: -22.0,
        knee_db: 0.5,
        sat_makeup: 2.2,
        opto: false,
        nuke: true,
    },
];

/// Reference scaling so -18 dBFS (studio 0 VU) lands in the saturation stage's musical region.
const SAT_REF: f64 = 4.0;
const SAT_INV_REF: f64 = 0.25;

/// `atanh(1 / sqrt(3))`: cancels the 3rd-order Taylor term of `tanh(k*x + BIAS)` at zero,
/// giving clean, warm 2nd-order even harmonics for Dist 2.
const DIST2_BIAS: f64 = 0.658_478_948_462_408_3;
/// `1 / (1 - tanh(DIST2_BIAS)^2) = 1.5`, normalizing small-signal gain to 1.
const DIST2_NORM: f64 = 1.5;

const CLEAN_K: f64 = 0.15;
const DIST2_K: f64 = 0.85;
const DIST3_K: f64 = 1.35;

/// Overflow-free `ln(cosh(z))`.
#[inline]
fn ln_cosh(z: f64) -> f64 {
    let a = z.abs();
    a + (-2.0 * a).exp().ln_1p() - LN_2
}

/// First-order antiderivative-antialiased waveshaper (`f(x)` and its exact antiderivative `F(x)`).
/// `dist2_offset` is `DIST2_BIAS.tanh()` evaluated by the host's `libm` so `f(0) == 0` bit-for-bit
/// across platforms.
#[inline]
fn shape_sample(mode: DistMode, x: f64, prev: f64, dist2_offset: f64) -> f64 {
    if x == 0.0 && prev == 0.0 {
        return 0.0;
    }
    let delta = x - prev;
    if delta.abs() < 1e-4 {
        let mid = 0.5 * (x + prev);
        return match mode {
            DistMode::Off => (CLEAN_K * mid).tanh() / CLEAN_K,
            DistMode::Dist2 => (DIST2_NORM / DIST2_K) * ((DIST2_K * mid + DIST2_BIAS).tanh() - dist2_offset),
            DistMode::Dist3 => (DIST3_K * mid).tanh() / DIST3_K,
        };
    }
    let antideriv = |v: f64| match mode {
        DistMode::Off => ln_cosh(CLEAN_K * v) / (CLEAN_K * CLEAN_K),
        DistMode::Dist2 => (DIST2_NORM / DIST2_K) * (ln_cosh(DIST2_K * v + DIST2_BIAS) / DIST2_K - dist2_offset * v),
        DistMode::Dist3 => ln_cosh(DIST3_K * v) / (DIST3_K * DIST3_K),
    };
    (antideriv(x) - antideriv(prev)) / delta
}

/// Second-order Butterworth high-pass biquad (transposed direct form II).
#[derive(Clone, Copy)]
struct HighPass {
    b: [f32; 3],
    a: [f32; 2],
}

impl HighPass {
    fn new(sr: f64, hz: f64) -> Self {
        let k = (PI * (hz / sr).min(0.45)).tan();
        let k2 = k * k;
        let d = 1.0 + SQRT_2 * k + k2;
        Self {
            b: [1.0, -2.0, 1.0].map(|v| (v / d) as f32),
            a: [2.0 * (k2 - 1.0), 1.0 - SQRT_2 * k + k2].map(|v| (v / d) as f32),
        }
    }

    #[inline]
    fn run(&self, x: f32, state: &mut [f32; 2]) -> f32 {
        let y = self.b[0] * x + state[0];
        *state = [self.b[1] * x - self.a[0] * y + state[1], self.b[2] * x - self.a[1] * y];
        y
    }
}

/// Maps `Input` (0..=10) to linear gain (-18 dB to +24 dB).
pub fn input_gain(knob: f32) -> f32 {
    let db = -18.0 + knob.clamp(0.0, 10.0) * 4.2;
    10.0_f32.powf(db / 20.0)
}

/// Maps `Output` (0..=10) to linear gain (-20 dB to +20 dB; 5.0 is 0 dB).
pub fn output_gain(knob: f32) -> f32 {
    let db = (knob.clamp(0.0, 10.0) - 5.0) * 4.0;
    10.0_f32.powf(db / 20.0)
}

/// Attack time in milliseconds for knob 0..=10 (0.05 ms to 30 ms).
pub fn attack_ms(knob: f32) -> f64 {
    0.05 * 600.0_f64.powf(f64::from(knob.clamp(0.0, 10.0)) / 10.0)
}

/// Release time in milliseconds for knob 0..=10 (45 ms to 1500 ms).
pub fn release_ms(knob: f32) -> f64 {
    45.0 * (1500.0 / 45.0_f64).powf(f64::from(knob.clamp(0.0, 10.0)) / 10.0)
}

#[inline]
fn coeff_from_ms(sr: f64, ms: f64) -> f32 {
    (1.0 - (-1.0 / (sr * (ms * 0.001).max(1e-6))).exp()) as f32
}

#[inline]
fn db_to_lin(db: f32) -> f32 {
    // 10^(db/20) = 2^(db * log2(10)/20)
    (db * 0.166_096_4_f32).exp2()
}

#[inline]
fn lin_to_db(lin: f32) -> f32 {
    // 20 * log10(lin) = (20 / log2(10)) * log2(lin)
    6.020_6_f32 * lin.max(1e-6).log2()
}

#[derive(Default)]
struct Channel {
    hp: [f32; 2],
    prev_sat: f64,
    dc: f32,
}

impl Channel {
    fn clean(&mut self) -> bool {
        for v in self.hp.iter_mut().chain([&mut self.dc]) {
            if !v.is_finite() {
                return false;
            }
            if v.abs() < 1e-15 {
                *v = 0.0;
            }
        }
        if !self.prev_sat.is_finite() {
            return false;
        }
        if self.prev_sat.abs() < 1e-15 {
            self.prev_sat = 0.0;
        }
        true
    }
}

/// Stereo-linked RL-8 compressor state.
pub struct Compressor {
    sr: f64,
    hp: HighPass,
    dist2_offset: f64,
    dc_coeff: f32,
    dist_att: f32,
    dist_rel: f32,
    channels: [Channel; 2],
    /// Current gain reduction envelope in dB (<= 0.0).
    gr_db: f32,
    /// Slow optical release memory in dB (<= 0.0), active in 10:1 Opto mode.
    opto_db: f32,
    /// Smoothed distortion LED brightness (0..=1).
    dist_glow: f32,
    /// Last block's target smoothed parameters `[in_gain, out_gain, mix]`.
    previous: Option<[f32; 3]>,
}

impl Compressor {
    /// Creates a new compressor initialized for `sr` Hz with zero gain reduction.
    pub fn new(sr: f64) -> Self {
        let sr = if sr.is_finite() && sr > 0.0 { sr } else { 48000.0 };
        Self {
            sr,
            hp: HighPass::new(sr, 80.0),
            dist2_offset: DIST2_BIAS.tanh(),
            dc_coeff: coeff_from_ms(sr, 32.0), // ~5 Hz DC blocker
            dist_att: coeff_from_ms(sr, 5.0),
            dist_rel: coeff_from_ms(sr, 120.0),
            channels: Default::default(),
            gr_db: 0.0,
            opto_db: 0.0,
            dist_glow: 0.0,
            previous: None,
        }
    }

    /// Processes stereo audio in place. Returns `(gain_reduction_db, dist_glow)` where
    /// `gain_reduction_db <= 0.0` and `dist_glow` is in `0.0..=1.0`.
    pub fn process(&mut self, l: &mut [f32], r: &mut [f32], settings: Settings) -> (f32, f32) {
        let n = l.len().min(r.len());
        if n != 0 {
            self.block(&mut l[..n], &mut r[..n], settings);
        }
        (self.gr_db, self.dist_glow)
    }

    fn block(&mut self, l: &mut [f32], r: &mut [f32], settings: Settings) {
        let n = l.len();
        let spec = &RATIOS[settings.ratio.min(RATIO_COUNT - 1)];
        let target = [
            input_gain(settings.input),
            output_gain(settings.output),
            settings.mix.clamp(0.0, 100.0) * 0.01,
        ];
        let mut vals = self.previous.replace(target).unwrap_or(target);
        let steps: [f32; 3] = std::array::from_fn(|i| (target[i] - vals[i]) / n as f32);

        let att_ms = if spec.nuke {
            attack_ms(settings.attack).min(0.4)
        } else {
            attack_ms(settings.attack)
        };
        let rel_ms = release_ms(settings.release);
        let a_att = coeff_from_ms(self.sr, att_ms);
        let a_rel = coeff_from_ms(self.sr, if spec.opto { rel_ms * 0.45 } else { rel_ms });
        let a_opto_att = coeff_from_ms(self.sr, (att_ms * 4.0).max(8.0));
        let a_opto_rel = coeff_from_ms(self.sr, rel_ms * 4.0);

        let sat_in = SAT_REF * f64::from(spec.sat_makeup);
        let sat_out = SAT_INV_REF / f64::from(spec.sat_makeup);
        let half_knee = spec.knee_db * 0.5;
        let inv_2knee = if spec.knee_db > 0.0 {
            1.0 / (2.0 * spec.knee_db)
        } else {
            0.0
        };

        let hp = self.hp;
        let dist2_offset = self.dist2_offset;
        let dc_c = self.dc_coeff;
        let dist_att = self.dist_att;
        let dist_rel = self.dist_rel;
        let [left, right] = &mut self.channels;
        let mut gr_db = self.gr_db;
        let mut opto_db = self.opto_db;
        let mut dist_glow = self.dist_glow;

        for (sl, sr_sample) in l.iter_mut().zip(r.iter_mut()) {
            vals[0] += steps[0];
            vals[1] += steps[1];
            vals[2] += steps[2];
            let (in_g, out_g, mix) = (vals[0], vals[1], vals[2]);

            let xl = if sl.is_normal() { *sl } else { 0.0 };
            let xr = if sr_sample.is_normal() { *sr_sample } else { 0.0 };

            let dl = xl * in_g;
            let dr = xr * in_g;

            // Stereo-linked detector (with optional 80 Hz sidechain HPF).
            let fl = hp.run(dl, &mut left.hp);
            let fr = hp.run(dr, &mut right.hp);
            let det = if settings.hp {
                fl.abs().max(fr.abs())
            } else {
                dl.abs().max(dr.abs())
            };

            let target_gr = if spec.slope == 0.0 || det <= 1e-6 {
                0.0
            } else {
                let over = lin_to_db(det) - spec.threshold_db;
                if over <= -half_knee {
                    0.0
                } else if over >= half_knee {
                    -spec.slope * over
                } else {
                    let u = over + half_knee;
                    -spec.slope * u * u * inv_2knee
                }
            };

            if spec.opto {
                if target_gr < gr_db {
                    gr_db += (target_gr - gr_db) * a_att;
                    opto_db += (target_gr * 0.65 - opto_db) * a_opto_att;
                } else {
                    opto_db += (target_gr - opto_db) * a_opto_rel;
                    let floor = target_gr.min(opto_db);
                    gr_db += (floor - gr_db) * a_rel;
                }
            } else {
                opto_db = 0.0;
                let c = if target_gr < gr_db { a_att } else { a_rel };
                gr_db += (target_gr - gr_db) * c;
            }
            if gr_db > -1e-4 {
                gr_db = 0.0;
            }

            let comp_g = if gr_db == 0.0 { 1.0 } else { db_to_lin(gr_db) };
            let ul = f64::from(dl * comp_g) * sat_in;
            let ur = f64::from(dr * comp_g) * sat_in;

            let yl = shape_sample(settings.dist, ul, left.prev_sat, dist2_offset);
            let yr = shape_sample(settings.dist, ur, right.prev_sat, dist2_offset);
            left.prev_sat = ul;
            right.prev_sat = ur;

            // Measure distortion intensity from nonlinear deviation so the active Dist button
            // lights up brighter the harder the saturator bends the waveform.
            let instant_glow = if settings.dist == DistMode::Off {
                0.0
            } else {
                let err = (yl - ul).abs().max((yr - ur).abs()) as f32;
                let mag = ul.abs().max(ur.abs()) as f32;
                // Smooth perceptual curve: dark on silence, dim on subtle warmth, vivid when driven.
                let rel = err / (mag + 0.35);
                (rel * 2.4).clamp(0.0, 1.0)
            };
            let gc = if instant_glow > dist_glow { dist_att } else { dist_rel };
            dist_glow += (instant_glow - dist_glow) * gc;

            let wl = (yl * sat_out) as f32;
            let wr = (yr * sat_out) as f32;
            left.dc += (wl - left.dc) * dc_c;
            right.dc += (wr - right.dc) * dc_c;

            let out_l = xl + mix * ((wl - left.dc) * out_g - xl);
            let out_r = xr + mix * ((wr - right.dc) * out_g - xr);
            *sl = if out_l.is_normal() { out_l } else { 0.0 };
            *sr_sample = if out_r.is_normal() { out_r } else { 0.0 };
        }

        if dist_glow < 1e-4 {
            dist_glow = 0.0;
        }
        self.gr_db = if gr_db.is_finite() { gr_db.min(0.0) } else { 0.0 };
        self.opto_db = if opto_db.is_finite() { opto_db.min(0.0) } else { 0.0 };
        self.dist_glow = if dist_glow.is_finite() {
            dist_glow.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if !(left.clean() && right.clean()) {
            *self = Self::new(self.sr);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    fn run_tone(dsp: &mut Compressor, settings: Settings, hz: f64, amp: f32, ms: usize) -> (Vec<f32>, f32, f32) {
        let n = (dsp.sr as usize * ms) / 1000;
        let mut l = Vec::with_capacity(n);
        for i in 0..n {
            l.push(amp * (TAU * hz * i as f64 / dsp.sr).sin() as f32);
        }
        let mut r = l.clone();
        let (mut gr, mut glow) = (0.0, 0.0);
        for (cl, cr) in l.chunks_mut(128).zip(r.chunks_mut(128)) {
            (gr, glow) = dsp.process(cl, cr, settings);
        }
        (l, gr, glow)
    }

    fn dft_mag(samples: &[f32], sr: f64, hz: f64) -> f64 {
        let n = samples.len();
        let (mut re, mut im) = (0.0, 0.0);
        for (i, &s) in samples.iter().enumerate() {
            let phase = TAU * hz * i as f64 / sr;
            re += f64::from(s) * phase.cos();
            im -= f64::from(s) * phase.sin();
        }
        (re * re + im * im).sqrt() * 2.0 / n as f64
    }

    #[test]
    fn silence_stays_zero_and_non_finite_recovers() {
        for dist in [DistMode::Off, DistMode::Dist2, DistMode::Dist3] {
            let mut d = Compressor::new(48000.0);
            let mut l = [0.0; 256];
            let mut r = [0.0; 256];
            let (gr, glow) = d.process(
                &mut l,
                &mut r,
                Settings {
                    dist,
                    ..Default::default()
                },
            );
            assert_eq!((gr, glow), (0.0, 0.0), "{dist:?}");
            assert!(l.iter().all(|&v| v == 0.0), "{dist:?}");
            assert!(r.iter().all(|&v| v == 0.0), "{dist:?}");
        }

        let mut d = Compressor::new(48000.0);
        let mut bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.25];
        let mut ok = [0.25; 4];
        d.process(
            &mut bad,
            &mut ok,
            Settings {
                dist: DistMode::Dist2,
                ..Default::default()
            },
        );
        assert!(bad.iter().all(|v| v.is_finite()));
        assert!(ok.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn one_to_one_adds_no_gain_reduction_and_higher_ratios_compress_more() {
        let mut prev_gr = 0.0;
        for ratio in 0..RATIO_COUNT {
            let mut d = Compressor::new(48000.0);
            let s = Settings {
                input: 7.0,
                ratio,
                ..Default::default()
            };
            let (_, gr, _) = run_tone(&mut d, s, 1000.0, 0.5, 250);
            if ratio == 0 {
                assert_eq!(gr, 0.0, "1:1 must not compress");
            } else {
                assert!(
                    gr < prev_gr,
                    "ratio {ratio} ({gr:.2} dB) should compress more than prev ({prev_gr:.2} dB)"
                );
            }
            prev_gr = gr;
        }
        assert!(prev_gr < -20.0, "NUKE should flatten heavily, got {prev_gr:.2} dB");
    }

    #[test]
    fn nuke_flattens_level_differences() {
        let mut d1 = Compressor::new(48000.0);
        let mut d2 = Compressor::new(48000.0);
        let s = Settings {
            input: 7.0,
            attack: 2.0,
            release: 4.0,
            ratio: 7, // NUKE
            ..Default::default()
        };
        let (a, _, _) = run_tone(&mut d1, s, 1000.0, 0.2, 300);
        let (b, _, _) = run_tone(&mut d2, s, 1000.0, 0.8, 300); // +12 dB hotter input
        let rms = |xs: &[f32]| (xs.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / xs.len() as f64).sqrt();
        let diff_db = 20.0 * (rms(&b[b.len() / 2..]) / rms(&a[a.len() / 2..])).log10();
        assert!(diff_db.abs() < 1.5, "12 dB input jump flattened to {diff_db:.2} dB");
    }

    #[test]
    fn dist2_is_even_harmonics_dist3_is_odd_harmonics_and_glow_tracks_drive() {
        // Use 1:1 ratio so saturation alone is measured cleanly over an integer number of cycles.
        let sr = 48000.0;
        let hz = 1000.0;
        let measure = |dist: DistMode, input: f32| {
            let mut d = Compressor::new(sr);
            let s = Settings {
                input,
                ratio: 0,
                dist,
                ..Default::default()
            };
            let (out, _, glow) = run_tone(&mut d, s, hz, 0.35, 300);
            let tail = &out[out.len() - 4800..]; // exactly 100 cycles at 1 kHz
            let h1 = dft_mag(tail, sr, hz);
            let h2 = dft_mag(tail, sr, 2.0 * hz);
            let h3 = dft_mag(tail, sr, 3.0 * hz);
            (h2 / h1, h3 / h1, glow)
        };

        let (_, _, glow_off) = measure(DistMode::Off, 7.0);
        assert_eq!(glow_off, 0.0);

        let (d2_h2, d2_h3, glow_d2_low) = measure(DistMode::Dist2, 3.0);
        let (_, _, glow_d2_high) = measure(DistMode::Dist2, 8.0);
        assert!(
            d2_h2 > d2_h3 * 3.0,
            "Dist 2 should be 2nd-harmonic dominant: h2={d2_h2:.4}, h3={d2_h3:.4}"
        );
        assert!(
            glow_d2_high > glow_d2_low + 0.2,
            "Dist 2 glow should brighten with drive: {glow_d2_low:.3} -> {glow_d2_high:.3}"
        );

        let (d3_h2, d3_h3, glow_d3_low) = measure(DistMode::Dist3, 3.0);
        let (_, _, glow_d3_high) = measure(DistMode::Dist3, 8.0);
        assert!(
            d3_h3 > d3_h2 * 20.0,
            "Dist 3 should be 3rd-harmonic dominant: h2={d3_h2:.5}, h3={d3_h3:.4}"
        );
        assert!(
            glow_d3_high > glow_d3_low + 0.2,
            "Dist 3 glow should brighten with drive: {glow_d3_low:.3} -> {glow_d3_high:.3}"
        );
    }

    #[test]
    fn sidechain_hp_reduces_pumping_on_sub_bass() {
        let s_off = Settings {
            input: 7.0,
            ratio: 4,
            hp: false,
            ..Default::default()
        };
        let s_on = Settings { hp: true, ..s_off };
        let (_, gr_off, _) = run_tone(&mut Compressor::new(48000.0), s_off, 35.0, 0.5, 250);
        let (_, gr_on, _) = run_tone(&mut Compressor::new(48000.0), s_on, 35.0, 0.5, 250);
        assert!(
            gr_on > gr_off + 3.0,
            "HP should reduce 35 Hz GR: off={gr_off:.2}, on={gr_on:.2}"
        );
    }

    #[test]
    fn mix_zero_passes_dry_signal_verbatim() {
        let mut d = Compressor::new(48000.0);
        let src: Vec<f32> = (0..512).map(|i| (i as f32 * 0.13).sin() * 0.6).collect();
        let mut l = src.clone();
        let mut r = src.clone();
        d.process(
            &mut l,
            &mut r,
            Settings {
                input: 9.0,
                ratio: 7,
                dist: DistMode::Dist3,
                mix: 0.0,
                ..Default::default()
            },
        );
        assert_eq!(l, src);
        assert_eq!(r, src);
    }

    #[test]
    fn stereo_linked_and_sample_rate_consistent() {
        let mut d = Compressor::new(48000.0);
        let mut l = [0.6_f32; 512];
        let mut r = [0.1_f32; 512];
        let (gr, _) = d.process(
            &mut l,
            &mut r,
            Settings {
                input: 7.0,
                ratio: 4,
                ..Default::default()
            },
        );
        assert!(gr < -3.0);
        // Both channels receive identical gain reduction, keeping stereo image intact.
        let ratio_lr = l[511] / r[511];
        assert!((ratio_lr - 6.0).abs() < 0.3, "stereo ratio drifted: {ratio_lr:.3}");

        let s = Settings {
            input: 7.0,
            attack: 5.0,
            release: 4.0,
            ratio: 3,
            ..Default::default()
        };
        let (_, gr44, _) = run_tone(&mut Compressor::new(44100.0), s, 1000.0, 0.5, 250);
        let (_, gr48, _) = run_tone(&mut Compressor::new(48000.0), s, 1000.0, 0.5, 250);
        let (_, gr96, _) = run_tone(&mut Compressor::new(96000.0), s, 1000.0, 0.5, 250);
        assert!(
            (gr44 - gr48).abs() < 0.25 && (gr96 - gr48).abs() < 0.25,
            "{gr44:.2}, {gr48:.2}, {gr96:.2}"
        );
    }

    #[test]
    fn opto_ten_to_one_has_two_stage_release_tail() {
        let sr = 48000.0;
        let run_release = |ratio: usize| {
            let mut d = Compressor::new(sr);
            let s = Settings {
                input: 8.0,
                attack: 2.0,
                release: 2.0, // fast base release (~90 ms)
                ratio,
                ..Default::default()
            };
            run_tone(&mut d, s, 1000.0, 0.6, 400);
            let mut sil_l = vec![0.0; 4800]; // 100 ms silence
            let mut sil_r = vec![0.0; 4800];
            let (gr_after, _) = d.process(&mut sil_l, &mut sil_r, s);
            gr_after
        };
        let gr_opto = run_release(5); // 10:1 Opto
        let gr_fast = run_release(4); // 6:1 normal
        assert!(
            gr_opto < gr_fast - 1.5,
            "10:1 Opto should hold a slower optical tail: opto={gr_opto:.2}, 6:1={gr_fast:.2}"
        );
    }
}
