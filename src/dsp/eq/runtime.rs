use super::{
    Filter, MAX_BANDS, Place, Settings,
    dynamics::{Control, Envelope, Key, pick},
    filter::{Biquad, Sections, amp},
    hq::{self, Hq},
    linear::Linear,
    spectral::Cell,
};
use std::f64::consts::{FRAC_PI_4, SQRT_2};
use std::mem::swap;

pub(super) const CHUNK: usize = 32;
/// Samples per run of the linear-phase convolver.
const BLOCK: usize = 64;
pub(super) type Frame = [f64; 2];

#[derive(Default, Clone, Copy)]
pub(super) struct State([f64; 2]);

impl State {
    #[inline]
    pub fn run(&mut self, c: Biquad, x: f64) -> f64 {
        let [a1, a2] = c.a;
        let [b0, b1, b2] = c.b;
        let y = b0 * x + self.0[0];
        self.0 = [b1 * x - a1 * y + self.0[1], b2 * x - a2 * y];
        if !y.is_finite() {
            self.0 = [0.; 2];
            return 0.;
        }
        y
    }
}

#[derive(Default)]
struct Cascade {
    filter: Option<Filter>,
    sections: Sections,
    state: [[State; 9]; 2],
}

impl Cascade {
    fn update(&mut self, mut target: Filter, alpha: f64, sr: f64) {
        if let Some(old) = self.filter {
            if old == target {
                return;
            }
            if old.shape == target.shape && old.slope == target.slope {
                let hz = old.hz * (target.hz / old.hz).powf(alpha);
                let q = old.q * (target.q / old.q).powf(alpha);
                let gain = old.gain + (target.gain - old.gain) * alpha;
                if (hz / target.hz - 1.).abs() >= 1e-4
                    || (q / target.q - 1.).abs() >= 1e-4
                    || (gain - target.gain).abs() >= 1e-3
                {
                    target = Filter { hz, q, gain, ..target };
                }
            }
        }
        let sections = target.design(sr);
        if self.sections.len() != sections.len() {
            self.state = Default::default();
        }
        self.sections = sections;
        self.filter = Some(target);
    }

    fn run(&mut self, slot: usize, mut x: f64) -> f64 {
        for (&c, state) in self.sections.iter().zip(&mut self.state[slot]) {
            x = state.run(c, x);
        }
        x
    }

    #[inline]
    fn run_chunk_mono(&mut self, slot: usize, xs: &mut [f64]) {
        let len = xs.len();
        for (&c, state) in self.sections.iter().zip(&mut self.state[slot]) {
            let [a1, a2] = c.a;
            let [b0, b1, b2] = c.b;
            let saved_state = *state;
            let mut saved_in = [0.0f64; CHUNK];
            saved_in[..len].copy_from_slice(xs);
            let [mut z0, mut z1] = state.0;
            let mut guard = 0.0f64;
            for v in xs.iter_mut() {
                let x = *v;
                let y = b0 * x + z0;
                z0 = b1 * x - a1 * y + z1;
                z1 = b2 * x - a2 * y;
                guard += y;
                *v = y;
            }
            if guard.is_finite() && z0.is_finite() && z1.is_finite() {
                state.0 = [z0, z1];
            } else {
                *state = saved_state;
                for (dst, &x) in xs.iter_mut().zip(&saved_in[..len]) {
                    *dst = state.run(c, x);
                }
            }
        }
    }

    #[inline]
    fn run_chunk_stereo(&mut self, xl: &mut [f64], xr: &mut [f64]) {
        let len = xl.len();
        let (sl_arr, sr_arr) = self.state.split_at_mut(1);
        let sl_slice = &mut sl_arr[0];
        let sr_slice = &mut sr_arr[0];
        for ((&c, sl), sr) in self.sections.iter().zip(sl_slice.iter_mut()).zip(sr_slice.iter_mut()) {
            let [a1, a2] = c.a;
            let [b0, b1, b2] = c.b;
            let saved_sl = *sl;
            let saved_sr = *sr;
            let mut saved_l = [0.0f64; CHUNK];
            let mut saved_r = [0.0f64; CHUNK];
            saved_l[..len].copy_from_slice(xl);
            saved_r[..len].copy_from_slice(xr);
            let [mut z0l, mut z1l] = sl.0;
            let [mut z0r, mut z1r] = sr.0;
            let mut guard = 0.0f64;
            for (vl, vr) in xl.iter_mut().zip(xr.iter_mut()) {
                let il = *vl;
                let ir = *vr;
                let yl = b0 * il + z0l;
                let yr = b0 * ir + z0r;
                z0l = b1 * il - a1 * yl + z1l;
                z1l = b2 * il - a2 * yl;
                z0r = b1 * ir - a1 * yr + z1r;
                z1r = b2 * ir - a2 * yr;
                guard += yl + yr;
                *vl = yl;
                *vr = yr;
            }
            if guard.is_finite() && z0l.is_finite() && z1l.is_finite() && z0r.is_finite() && z1r.is_finite() {
                sl.0 = [z0l, z1l];
                sr.0 = [z0r, z1r];
            } else {
                *sl = saved_sl;
                *sr = saved_sr;
                for (dst, &x) in xl.iter_mut().zip(&saved_l[..len]) {
                    *dst = sl.run(c, x);
                }
                for (dst, &x) in xr.iter_mut().zip(&saved_r[..len]) {
                    *dst = sr.run(c, x);
                }
            }
        }
    }
}

fn output(settings: &Settings) -> Frame {
    let g = amp(settings.output + settings.auto_gain_db()) * if settings.invert { -1. } else { 1. };
    if settings.pan == 0. {
        return [g; 2];
    }
    let (r, l) = (((settings.pan + 1.) * FRAC_PI_4) as f32).sin_cos();
    [l, r].map(|v| g * (SQRT_2 * v as f64).clamp(0., 1.))
}

/// Built on the control thread. Values exchanged by install are reclaimed there too.
pub struct Prepared {
    settings: Settings,
    sr: f64,
    output: Frame,
    alpha: f64,
    controls: Vec<Control>,
    listen: Option<usize>,
    cells: Vec<Vec<Cell>>,
    hq: Option<Hq>,
    linear: Option<Linear>,
    delay: Vec<Frame>,
    pos: usize,
    has_dynamic: bool,
    has_spectral: bool,
}

impl Prepared {
    /// Delay for host compensation and dry monitoring.
    pub fn latency_samples(&self) -> usize {
        self.delay.len()
    }

    /// What [`Self::latency_samples`] of a plan built from `settings` will be, without
    /// building it. `settings` must be sanitised.
    pub fn latency_for(settings: &Settings, sr: f64) -> usize {
        let sr = if sr.is_finite() { sr.clamp(1000., 1e6) } else { 48000. };
        hq::size(settings, sr) + settings.fir_len() / 2
    }

    fn delayed(&mut self, x: Frame) -> Frame {
        if self.delay.is_empty() {
            return x;
        }
        let y = std::mem::replace(&mut self.delay[self.pos], x);
        self.pos = (self.pos + 1) % self.delay.len();
        y
    }

    #[cfg(test)]
    pub(super) fn with_linear(linear: Linear) -> Self {
        let mut plan = Self::new(Settings::default(), 48000.);
        plan.linear = Some(linear);
        plan
    }

    /// Build a complete parameter change for one sample rate.
    pub fn new(mut settings: Settings, sr: f64) -> Self {
        settings.sanitize();
        let sr = if sr.is_finite() { sr.clamp(1000., 1e6) } else { 48000. };
        let alpha = 1. - (-(CHUNK as f64) / (sr * 0.012)).exp();
        let n = hq::size(&settings, sr);
        Self {
            output: output(&settings),
            cells: settings
                .bands
                .iter()
                .map(|b| {
                    if n == 0 && b.is_dynamic() && b.spectral {
                        Cell::build(b, sr)
                    } else {
                        Vec::new()
                    }
                })
                .collect(),
            hq: (n > 0).then(|| Hq::new(&settings, sr, n)),
            linear: (settings.fir_len() > 0).then(|| Linear::new(&settings, sr)),
            delay: vec![[0.; 2]; n + settings.fir_len() / 2],
            pos: 0,
            controls: settings.bands.iter().map(|b| Control::new(b, sr)).collect(),
            listen: settings.bands.iter().position(|b| b.on && b.solo),
            has_dynamic: settings.bands.iter().any(|b| b.on && b.is_dynamic()),
            has_spectral: settings.bands.iter().any(|b| b.on && b.is_dynamic() && b.spectral),
            settings,
            sr,
            alpha,
        }
    }
}

#[derive(Default)]
struct Runtime {
    cascade: Cascade,
    detector: Key,
    listen: [Key; 2],
    env: Envelope,
    live: f64,
}

/// Audio-thread state. Create a fresh instance when the sample rate changes.
pub struct Engine {
    plan: Prepared,
    bands: Vec<Runtime>,
    phase: usize,
    gain: Frame,
}

fn clean(x: f32) -> f32 {
    if x.is_normal() { x } else { 0. }
}

impl Engine {
    /// Allocate once before starting the stream.
    pub fn new(plan: Prepared) -> Self {
        Self {
            plan,
            bands: (0..MAX_BANDS).map(|_| Runtime::default()).collect(),
            phase: 0,
            gain: [1.; 2],
        }
    }

    /// Whether to install an edit now. In linear phase, one fade ends before the next starts.
    pub fn ready_for(&self, next: &Prepared) -> bool {
        next.linear.is_none() || self.plan.linear.as_ref().is_none_or(Linear::ready)
    }

    /// Swap a prepared edit with the current plan. Leave the old storage with the caller.
    pub fn install(&mut self, next: &mut Prepared) {
        if self.plan.sr != next.sr {
            return;
        }
        let mode_change = self.plan.linear.is_some() != next.linear.is_some();
        let count = self.plan.settings.bands.len().max(next.settings.bands.len());
        for (i, state) in self.bands[..count].iter_mut().enumerate() {
            let Some(b) = next.settings.bands.get(i).filter(|b| b.on) else {
                *state = Runtime::default();
                continue;
            };
            // A plain dynamic IIR changes from full gain to offset only at
            // this boundary. Gliding from the old value would double the EQ.
            if mode_change || (next.linear.is_some() && (!b.is_dynamic() || b.spectral)) {
                state.cascade = Cascade::default();
            }
        }
        if self.plan.listen != next.listen
            && let Some(i) = next.listen
        {
            self.bands[i].listen = Default::default();
        }
        if let (Some(a), Some(b)) = (&mut next.linear, &mut self.plan.linear) {
            a.inherit(b);
        }
        if mode_change {
            self.phase = 0;
        }
        if let (Some(a), Some(b)) = (&mut next.hq, &mut self.plan.hq) {
            a.inherit(b);
        }
        if self.plan.delay.len() == next.delay.len() {
            swap(&mut next.delay, &mut self.plan.delay);
            next.pos = self.plan.pos;
        }
        for (i, (a, b)) in next.settings.bands.iter().zip(&self.plan.settings.bands).enumerate() {
            if a.f == b.f && a.density == b.density && next.cells[i].len() == self.plan.cells[i].len() {
                swap(&mut next.cells[i], &mut self.plan.cells[i]);
            }
        }
        swap(&mut self.plan, next);
    }

    fn update(&mut self) {
        let s = &self.plan.settings;
        for ((b, state), cells) in s.bands.iter().zip(&mut self.bands).zip(&mut self.plan.cells) {
            if b.on {
                let mut f = b.scaled(s.scale);
                if self.plan.linear.is_some() {
                    f.gain = 0.;
                }
                state.live = if b.is_dynamic() && !b.spectral {
                    state.env.read(b, self.plan.sr, 1.)
                } else {
                    0.
                };
                f.gain += state.live;
                for cell in cells {
                    let db = cell.update(b, self.plan.sr);
                    if db.abs() > state.live.abs() {
                        state.live = db;
                    }
                }
                if self.plan.linear.is_none() || (b.is_dynamic() && !b.spectral) {
                    state.cascade.update(f, self.plan.alpha, self.plan.sr);
                }
            }
        }
    }

    fn filter(&mut self, mut x: Frame, sc: Option<f64>) -> Frame {
        let input = x;
        let mut ms = false;
        for (((b, state), c), cells) in self
            .plan
            .settings
            .bands
            .iter()
            .zip(&mut self.bands)
            .zip(&self.plan.controls)
            .zip(&mut self.plan.cells)
        {
            if !b.on || (self.plan.linear.is_some() && !b.is_dynamic()) {
                continue;
            }
            if b.is_dynamic() {
                let key = if b.external { sc } else { None }.unwrap_or_else(|| pick(b.place, input));
                if b.spectral {
                    for cell in &mut *cells {
                        cell.feed(c.times, key);
                    }
                } else {
                    let y = state.detector.run(c, key);
                    state.env.feed(c.times, y);
                }
            }
            let next = matches!(b.place, Place::Mid | Place::Side);
            if ms != next {
                let scale = if next { 0.5 } else { 1. };
                x = [(x[0] + x[1]) * scale, (x[0] - x[1]) * scale];
                ms = next;
            }
            if !matches!(b.place, Place::Right | Place::Side) {
                x[0] = state.cascade.run(0, x[0]);
                for cell in &mut *cells {
                    x[0] = cell.run(0, x[0]);
                }
            }
            if !matches!(b.place, Place::Left | Place::Mid) {
                x[1] = state.cascade.run(1, x[1]);
                for cell in &mut *cells {
                    x[1] = cell.run(1, x[1]);
                }
            }
        }
        if ms { [x[0] + x[1], x[0] - x[1]] } else { x }
    }

    /// Process any block size, preserving the control clock across callback boundaries.
    pub fn process(&mut self, l: &mut [f32], r: &mut [f32]) {
        self.process_with_sidechain(l, r, None);
    }

    /// Metered offset in dB. Missing bands read zero.
    pub fn live_gain(&self, index: usize) -> f32 {
        if index >= self.plan.settings.bands.len() {
            return 0.;
        }
        self.plan
            .hq
            .as_ref()
            .and_then(|hq| hq.live(index))
            .unwrap_or(self.bands[index].live as f32)
    }

    /// Process with an optional stereo detector source.
    pub fn process_with_sidechain(&mut self, l: &mut [f32], r: &mut [f32], sc: Option<(&[f32], &[f32])>) {
        let n = l.len().min(r.len());
        let (l, r) = (&mut l[..n], &mut r[..n]);

        if self.plan.linear.is_none()
            && self.plan.hq.is_none()
            && self.plan.listen.is_none()
            && !self.plan.settings.bypass
            && self.plan.delay.is_empty()
            && !self.plan.has_spectral
        {
            self.process_chunked_iir(l, r, sc);
            return;
        }

        let mut linear = [[0.; 2]; BLOCK];
        let run_filter = self.plan.linear.is_none() || self.plan.has_dynamic;
        for i in 0..n {
            // Linear Phase depends on the input alone, so it can run ahead of the control clock.
            if i % BLOCK == 0
                && let Some(lp) = &mut self.plan.linear
            {
                let end = n.min(i + BLOCK);
                for (x, (l, r)) in linear.iter_mut().zip(l[i..end].iter().zip(&r[i..end])) {
                    *x = [clean(*l) as f64, clean(*r) as f64];
                }
                lp.process(&mut linear[..end - i]);
            }
            let (left, right) = (&mut l[i], &mut r[i]);
            let sc = sc.and_then(|(l, r)| Some((clean(*l.get(i)?) as f64 + clean(*r.get(i)?) as f64) * 0.5));
            let dry = [clean(*left) as f64, clean(*right) as f64];
            if self.phase == 0 {
                self.update();
            }
            self.phase = (self.phase + 1) % CHUNK;
            let input = if self.plan.linear.is_some() {
                linear[i % BLOCK]
            } else {
                dry
            };
            let mut y = if run_filter { self.filter(input, sc) } else { input };
            if let Some(hq) = &mut self.plan.hq {
                y = hq.process(&self.plan.settings, y, sc);
            }
            let dry = self.plan.delayed(dry);
            if let Some(i) = self.plan.listen {
                let c = &self.plan.controls[i];
                let keys = &mut self.bands[i].listen;
                y = [keys[0].run(c, dry[0]), keys[1].run(c, dry[1])];
            }
            for (i, v) in y.iter_mut().enumerate() {
                self.gain[i] += (self.plan.output[i] - self.gain[i]) * 0.002;
                *v *= self.gain[i];
            }
            if self.plan.settings.bypass {
                y = dry;
            }
            *left = clean(y[0] as f32);
            *right = clean(y[1] as f32);
        }
    }

    /// Chunked register-resident IIR path for ZeroLatency and NaturalPhase (static & dynamic IIR).
    fn process_chunked_iir(&mut self, l: &mut [f32], r: &mut [f32], sc: Option<(&[f32], &[f32])>) {
        let n = l.len();
        let mut xl_buf = [0.0f64; CHUNK];
        let mut xr_buf = [0.0f64; CHUNK];
        let mut in_l_buf = [0.0f64; CHUNK];
        let mut in_r_buf = [0.0f64; CHUNK];
        let has_dynamic = self.plan.has_dynamic;
        let mut i = 0;
        while i < n {
            if self.phase == 0 {
                self.update();
            }
            let len = (CHUNK - self.phase).min(n - i);
            self.phase = (self.phase + len) % CHUNK;
            let xl = &mut xl_buf[..len];
            let xr = &mut xr_buf[..len];
            for k in 0..len {
                xl[k] = clean(l[i + k]) as f64;
                xr[k] = clean(r[i + k]) as f64;
            }
            if has_dynamic {
                in_l_buf[..len].copy_from_slice(xl);
                in_r_buf[..len].copy_from_slice(xr);
            }
            let mut ms = false;
            for ((b, state), c) in self
                .plan
                .settings
                .bands
                .iter()
                .zip(&mut self.bands)
                .zip(&self.plan.controls)
            {
                if !b.on {
                    continue;
                }
                if b.is_dynamic() {
                    if b.external
                        && let Some((sc_l, sc_r)) = sc
                    {
                        for k in 0..len {
                            let key = match (sc_l.get(i + k), sc_r.get(i + k)) {
                                (Some(&sl), Some(&sr)) => (clean(sl) as f64 + clean(sr) as f64) * 0.5,
                                _ => pick(b.place, [in_l_buf[k], in_r_buf[k]]),
                            };
                            let y = state.detector.run(c, key);
                            state.env.feed(c.times, y);
                        }
                    } else {
                        for k in 0..len {
                            let key = pick(b.place, [in_l_buf[k], in_r_buf[k]]);
                            let y = state.detector.run(c, key);
                            state.env.feed(c.times, y);
                        }
                    }
                }
                let next = matches!(b.place, Place::Mid | Place::Side);
                if ms != next {
                    let scale = if next { 0.5 } else { 1.0 };
                    for k in 0..len {
                        let a = xl[k];
                        let d = xr[k];
                        xl[k] = (a + d) * scale;
                        xr[k] = (a - d) * scale;
                    }
                    ms = next;
                }
                match b.place {
                    Place::Stereo => state.cascade.run_chunk_stereo(xl, xr),
                    Place::Left | Place::Mid => state.cascade.run_chunk_mono(0, xl),
                    Place::Right | Place::Side => state.cascade.run_chunk_mono(1, xr),
                }
            }
            if ms {
                for k in 0..len {
                    let a = xl[k];
                    let d = xr[k];
                    xl[k] = a + d;
                    xr[k] = a - d;
                }
            }
            if self.gain == self.plan.output {
                let [g0, g1] = self.gain;
                if g0 == 1.0 && g1 == 1.0 {
                    for k in 0..len {
                        l[i + k] = clean(xl[k] as f32);
                        r[i + k] = clean(xr[k] as f32);
                    }
                } else {
                    for k in 0..len {
                        l[i + k] = clean((xl[k] * g0) as f32);
                        r[i + k] = clean((xr[k] * g1) as f32);
                    }
                }
            } else {
                let [t0, t1] = self.plan.output;
                let [mut g0, mut g1] = self.gain;
                for k in 0..len {
                    g0 += (t0 - g0) * 0.002;
                    g1 += (t1 - g1) * 0.002;
                    l[i + k] = clean((xl[k] * g0) as f32);
                    r[i + k] = clean((xr[k] * g1) as f32);
                }
                self.gain = [g0, g1];
            }
            i += len;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::eq::{Band, Mode, Shape};

    fn plan(place: Place, gain: f64) -> Prepared {
        let f = Filter {
            gain,
            ..Filter::default()
        };
        Prepared::new(
            Settings {
                bands: vec![Band {
                    place,
                    f,
                    ..Band::default()
                }],
                ..Settings::default()
            },
            48000.,
        )
    }

    #[test]
    fn switching_to_linear_removes_static_gain_from_dynamic_iir_immediately() {
        let mut a = plan(Place::Stereo, 12.);
        a.settings.bands[0].dynamic = true;
        a.settings.bands[0].range = -3.;
        let mut s = a.settings.clone();
        let mut e = Engine::new(a);
        e.process(&mut [0.; 17], &mut [0.; 17]);
        s.mode = Mode::LinearPhase;
        e.install(&mut Prepared::new(s, 48000.));
        e.process(&mut [0.], &mut [0.]);
        assert_eq!(e.bands[0].cascade.filter.unwrap().gain, 0.);
    }

    #[test]
    fn smoothed_output_invert_pan_and_auto_gain() {
        let mut s = Settings {
            output: 6.020599913279624,
            pan: 1.,
            invert: true,
            ..Settings::default()
        };
        let mut e = Engine::new(Prepared::new(s.clone(), 48000.));
        let mut l = [1.; 500];
        let mut r = l;
        e.process(&mut l, &mut r);
        for (i, (a, b)) in l.iter().zip(&r).enumerate() {
            let rem = 0.998f64.powi(i as i32 + 1);
            assert!((*a as f64 - rem).abs() < 1e-6);
            assert!((*b as f64 - (-2. + 3. * rem)).abs() < 1e-6);
        }
        s.pan = -1.;
        s.invert = false;
        s.output = 0.;
        s.auto_gain = true;
        s.bands.push(Band {
            f: Filter {
                shape: Shape::LowShelf,
                hz: 20. * 1000f64.sqrt(),
                gain: 12.,
                ..Filter::default()
            },
            ..Band::default()
        });
        let target = output(&s);
        assert!((target[0] - amp(-6.)).abs() < 1e-10);
        assert_eq!(target[1], 0.);
    }

    #[test]
    fn listen_uses_first_active_key_on_delayed_dry_audio() {
        let disabled = Band {
            on: false,
            solo: true,
            ..Band::default()
        };
        let band = Band {
            on: true,
            sc_free: true,
            sc_lo: 400.,
            sc_hi: 4000.,
            ..disabled
        };
        let second = Band {
            on: true,
            f: Filter {
                shape: Shape::TiltShelf,
                gain: 24.,
                ..Filter::default()
            },
            ..disabled
        };
        let s = Settings {
            bands: vec![disabled, band, second],
            mode: Mode::LinearPhase,
            resolution: 0,
            ..Settings::default()
        };
        let mut e = Engine::new(Prepared::new(s, 48000.));
        let mut l = [0.; 2304];
        l[0] = 1.;
        let mut r = [0.; 2304];
        e.process(&mut l, &mut r);
        assert!(l[..2048].iter().chain(&r).all(|x| *x == 0.));
        let mut a = Cascade::default();
        let mut b = Cascade::default();
        a.update(
            Filter {
                shape: Shape::LowCut,
                hz: 400.,
                ..Filter::default()
            },
            1.,
            48000.,
        );
        b.update(
            Filter {
                shape: Shape::HighCut,
                hz: 4000.,
                ..Filter::default()
            },
            1.,
            48000.,
        );
        for (i, y) in l[2048..].iter().enumerate() {
            let input = if i == 0 { 1. } else { 0. };
            assert_eq!(b.run(0, a.run(0, input)) as f32, *y);
        }
    }

    #[test]
    fn routing() {
        for place in [Place::Left, Place::Right, Place::Mid, Place::Side] {
            let mut e = Engine::new(plan(place, 12.));
            let (mut l, mut r) = ([0.; 256], [0.; 256]);
            l[0] = 1.;
            r[0] = 0.5;
            e.process(&mut l, &mut r);
            let mut energy = 0.;
            for (&l, &r) in l[1..].iter().zip(&r[1..]) {
                let unaffected = match place {
                    Place::Left => r,
                    Place::Right => l,
                    Place::Mid => l - r,
                    Place::Side => l + r,
                    _ => unreachable!(),
                };
                assert!(unaffected.abs() < 1e-6);
                energy += l * l + r * r;
            }
            assert!(energy > 0.01);
        }
    }

    #[test]
    fn glide_and_jump() {
        let mut e = Engine::new(plan(Place::Stereo, 0.));
        e.process(&mut [0.; 32], &mut [0.; 32]);
        let mut p = plan(Place::Stereo, 12.);
        p.settings.bands[0].f.hz = 4000.;
        p.settings.bands[0].f.q = 4.;
        e.install(&mut p);
        let mut prev = 0.;
        for i in 1..=200 {
            e.process(&mut [0.; 32], &mut [0.; 32]);
            let f = e.bands[0].cascade.filter.unwrap();
            assert!((prev..=prev + 0.65).contains(&f.gain));
            if i == 18 {
                let t = 1. - (-1f64).exp();
                assert!((f.gain - 12. * t).abs() < 1e-10);
                assert!((f.q - 4f64.powf(t)).abs() < 1e-10);
                assert!((f.hz - 1000. * f.q).abs() < 1e-8);
            }
            prev = f.gain;
        }
        assert_eq!(prev, 12.);
        p.settings.bands[0].f.shape = Shape::Notch;
        e.install(&mut p);
        e.process(&mut [0.], &mut [0.]);
        assert_eq!(e.bands[0].cascade.filter.unwrap().gain, 0.);
    }

    #[test]
    fn natural_phase_is_identical_and_bad_samples_are_silent() {
        let mut p = plan(Place::Stereo, 6.);
        p.settings.mode = Mode::NaturalPhase;
        let mut e = Engine::new(p);
        let mut a = [f32::NAN, f32::INFINITY, f32::from_bits(1), 1., 0.];
        let mut b = a;
        e.process(&mut a, &mut [0.; 5]);
        Engine::new(plan(Place::Stereo, 6.)).process(&mut b, &mut [0.; 5]);
        assert_eq!(a, b);
        assert_eq!(a[..3], [0.; 3]);
    }

    #[test]
    fn chunked_iir_matches_scalar_reference_bit_for_bit() {
        let s = Settings {
            bands: vec![
                Band {
                    f: Filter {
                        shape: Shape::LowCut,
                        hz: 75.,
                        slope: 12.,
                        q: 1.,
                        gain: 0.,
                    },
                    place: Place::Stereo,
                    ..Band::default()
                },
                Band {
                    f: Filter {
                        shape: Shape::Bell,
                        hz: 1200.,
                        gain: 4.5,
                        q: 1.4,
                        ..Filter::default()
                    },
                    place: Place::Mid,
                    ..Band::default()
                },
                Band {
                    f: Filter {
                        shape: Shape::HighShelf,
                        hz: 6000.,
                        gain: -3.0,
                        q: 0.9,
                        ..Filter::default()
                    },
                    place: Place::Side,
                    ..Band::default()
                },
                Band {
                    f: Filter {
                        shape: Shape::Bell,
                        hz: 3200.,
                        gain: 2.0,
                        q: 1.8,
                        ..Filter::default()
                    },
                    place: Place::Left,
                    dynamic: true,
                    range: -6.0,
                    threshold: -18.0,
                    auto: false,
                    external: true,
                    ..Band::default()
                },
                Band {
                    f: Filter {
                        shape: Shape::Notch,
                        hz: 440.,
                        q: 4.0,
                        ..Filter::default()
                    },
                    place: Place::Right,
                    ..Band::default()
                },
            ],
            output: 1.5,
            pan: -0.2,
            ..Settings::default()
        };

        let mut fast = Engine::new(Prepared::new(s.clone(), 48000.));
        // Force scalar reference path by giving Prepared a 0-effect dummy delay?
        // Instead drive the scalar filter() directly with identical phase & gain rules.
        let mut ref_eng = Engine::new(Prepared::new(s, 48000.));

        let total = 257usize;
        let mut src_l = vec![0.0f32; total];
        let mut src_r = vec![0.0f32; total];
        let mut sc_l = vec![0.0f32; total];
        let mut sc_r = vec![0.0f32; total];
        for i in 0..total {
            let t = i as f32 / 48000.;
            src_l[i] =
                0.4 * (t * 440. * std::f32::consts::TAU).sin() + 0.25 * (t * 3200. * std::f32::consts::TAU).sin();
            src_r[i] =
                0.35 * (t * 660. * std::f32::consts::TAU).sin() - 0.2 * (t * 6000. * std::f32::consts::TAU).sin();
            sc_l[i] = 0.5 * (t * 3200. * std::f32::consts::TAU).sin();
            sc_r[i] = 0.5 * (t * 3200. * std::f32::consts::TAU).cos();
        }
        src_l[41] = f32::NAN;
        src_r[99] = f32::INFINITY;

        let mut fast_l = src_l.clone();
        let mut fast_r = src_r.clone();
        let mut ref_l = src_l.clone();
        let mut ref_r = src_r.clone();

        // Feed irregular block sizes across chunk boundaries.
        let mut pos = 0;
        for blk in [1, 7, 17, 31, 32, 33, 64, 72] {
            let end = (pos + blk).min(total);
            fast.process_with_sidechain(
                &mut fast_l[pos..end],
                &mut fast_r[pos..end],
                Some((&sc_l[pos..end], &sc_r[pos..end])),
            );
            for i in pos..end {
                let sc = Some((clean(sc_l[i]) as f64 + clean(sc_r[i]) as f64) * 0.5);
                let dry = [clean(ref_l[i]) as f64, clean(ref_r[i]) as f64];
                if ref_eng.phase == 0 {
                    ref_eng.update();
                }
                ref_eng.phase = (ref_eng.phase + 1) % CHUNK;
                let mut y = ref_eng.filter(dry, sc);
                for (c, v) in y.iter_mut().enumerate() {
                    ref_eng.gain[c] += (ref_eng.plan.output[c] - ref_eng.gain[c]) * 0.002;
                    *v *= ref_eng.gain[c];
                }
                ref_l[i] = clean(y[0] as f32);
                ref_r[i] = clean(y[1] as f32);
            }
            pos = end;
        }
        assert_eq!(pos, total);
        assert_eq!(fast_l, ref_l);
        assert_eq!(fast_r, ref_r);
    }
}
