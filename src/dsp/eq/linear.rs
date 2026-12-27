//! Zero-phase FIR matrix. The delay lines belong to the stream, so both sides
//! of an edit crossfade can use the same spectra, even midway through a block.
//! The IR Loader's convolver supplies the FFT packing and the vector loops.
use super::{Mode, Place, Settings, runtime::Frame};
use crate::dsp::convolver::{cached_fft, cmac_batch, fir_add, has_avx2_fma, merge_soa};
use rustfft::{
    Fft, FftPlanner,
    num_complex::{Complex32 as C, Complex64},
};
use std::{f64::consts::PI, mem, ops::Range, sync::Arc};

const HEAD: usize = 128;
const FADE: usize = 2048;
/// Samples processed at once, the block of the shortest stage.
const CHUNK: usize = 64;
/// Most partitions multiplied in one pass over the bins.
const BATCH: usize = 8;
/// A new kernel builds its blocks over this many samples, up to a multiple of
/// it, and is not heard before. That delays the crossfade, never the audio.
const GRID: usize = 128;
// Block size of each FFT stage, and the most partitions any FIR length
// gives it (eq-phase-modes.md §2.3).
const STAGES: [(usize, usize); 3] = [(64, 14), (512, 30), (4096, 14)];

impl Settings {
    /// FIR length, zero in both IIR modes.
    pub fn fir_len(&self) -> usize {
        if self.mode == Mode::LinearPhase {
            4096 << self.resolution.min(4)
        } else {
            0
        }
    }
}

fn impulses(s: &Settings, sr: f64) -> Vec<Vec<f32>> {
    let n = s.fir_len();
    let mut mag = vec![[1.; 4]; n / 2 + 1];
    let mut cross = false;
    for b in s.bands.iter().filter(|b| b.on) {
        let h = b.scaled(s.scale).prototype();
        cross |= matches!(b.place, Place::Mid | Place::Side);
        for (i, g) in mag.iter_mut().enumerate() {
            let v = h.magnitude((sr * i as f64 / n as f64).max(1.));
            match b.place {
                Place::Stereo => {
                    g[0] *= v;
                    g[1] *= v;
                }
                Place::Left => g[0] *= v,
                Place::Right => g[1] *= v,
                Place::Mid => g[2] *= v,
                Place::Side => g[3] *= v,
            }
        }
    }
    let inverse = FftPlanner::new().plan_fft_inverse(n);
    let mut buf = vec![Complex64::default(); n];
    let mut taps = Vec::new();
    // Main L, main R, R into L, L into R.
    for ch in 0..if cross { 4 } else { 2 } {
        for (i, x) in buf.iter_mut().enumerate() {
            let [l, r, m, d] = mag[i.min(n - i)];
            let v = 0.5 * [l * (m + d), r * (m + d), r * (m - d), l * (m - d)][ch];
            // Even a hundred stacked boosts must not poison an FFT with infinity.
            *x = Complex64::from(if v.is_finite() { v.clamp(-1e20, 1e20) } else { 0. });
        }
        inverse.process(&mut buf);
        taps.push(
            (0..n)
                .map(|i| {
                    let t = (i as f64 + 0.5) / n as f64;
                    let edge = t.min(1. - t);
                    let win = if edge < 0.1 {
                        0.5 - 0.5 * (PI * edge / 0.1).cos()
                    } else {
                        1.
                    };
                    (buf[(i + n / 2) % n].re * win / n as f64) as f32
                })
                .collect(),
        );
    }
    taps
}

/// Taps [start, end) of one uniformly partitioned stage, as eq-phase-modes.md §2.3 lays
/// them out: B = 64, 512, 4096, each stage starting at tap 2B.
fn layout(len: usize) -> impl Iterator<Item = (usize, usize)> {
    let mut start = HEAD;
    STAGES.into_iter().map_while(move |(b, _)| {
        (start < len).then(|| {
            let end = if 32 * b < len && 8 * b <= 16384 { 16 * b } else { len };
            (mem::replace(&mut start, end), end)
        })
    })
}

fn transform(plan: &dyn Fft<f32>, buf: &mut [C], scratch: &mut [C]) {
    #[cfg(test)]
    tests::FFT_POINTS.with(|n| n.set(n.get() + buf.len()));
    plan.process_with_scratch(buf, scratch);
}

/// Half spectra in split real and imaginary arrays, one row after another.
struct Spectra {
    re: Vec<f32>,
    im: Vec<f32>,
}

impl Spectra {
    fn new(len: usize) -> Self {
        Self {
            re: vec![0.; len],
            im: vec![0.; len],
        }
    }
}

fn split(z: &[C], re: &mut [f32], im: &mut [f32]) {
    for (z, (re, im)) in z.iter().zip(re.iter_mut().zip(im)) {
        (*re, *im) = (z.re, z.im);
    }
}

/// Overlap-save history for a single partition size. All resolutions keep
/// the largest history so increasing resolution also preserves the tail.
///
/// A stage starts at tap 2B, so an input block is complete one block before
/// the first output that needs it. Its transform and every kernel's products
/// for the next output block are spread over that block (eq-phase-modes.md
/// §2.3), so no single callback does a whole block's work.
struct Stage {
    b: usize,
    /// Floats per half spectrum: `b + 1` bins, padded for AVX2.
    stride: usize,
    /// The last two blocks of each channel.
    input: [Vec<f32>; 2],
    /// The newest block's transforms in progress. One per channel: rounding noise of a loud
    /// channel must not enter a quiet one, where a kernel could boost it.
    frame: [Vec<C>; 2],
    /// A kernel's packed inverse transform.
    pack: Vec<C>,
    /// Input spectra per channel, `slots` rows.
    spectra: [Spectra; 2],
    slots: usize,
    cursor: usize,
    /// Channels of the newest block transformed so far.
    transformed: usize,
    forward: Arc<dyn Fft<f32>>,
    inverse: Arc<dyn Fft<f32>>,
    scratch: Vec<C>,
    avx2: bool,
}

impl Stage {
    fn new((b, parts): (usize, usize)) -> Self {
        let (forward, inverse) = cached_fft(2 * b);
        let scratch = vec![C::default(); forward.get_inplace_scratch_len().max(inverse.get_inplace_scratch_len())];
        let stride = (b + 1).next_multiple_of(8);
        // One more than the partitions: a kernel that arrives midway
        // through a block also needs the block before the newest.
        let slots = parts + 1;
        Self {
            b,
            stride,
            input: std::array::from_fn(|_| vec![0.; 2 * b]),
            frame: std::array::from_fn(|_| vec![C::default(); 2 * b]),
            pack: vec![C::default(); 2 * b],
            spectra: std::array::from_fn(|_| Spectra::new(slots * stride)),
            slots,
            cursor: 0,
            transformed: 2,
            forward,
            inverse,
            scratch,
            avx2: has_avx2_fma(),
        }
    }

    fn transform_step(&mut self) {
        let ch = self.transformed;
        let frame = &mut self.frame[ch];
        transform(&*self.forward, frame, &mut self.scratch);
        let (row, x) = (self.cursor * self.stride, &mut self.spectra[ch]);
        split(&frame[..=self.b], &mut x.re[row..], &mut x.im[row..]);
        self.transformed += 1;
    }

    /// Runs the steps that are due by the block's sample `end`: the newest block's transforms
    /// in the first eighth of the block, then the kernels' in order. A kernel that is catching
    /// up follows its own schedule.
    fn work(&mut self, end: usize, mut kernels: [Option<&mut Partitions>; 3]) {
        // Away from multiples of GRID, where a kernel that catches up does its transform.
        for (ch, at) in [3, 5].into_iter().enumerate() {
            if self.transformed == ch && end * 64 >= at * self.b {
                self.transform_step();
            }
        }
        let regular = || kernels.iter().flatten().filter(|p| p.catch_up.is_none());
        let total = regular().map(|p| p.steps()).sum::<usize>();
        let done = regular().map(|p| p.step).sum::<usize>();
        let start = self.b / 8;
        let mut due = (end.saturating_sub(start) * total / (self.b - start)).saturating_sub(done);
        for p in kernels.iter_mut().flatten() {
            if let Some(span) = p.catch_up.clone() {
                p.catch_up(self, span, end);
            } else {
                let n = due.min(p.steps() - p.step);
                p.advance(self, n, false);
                due -= n;
            }
        }
    }

    /// Takes the block's samples from `start` on.
    fn push(&mut self, start: usize, x: &[[f32; CHUNK]; 2], n: usize, kernels: [Option<&mut Partitions>; 3]) {
        let end = start + n;
        for (input, x) in self.input.iter_mut().zip(x) {
            input[self.b + start..self.b + end].copy_from_slice(&x[..n]);
        }
        if end < self.b {
            return;
        }
        self.cursor = (self.cursor + self.slots - 1) % self.slots;
        for (frame, input) in self.frame.iter_mut().zip(&mut self.input) {
            for (z, x) in frame.iter_mut().zip(&*input) {
                *z = C::from(*x);
            }
            input.copy_within(self.b.., 0);
        }
        self.transformed = 0;
        for p in kernels.into_iter().flatten() {
            mem::swap(&mut p.out, &mut p.next);
            p.step = 0;
            p.catch_up = None;
        }
    }
}

struct Partitions {
    /// One per path, consecutive frequency responses of B-tap partitions.
    coeff: Vec<Spectra>,
    parts: usize,
    sum: [Spectra; 2],
    /// Output of the block in progress, and of the next one being built.
    out: [Vec<f32>; 2],
    next: [Vec<f32>; 2],
    /// Steps done towards `next`: one per partition, then the inverse transform.
    step: usize,
    /// Set in a kernel that started midway through the block: the samples its steps are spread
    /// over. They build `next` if that ends with the block, `out` if it ends before.
    catch_up: Option<Range<usize>>,
}

impl Partitions {
    fn new(stage: &mut Stage, taps: &[Vec<f32>], (start, end): (usize, usize)) -> Self {
        let (b, stride) = (stage.b, stage.stride);
        let parts = (end - start).div_ceil(b);
        let coeff = taps
            .iter()
            .map(|h| {
                let mut freq = Spectra::new(parts * stride);
                let rows = freq.re.chunks_exact_mut(stride).zip(freq.im.chunks_exact_mut(stride));
                for (i, (re, im)) in rows.enumerate() {
                    let from = start + i * b;
                    stage.pack.fill(C::default());
                    for (v, x) in stage.pack.iter_mut().zip(&h[from..(from + b).min(end)]) {
                        *v = C::from(*x / (2 * b) as f32);
                    }
                    transform(&*stage.forward, &mut stage.pack, &mut stage.scratch);
                    split(&stage.pack[..=b], re, im);
                }
                freq
            })
            .collect();
        Self {
            coeff,
            parts,
            sum: std::array::from_fn(|_| Spectra::new(stride)),
            out: std::array::from_fn(|_| vec![0.; b]),
            next: std::array::from_fn(|_| vec![0.; b]),
            step: 0,
            catch_up: None,
        }
    }

    fn steps(&self) -> usize {
        self.parts + 1
    }

    /// Accumulates `parts` against the blocks `age` blocks older than
    /// they use for the next output block.
    fn accumulate(&mut self, stage: &Stage, parts: Range<usize>, age: usize) {
        #[cfg(test)]
        tests::PRODUCTS.with(|n| n.set(n.get() + parts.len() * stage.b * self.coeff.len()));
        for first in parts.clone().step_by(BATCH) {
            let count = BATCH.min(parts.end - first);
            let mut rows = [0; BATCH];
            for (i, row) in rows[..count].iter_mut().enumerate() {
                *row = (stage.cursor + first + i + age) % stage.slots * stage.stride;
            }
            for (path, h) in self.coeff.iter().enumerate() {
                let dst = path % 2;
                let x = &stage.spectra[if path < 2 { dst } else { 1 - dst }];
                let sum = &mut self.sum[dst];
                cmac_batch(
                    stage.avx2,
                    stage.stride,
                    &rows[..count],
                    first * stage.stride,
                    &x.re,
                    &x.im,
                    &h.re,
                    &h.im,
                    &mut sum.re,
                    &mut sum.im,
                );
            }
        }
    }

    fn finish(&mut self, stage: &mut Stage, current: bool) {
        let [l, r] = &mut self.sum;
        merge_soa(&l.re, &l.im, &r.re, &r.im, stage.b, &mut stage.pack);
        transform(&*stage.inverse, &mut stage.pack, &mut stage.scratch);
        let [out_l, out_r] = if current { &mut self.out } else { &mut self.next };
        for (z, (l, r)) in stage.pack[stage.b..].iter().zip(out_l.iter_mut().zip(out_r)) {
            (*l, *r) = (z.re, z.im);
        }
        for sum in [l, r] {
            sum.re.fill(0.);
            sum.im.fill(0.);
        }
    }

    /// Does the next `n` steps for the next output block, or for the `current` one.
    fn advance(&mut self, stage: &mut Stage, n: usize, current: bool) {
        // The next output needs the newest block, ready an eighth into this one. No step is due
        // before that.
        debug_assert!(n == 0 || current || stage.transformed == 2);
        let end = self.step + n;
        if self.step < end.min(self.parts) {
            self.accumulate(stage, self.step..end.min(self.parts), usize::from(current));
        }
        if self.step < end && end > self.parts {
            self.finish(stage, current);
        }
        self.step = end;
    }

    /// Does the steps of `span` that are due by the block's sample `end`.
    fn catch_up(&mut self, stage: &mut Stage, span: Range<usize>, end: usize) {
        let current = span.end < stage.b;
        // A long span keeps clear of the end of the block, where the other kernels do theirs.
        let len = (span.len() - GRID).max(GRID);
        let due = ((end - span.start) * self.steps() / len).min(self.steps());
        self.advance(stage, due - self.step, current);
        if current && end == span.end {
            self.step = 0;
            self.catch_up = Some(end..stage.b);
        }
    }
}

#[derive(Default)]
struct Kernel {
    /// The first taps of each path, last tap first.
    head: Vec<Vec<f32>>,
    parts: Vec<Partitions>,
}

impl Kernel {
    /// Starts the work of a new kernel, GRID samples before it is heard.
    fn start(&mut self, pos: usize) {
        for (p, (b, _)) in self.parts.iter_mut().zip(STAGES) {
            // A stage with blocks this short is ready after a regular one.
            p.catch_up = (b > GRID).then(|| pos % b..pos % b + GRID);
        }
    }

    fn output(&self, input: &Input, n: usize) -> [[f32; CHUNK]; 2] {
        let mut y = [[0.; CHUNK]; 2];
        for (path, taps) in self.head.iter().enumerate() {
            let src = if path < 2 { path } else { 3 - path };
            // From the oldest sample the block's first output needs.
            fir_add(input.avx2, taps, &input.head[src][1..], &mut y[path % 2][..n]);
        }
        for (p, s) in self.parts.iter().zip(&input.stages) {
            let start = input.pos % s.b;
            for (y, out) in y.iter_mut().zip(&p.out) {
                for (v, x) in y[..n].iter_mut().zip(&out[start..]) {
                    *v += x;
                }
            }
        }
        y
    }
}

/// The stream's history, which outlives every edit.
struct Input {
    /// The last HEAD samples of each channel, then the chunk in progress.
    head: [[f32; HEAD + CHUNK]; 2],
    stages: Vec<Stage>,
    /// Samples into the longest stage's block. The other stages' blocks divide it.
    pos: usize,
    avx2: bool,
}

pub(super) struct Linear {
    input: Input,
    current: Kernel,
    /// Fades out while `current` fades in.
    previous: Kernel,
    /// The latest edit until its fade starts. After that, the last kernel faded out.
    next: Kernel,
    /// Samples until `next` is ready and heard. It is built in the last GRID of them.
    wait: usize,
    fade: usize,
}

impl Linear {
    pub fn new(s: &Settings, sr: f64) -> Self {
        Self::from_taps(&impulses(s, sr))
    }

    fn from_taps(taps: &[Vec<f32>]) -> Self {
        let mut stages: Vec<_> = STAGES.map(Stage::new).into();
        let parts = stages
            .iter_mut()
            .zip(layout(taps[0].len()))
            .map(|(stage, span)| Partitions::new(stage, taps, span))
            .collect();
        let head = taps.iter().map(|h| h[..HEAD].iter().rev().copied().collect()).collect();
        Self {
            input: Input {
                head: [[0.; HEAD + CHUNK]; 2],
                stages,
                pos: 0,
                avx2: has_avx2_fma(),
            },
            current: Kernel { head, parts },
            previous: Kernel::default(),
            next: Kernel::default(),
            wait: 0,
            fade: FADE,
        }
    }

    /// Takes over the stream. The old kernels play on, a running fade included, while the new
    /// one's blocks are built. An edit of `old` that is not heard yet is dropped.
    pub fn inherit(&mut self, old: &mut Self) {
        mem::swap(&mut self.next, &mut self.current);
        mem::swap(&mut self.current, &mut old.current);
        mem::swap(&mut self.previous, &mut old.previous);
        mem::swap(&mut self.input, &mut old.input);
        self.fade = old.fade;
        // A fade starts and ends on the grid, so the next can start right as this one ends.
        let start = self.input.pos.next_multiple_of(GRID) - self.input.pos;
        self.wait = (start + GRID).max(FADE - self.fade);
    }

    /// Whether an edit can come now: at the end of a fade, so that it is a fresh one, and
    /// not while the last one is being built.
    pub fn ready(&self) -> bool {
        (self.wait == 0 || self.wait > GRID) && FADE - self.fade <= 2 * GRID
    }

    pub fn process(&mut self, mut x: &mut [Frame]) {
        while !x.is_empty() {
            // Never cross a block of the shortest stage: every block then starts with a chunk.
            let n = x.len().min(CHUNK - self.input.pos % CHUNK);
            let (chunk, rest) = x.split_at_mut(n);
            self.process_chunk(chunk);
            x = rest;
        }
    }

    fn process_chunk(&mut self, frames: &mut [Frame]) {
        let n = frames.len();
        let mut x = [[0f32; CHUNK]; 2];
        for (ch, (x, head)) in x.iter_mut().zip(&mut self.input.head).enumerate() {
            for (v, f) in x.iter_mut().zip(&*frames) {
                *v = f[ch] as f32;
            }
            head[HEAD..HEAD + n].copy_from_slice(&x[..n]);
        }
        if self.wait == GRID {
            self.next.start(self.input.pos);
        }
        let (building, fading) = ((1..=GRID).contains(&self.wait), self.fade < FADE);
        for (i, stage) in self.input.stages.iter_mut().enumerate() {
            let start = self.input.pos % stage.b;
            let current = self.current.parts.get_mut(i);
            let previous = self.previous.parts.get_mut(i).filter(|_| fading);
            let next = self.next.parts.get_mut(i).filter(|_| building);
            stage.work(start + n, [current, previous, next]);
        }
        let mut y = self.current.output(&self.input, n);
        if fading {
            let old = self.previous.output(&self.input, n);
            for (y, old) in y.iter_mut().zip(&old) {
                for (i, (v, a)) in y[..n].iter_mut().zip(old).enumerate() {
                    let t = (self.fade + i) as f32 / FADE as f32;
                    *v = a + (*v - a) * t;
                }
            }
            self.fade += n;
        }
        for (i, stage) in self.input.stages.iter_mut().enumerate() {
            let start = self.input.pos % stage.b;
            let current = self.current.parts.get_mut(i);
            let previous = self.previous.parts.get_mut(i).filter(|_| fading);
            let next = self.next.parts.get_mut(i).filter(|_| building);
            stage.push(start, &x, n, [current, previous, next]);
        }
        for head in &mut self.input.head {
            head.copy_within(n..HEAD + n, 0);
        }
        self.input.pos = (self.input.pos + n) % STAGES[2].0;
        if self.wait > 0 {
            self.wait -= n;
            if self.wait == 0 {
                mem::swap(&mut self.previous, &mut self.current);
                mem::swap(&mut self.current, &mut self.next);
                self.fade = 0;
            }
        }
        for (i, f) in frames.iter_mut().enumerate() {
            *f = [y[0][i], y[1][i]].map(f64::from);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::eq::{Band, Engine, Filter, Prepared, Shape};
    use std::cell::Cell;
    use std::f64::consts::TAU;

    thread_local! {
        /// FFT points transformed on this thread, for the work bounds below.
        pub(super) static FFT_POINTS: Cell<usize> = const { Cell::new(0) };
        /// Bins multiplied on this thread.
        pub(super) static PRODUCTS: Cell<usize> = const { Cell::new(0) };
    }

    fn settings() -> Settings {
        Settings {
            mode: Mode::LinearPhase,
            resolution: 0,
            bands: vec![Band {
                f: Filter {
                    gain: 9.,
                    hz: 1500.,
                    ..Filter::default()
                },
                ..Band::default()
            }],
            ..Settings::default()
        }
    }

    fn impulse(s: Settings) -> Vec<f32> {
        let mut y = vec![0.; 4096];
        y[0] = 1.;
        let mut e = Engine::new(Prepared::new(s, 48000.));
        e.process(&mut y, &mut [0.; 4096]);
        y
    }

    #[test]
    fn symmetry_delay_and_magnitude() {
        let mut s = settings();
        let y = impulse(s.clone());
        assert_eq!(y.iter().position(|v| *v > 1.), Some(2048));
        for k in 1..2048 {
            assert!((y[2048 - k] - y[2048 + k]).abs() < 1e-6);
        }
        s.mode = Mode::ZeroLatency;
        let z = impulse(s);
        for hz in [100., 750., 1500., 3000., 18000.] {
            let mag = |ir: &[f32]| {
                ir.iter()
                    .enumerate()
                    .map(|(i, x)| Complex64::from_polar(*x as f64, TAU * i as f64 * hz / 48000.))
                    .sum::<Complex64>()
                    .norm()
            };
            assert!((mag(&y) - mag(&z)).abs() < 0.005);
        }
    }

    #[test]
    fn cross_matrix_and_history() {
        let mut s = settings();
        s.bands[0].place = Place::Mid;
        let mut y = [0.; 4096];
        let mut r = y;
        y[0] = 1.;
        let mut e = Engine::new(Prepared::new(s.clone(), 48000.));
        e.process(&mut y, &mut r);
        assert!(r[2048] > 0.01);
        for i in 0..4096 {
            assert!((y[i] - r[i] - if i == 2048 { 1. } else { 0. }).abs() < 1e-6);
        }

        // Start a fade partway through every partition. At Medium the fade
        // ends before any newly supplied input could reach the centre tap.
        s.resolution = 1;
        s.bands.clear();
        let mut e = Engine::new(Prepared::new(s.clone(), 48000.));
        e.process(&mut [1.; 8911], &mut [1.; 8911]);
        s.bands.push(Band {
            f: Filter {
                shape: Shape::LowShelf,
                gain: 6.020599913279624,
                ..Filter::default()
            },
            ..Band::default()
        });
        let mut edit = Prepared::new(s, 48000.);
        let ready = GRID + 8911usize.next_multiple_of(GRID) - 8911;
        e.install(&mut edit);
        let mut l = [1.; 5000];
        e.process(&mut l, &mut [1.; 5000]);
        for (i, x) in l.iter().enumerate() {
            let expected = 1. + i.saturating_sub(ready).min(FADE) as f32 / FADE as f32;
            assert!((x - expected).abs() < 1e-4, "sample {i}, {x} expected {expected}");
        }
    }

    #[test]
    fn latency_includes_hq_and_bypass() {
        let mut s = settings();
        s.bands[0].dynamic = true;
        s.bands[0].range = -3.;
        s.bands[0].spectral = true;
        s.spectral_hq = true;
        s.bypass = true;
        for resolution in 0..5 {
            s.resolution = resolution;
            let plan = Prepared::new(s.clone(), 48000.);
            let n = (2048 << resolution) + 1024;
            assert_eq!(plan.latency_samples(), n);
            let mut l = vec![0.; n + 1];
            l[0] = 1.;
            let mut r = l.clone();
            Engine::new(plan).process(&mut l, &mut r);
            assert_eq!(l[n], 1.);
            assert!(l[..n].iter().all(|v| *v == 0.));
        }
    }

    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 40) as f32 / (1u64 << 23) as f32 - 1.
            })
            .collect()
    }

    /// Exact linear convolution in f64, through one large FFT.
    fn convolve(x: &[f32], h: &[f32]) -> Vec<f64> {
        let n = (x.len() + h.len()).next_power_of_two();
        let mut planner = FftPlanner::new();
        let mut spectrum = |v: &[f32]| {
            let mut buf: Vec<Complex64> = v.iter().map(|&s| Complex64::from(f64::from(s))).collect();
            buf.resize(n, Complex64::default());
            planner.plan_fft_forward(n).process(&mut buf);
            buf
        };
        let (a, b) = (spectrum(x), spectrum(h));
        let mut y: Vec<_> = a.iter().zip(&b).map(|(a, b)| a * b).collect();
        planner.plan_fft_inverse(n).process(&mut y);
        y.iter().take(x.len()).map(|z| z.re / n as f64).collect()
    }

    /// What `taps` (main L, main R, R into L, L into R) make of the stereo input.
    fn reference(taps: &[Vec<f32>], x: &[Vec<f32>; 2]) -> [Vec<f64>; 2] {
        std::array::from_fn(|dst| {
            let mut y = convolve(&x[dst], &taps[dst]);
            if let Some(h) = taps.get(dst + 2) {
                for (v, c) in y.iter_mut().zip(convolve(&x[1 - dst], h)) {
                    *v += c;
                }
            }
            y
        })
    }

    fn matrix(resolution: usize) -> [Settings; 2] {
        let mut s = settings();
        s.resolution = resolution;
        s.bands.push(Band {
            place: Place::Mid,
            f: Filter {
                shape: Shape::HighShelf,
                gain: -6.,
                hz: 300.,
                ..Filter::default()
            },
            ..Band::default()
        });
        let mut edit = s.clone();
        edit.bands[0].f.gain = -4.;
        edit.bands[1].place = Place::Side;
        [s, edit]
    }

    #[test]
    fn spread_convolver_matches_direct_convolution() {
        for resolution in 0..5 {
            let [a, b] = matrix(resolution);
            let len = a.fir_len();
            // Install the edit midway through a block of every stage.
            let edit = len + 3 * 4096 + 1000;
            let n = edit + len + 2 * 4096;
            let x = [noise(n, 1), noise(n, 2)];
            let (ta, tb) = (impulses(&a, 48000.), impulses(&b, 48000.));
            let (ya, yb) = (reference(&ta, &x), reference(&tb, &x));
            let mut linear = Linear::new(&a, 48000.);
            let (mut worst, mut fade) = (0f64, 0);
            for i in 0..n {
                if i == edit {
                    let mut next = Linear::new(&b, 48000.);
                    next.inherit(&mut linear);
                    linear = next;
                    fade = edit + linear.wait;
                }
                let mut y = [[f64::from(x[0][i]), f64::from(x[1][i])]];
                linear.process(&mut y);
                let t = (i.saturating_sub(fade) as f64 / FADE as f64).min(1.);
                for ch in 0..2 {
                    let expected = if i < edit {
                        ya[ch][i]
                    } else {
                        ya[ch][i] + (yb[ch][i] - ya[ch][i]) * t
                    };
                    worst = worst.max((y[0][ch] - expected).abs());
                }
            }
            assert!(worst < 2e-5, "resolution {resolution}: {worst}");
        }
    }

    #[test]
    fn no_callback_does_a_whole_partition() {
        // Maximum resolution, four paths, 64-sample callbacks at any alignment.
        let taps = matrix(4).map(|s| impulses(&s, 48000.));
        let mut linear = Linear::from_taps(&taps[0]);
        let mut work = Vec::new();
        let run = |linear: &mut Linear, n: usize, work: &mut Vec<[usize; 2]>| {
            for _ in 0..n {
                FFT_POINTS.set(0);
                PRODUCTS.set(0);
                linear.process(&mut [[0.5; 2]]);
                work.push([FFT_POINTS.get(), PRODUCTS.get()]);
            }
        };
        run(&mut linear, 65536, &mut work);
        let steady = work.len();
        // Edits at many places in the blocks, each built while the last one still fades. Every
        // third comes later, so that fades start at other places of the longest block.
        for i in 1..100 {
            let mut next = Linear::from_taps(&taps[i % 2]);
            next.inherit(&mut linear);
            linear = next;
            while !linear.ready() || linear.wait > 0 {
                run(&mut linear, 1, &mut work);
            }
            let pause = if i % 3 == 0 { 3 * GRID } else { 0 };
            run(&mut linear, 37 * i % GRID + pause, &mut work);
        }
        let most = |work: &[[usize; 2]], kind: usize| {
            let sums = work.windows(64).map(|w| w.iter().map(|v| v[kind]).sum::<usize>());
            sums.max().unwrap_or(0)
        };
        let (steady, edits) = work.split_at(steady);
        // One transform of the longest stage per callback, three of the middle one, three blocks
        // of the shortest.
        let short = 3 * 1024 + 3 * 3 * 128;
        assert!(most(steady, 0) <= 8192 + short, "{}", most(steady, 0));
        // The new kernel can add its own to each of them.
        assert!(most(edits, 0) <= 2 * (8192 + short), "{}", most(edits, 0));
        // Picking up an edit takes up to two blocks of every stage: 2 * 14 partitions of the
        // longest alone. At most ten of them may fall into one callback.
        let products = |parts: usize| 4 * (parts * 4096 + 14 * 512 + 3 * 14 * 64);
        assert!(most(edits, 1) <= products(10), "{}", most(edits, 1));
    }

    #[test]
    fn an_edit_before_the_last_one_is_heard_keeps_the_sound() {
        let mut s = settings();
        s.bands.clear();
        let mut linear = Linear::new(&s, 48000.);
        linear.process(&mut [[1.; 2]; 8000]);
        for _ in 0..3 {
            let mut next = Linear::new(&s, 48000.);
            next.inherit(&mut linear);
            linear = next;
            let mut x = [[1.; 2]; 100];
            linear.process(&mut x);
            assert!(linear.wait > 0);
            assert!(x.iter().flatten().all(|v| (v - 1.).abs() < 1e-4));
        }
        let mut x = [[1.; 2]; 8000];
        linear.process(&mut x);
        assert!(x.iter().flatten().all(|v| (v - 1.).abs() < 1e-4));
    }

    /// Small random generator (xorshift), so that a failing seed can be run again.
    struct Random(u64);

    impl Random {
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_add(1).wrapping_mul(0x9e3779b97f4a7c15))
        }

        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 32) as usize * n) >> 32
        }

        /// A value in [-1, 1).
        fn value(&mut self) -> f64 {
            self.below(1 << 24) as f64 / (1 << 23) as f64 - 1.
        }

        fn settings(&mut self, resolution: usize) -> Settings {
            let mut s = settings();
            s.resolution = resolution;
            s.bands.clear();
            let places = [Place::Stereo, Place::Left, Place::Right, Place::Mid, Place::Side];
            // Without Mid and Side bands there are two paths, with them four.
            let places = &places[..[3, 5][self.below(2)]];
            for _ in 0..self.below(6) {
                s.bands.push(Band {
                    place: places[self.below(places.len())],
                    f: Filter {
                        shape: Shape::ALL[self.below(Shape::ALL.len())],
                        gain: 18. * self.value(),
                        hz: 40. * 400f64.powf(0.5 + 0.5 * self.value()),
                        q: 0.7 + 2. * self.value().abs(),
                        ..Filter::default()
                    },
                    ..Band::default()
                });
            }
            s
        }

        /// Stretches of noise, tones, silence, clicks and values that are no sound at all.
        fn signal(&mut self, n: usize) -> Vec<f32> {
            let mut x = Vec::with_capacity(n);
            while x.len() < n {
                let kind = self.below(6);
                let (step, level) = (self.value().abs(), [1., 0.01][self.below(2)]);
                for i in 0..(1 + self.below(6000)).min(n - x.len()) {
                    x.push(match kind {
                        0 | 1 => (level * self.value()) as f32,
                        2 => (level * (step * i as f64).sin()) as f32,
                        3 => 0.,
                        4 => f32::from(u8::from(i % 777 == 0)),
                        _ => [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e-40, 0.5][self.below(5)],
                    });
                }
            }
            x
        }
    }

    /// When each kernel is heard, worked out from the rules alone: a new one starts to fade in
    /// on the grid, one to two GRIDs after it comes and not before the fade that is running
    /// ends. One that comes before the last is heard takes its place.
    struct Model(Vec<(usize, usize)>);

    impl Model {
        fn install(&mut self, at: usize, kernel: usize) {
            while self.0.last().is_some_and(|l| l.0 > at) {
                self.0.pop();
            }
            let free = self.0.last().map_or(0, |l| l.0 + FADE);
            self.0.push((free.max((at.div_ceil(GRID) + 1) * GRID), kernel));
        }
    }

    struct Edit {
        at: usize,
        kernel: usize,
        /// Installs it at once. Otherwise it waits for the engine, as in the device.
        force: bool,
    }

    /// Runs a stream through the engine in blocks of the sizes `block` gives, and compares it
    /// with f64 convolution. Returns the largest error, relative to `scale`.
    fn compare(
        taps: &[Vec<Vec<f32>>],
        x: &[Vec<f32>; 2],
        edits: &[Edit],
        avx2: bool,
        mut block: impl FnMut() -> usize,
    ) -> f64 {
        let plan = |kernel: usize| {
            let mut linear = Linear::from_taps(&taps[kernel]);
            linear.input.avx2 &= avx2;
            for stage in &mut linear.input.stages {
                stage.avx2 &= avx2;
            }
            Prepared::with_linear(linear)
        };
        let clean: [Vec<f32>; 2] = std::array::from_fn(|ch| {
            let audible = |v: &f32| if v.is_normal() { *v } else { 0. };
            x[ch].iter().map(audible).collect()
        });
        let mut y = x.clone();
        let mut e = Engine::new(plan(0));
        let mut model = Model(Vec::new());
        let (mut pos, mut edits, mut slot) = (0, edits.iter().peekable(), None);
        while pos < x[0].len() {
            while let Some(edit) = edits.next_if(|e| e.at <= pos) {
                slot = Some((plan(edit.kernel), edit));
            }
            if let Some((next, edit)) = &mut slot
                && (edit.force || e.ready_for(next))
            {
                e.install(next);
                model.install(pos, edit.kernel);
                slot = None;
            }
            let mut end = (pos + block()).min(x[0].len());
            if let Some(edit) = edits.peek() {
                end = end.min(edit.at);
            }
            let [l, r] = &mut y;
            e.process(&mut l[pos..end], &mut r[pos..end]);
            pos = end;
        }
        let kernels: Vec<_> = taps.iter().map(|t| reference(t, &clean)).collect();
        // Rounding noise of f32 grows with the peak and with the strongest path.
        let gain = |h: &Vec<f32>| h.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
        let (mut worst, mut scale) = (0f64, taps.iter().flatten().map(gain).fold(1., f64::max));
        for ch in 0..2 {
            let mut heard = model.0.iter().peekable();
            let (mut from, mut to, mut start) = (0, 0, 0);
            for i in 0..y[ch].len() {
                if let Some(&(at, kernel)) = heard.next_if(|h| h.0 == i) {
                    (from, to, start) = (to, kernel, at);
                }
                let (a, b) = (kernels[from][ch][i], kernels[to][ch][i]);
                let expected = a + (b - a) * ((i - start) as f64 / FADE as f64).min(1.);
                worst = worst.max((f64::from(y[ch][i]) - expected).abs());
                assert!(y[ch][i].is_finite());
                scale = scale.max(expected.abs());
            }
        }
        worst / scale
    }

    fn random_stream(seed: u64, avx2: bool) -> f64 {
        let mut rng = Random::new(seed);
        let resolution = seed as usize % 5;
        let sr = [44100., 48000., 96000., 192000.][rng.below(4)];
        let taps: Vec<_> = (0..3).map(|_| impulses(&rng.settings(resolution), sr)).collect();
        let n = (4096 << resolution) + 8192 + rng.below(16384);
        let mut x = [rng.signal(n), rng.signal(n)];
        if rng.below(4) == 0 {
            x[rng.below(2)].fill(0.);
        }
        // From rare edits to several within one build. Every other stream only takes them
        // when the engine is ready.
        let (gap, force) = ([200, 1500, 6000][rng.below(3)].max(n / 100), rng.below(2) == 0);
        let mut edits = Vec::new();
        let mut at = rng.below(gap);
        while at < n {
            edits.push(Edit {
                at,
                kernel: rng.below(taps.len()),
                force,
            });
            at += 1 + rng.below(2 * gap);
        }
        let most = [8, 64, 200, 5000][rng.below(4)];
        // The reference itself, against the plain sum.
        let h = &taps[1][0];
        let clean: Vec<f32> = x[0].iter().map(|v| if v.is_normal() { *v } else { 0. }).collect();
        let fast = convolve(&clean, h);
        for _ in 0..8 {
            let i = rng.below(n);
            let sum: f64 = (0..h.len().min(i + 1))
                .map(|k| f64::from(h[k]) * f64::from(clean[i - k]))
                .sum();
            assert!((fast[i] - sum).abs() < 1e-9 * (1. + sum.abs()), "seed {seed}");
        }
        compare(&taps, &x, &edits, avx2, || 1 + rng.below(most))
    }

    fn random_streams(seeds: Range<u64>) {
        for seed in seeds {
            for avx2 in [true, false] {
                let error = random_stream(seed, avx2);
                assert!(error < 2e-6, "seed {seed}, AVX2 {avx2}: {error:e}");
            }
        }
    }

    #[test]
    fn a_loud_channel_adds_no_noise_to_a_boosted_silent_one() {
        let mut s = settings();
        s.bands[0].place = Place::Left;
        s.bands[0].f.gain = 36.;
        s.bands[0].f.q = 0.3;
        let mut e = Engine::new(Prepared::new(s, 48000.));
        let mut l = vec![0.; 40000];
        e.process(&mut l, &mut noise(40000, 1));
        let peak = l.iter().fold(0f32, |a, v| a.max(v.abs()));
        assert!(peak < 1e-6, "{peak:e}");
    }

    #[test]
    fn random_streams_match_direct_convolution() {
        random_streams(0..30);
    }

    /// `EQ_SEEDS=1000..50000 cargo test --release --lib many_random -- --ignored`
    #[test]
    #[ignore = "takes long"]
    fn many_random_streams_match_direct_convolution() {
        let seeds = std::env::var("EQ_SEEDS").unwrap_or("40..2000".into());
        let (a, b) = seeds.split_once("..").unwrap();
        random_streams(a.parse().unwrap()..b.parse().unwrap());
    }

    /// An edit at every sample of the grid, in all three stages and with four paths.
    #[test]
    fn edits_match_direct_convolution_at_every_phase_of_the_grid() {
        let taps: Vec<_> = matrix(3).iter().map(|s| impulses(s, 48000.)).collect();
        let edits: Vec<_> = (0..GRID)
            .map(|i| Edit {
                at: 5000 + i * (FADE + 3 * GRID + 1),
                kernel: 1 - i % 2,
                force: true,
            })
            .collect();
        let n = edits[GRID - 1].at + FADE + 2 * GRID;
        let x = [noise(n, 1), noise(n, 2)];
        for avx2 in [true, false] {
            let error = compare(&taps, &x, &edits, avx2, || 64);
            assert!(error < 2e-6, "AVX2 {avx2}: {error:e}");
        }
    }

    /// The kernel's Tukey window tapers the outer 10 % at each end (eq-phase-modes.md §2.2.3).
    #[test]
    fn kernel_tapers_its_outer_tenth() {
        let mut s = settings();
        s.bands[0].f = Filter {
            gain: 12.,
            hz: 60.,
            q: 20.,
            ..Filter::default()
        };
        let n = s.fir_len();
        let taps = impulses(&s, 48000.);
        let h = s.bands[0].scaled(s.scale).prototype();
        let mut raw: Vec<_> = (0..n)
            .map(|i| Complex64::from(h.magnitude((48000. * i.min(n - i) as f64 / n as f64).max(1.))))
            .collect();
        FftPlanner::new().plan_fft_inverse(n).process(&mut raw);
        let peak = raw.iter().map(|x| x.re.abs()).fold(0., f64::max);
        let mut checked = 0;
        for i in (0..n / 2).step_by(7) {
            let raw = raw[(i + n / 2) % n].re / n as f64;
            if raw.abs() < 1e-4 * peak / n as f64 {
                continue;
            }
            let t = (i as f64 + 0.5) / n as f64;
            let expected = if t < 0.1 { 0.5 - 0.5 * (PI * t / 0.1).cos() } else { 1. };
            assert!((f64::from(taps[0][i]) / raw - expected).abs() < 1e-4, "{i}");
            checked += usize::from(t > 0.05 && t < 0.1);
        }
        assert!(checked > 20, "{checked}");
    }
}
