//! RNNoise-0.1 neural feature extractor and GRU inference engine.
//!
//! Clean-room implementation of the RNNoise-0.1 inference path (Jean-Marc Valin / Xiph.Org,
//! BSD-3-Clause; see `assets/RNNOISE-LICENSE.txt`) using `rustfft` for the 960-point transforms.
//! Model weights are embedded from `assets/rnnoise_weights.bin` (87,521 bytes).
//!
//! Only analysis is implemented here: [`Rnnoise::analyze_frame`] extracts the 42 features and runs
//! the input dense layer, the VAD, noise and denoise GRUs, and both output layers. The 22 raw band
//! gains are returned to the caller for smoothing. All FFT plans and scratch buffers are allocated
//! in [`Rnnoise::new`]; the audio-thread methods allocate nothing and do no I/O.

use std::f64::consts::PI;
use std::sync::Arc;

use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

/// Samples per 10 ms frame at 48 kHz.
pub(crate) const FRAME_SIZE: usize = 480;
/// Number of RNNoise frequency bands.
pub(crate) const NB_BANDS: usize = 22;

const WINDOW_SIZE: usize = 960;
const FREQ_SIZE: usize = 481;
const NB_FEATURES: usize = 42;
const CEPS_MEM: usize = 8;
const NB_DELTA_CEPS: usize = 6;
const EBAND_5MS: [usize; NB_BANDS] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 34, 40, 48, 60, 78, 100,
];

const PITCH_MIN_PERIOD: usize = 60;
const PITCH_MAX_PERIOD: usize = 768;
const PITCH_FRAME_SIZE: usize = 960;
const PITCH_BUF_SIZE: usize = PITCH_MAX_PERIOD + PITCH_FRAME_SIZE; // 1728
const INPUT_MEM_SIZE: usize = if PITCH_BUF_SIZE > FRAME_SIZE {
    PITCH_BUF_SIZE
} else {
    FRAME_SIZE
};
const MAX_NEURONS: usize = 128;

/// Quantized weights are stored as `i8` scaled by `1 / 256`.
const WEIGHTS_SCALE: f32 = 1.0 / 256.0;

const WEIGHTS_BYTES: &[u8] = include_bytes!("../../assets/rnnoise_weights.bin");

const TANSIG_TABLE: [f32; 201] = [
    0.000000, 0.039979, 0.079830, 0.119427, 0.158649, 0.197375, 0.235496, 0.272905, 0.309507, 0.345214, 0.379949,
    0.413644, 0.446244, 0.477700, 0.507977, 0.537050, 0.564900, 0.591519, 0.616909, 0.641077, 0.664037, 0.685809,
    0.706419, 0.725897, 0.744277, 0.761594, 0.777888, 0.793199, 0.807569, 0.821040, 0.833655, 0.845456, 0.856485,
    0.866784, 0.876393, 0.885352, 0.893698, 0.901468, 0.908698, 0.915420, 0.921669, 0.927473, 0.932862, 0.937863,
    0.942503, 0.946806, 0.950795, 0.954492, 0.957917, 0.961090, 0.964028, 0.966747, 0.969265, 0.971594, 0.973749,
    0.975743, 0.977587, 0.979293, 0.980869, 0.982327, 0.983675, 0.984921, 0.986072, 0.987136, 0.988119, 0.989027,
    0.989867, 0.990642, 0.991359, 0.992020, 0.992631, 0.993196, 0.993718, 0.994199, 0.994644, 0.995055, 0.995434,
    0.995784, 0.996108, 0.996407, 0.996682, 0.996937, 0.997172, 0.997389, 0.997590, 0.997775, 0.997946, 0.998104,
    0.998249, 0.998384, 0.998508, 0.998623, 0.998728, 0.998826, 0.998916, 0.999000, 0.999076, 0.999147, 0.999213,
    0.999273, 0.999329, 0.999381, 0.999428, 0.999472, 0.999513, 0.999550, 0.999585, 0.999617, 0.999646, 0.999673,
    0.999699, 0.999722, 0.999743, 0.999763, 0.999781, 0.999798, 0.999813, 0.999828, 0.999841, 0.999853, 0.999865,
    0.999875, 0.999885, 0.999893, 0.999902, 0.999909, 0.999916, 0.999923, 0.999929, 0.999934, 0.999939, 0.999944,
    0.999948, 0.999952, 0.999956, 0.999959, 0.999962, 0.999965, 0.999968, 0.999970, 0.999973, 0.999975, 0.999977,
    0.999978, 0.999980, 0.999982, 0.999983, 0.999984, 0.999986, 0.999987, 0.999988, 0.999989, 0.999990, 0.999990,
    0.999991, 0.999992, 0.999992, 0.999993, 0.999994, 0.999994, 0.999994, 0.999995, 0.999995, 0.999996, 0.999996,
    0.999996, 0.999997, 0.999997, 0.999997, 0.999997, 0.999997, 0.999998, 0.999998, 0.999998, 0.999998, 0.999998,
    0.999998, 0.999999, 0.999999, 0.999999, 0.999999, 0.999999, 0.999999, 0.999999, 0.999999, 0.999999, 0.999999,
    0.999999, 0.999999, 0.999999, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000,
    1.000000, 1.000000, 1.000000,
];

const SECOND_CHECK: [usize; 16] = [0, 0, 3, 2, 3, 2, 5, 2, 3, 2, 3, 2, 5, 2, 3, 2];

#[inline(always)]
fn tansig_approx(x: f32) -> f32 {
    if x.is_nan() || x >= 8.0 {
        return 1.0;
    }
    if x <= -8.0 {
        return -1.0;
    }
    let (mut x, sign) = if x < 0.0 { (-x, -1.0) } else { (x, 1.0) };
    let i = (0.5 + 25.0 * x).floor();
    x -= 0.04 * i;
    let y = TANSIG_TABLE[i as usize];
    let dy = 1.0 - y * y;
    let y = y + x * dy * (1.0 - y * x);
    sign * y
}

#[inline(always)]
fn sigmoid_approx(x: f32) -> f32 {
    0.5 + 0.5 * tansig_approx(0.5 * x)
}

#[inline(always)]
fn relu(x: f32) -> f32 {
    x.max(0.0)
}

#[inline(always)]
fn sanitize(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

#[inline(always)]
fn activation(act: u8, x: f32) -> f32 {
    match act {
        0 => tansig_approx(x),
        1 => sigmoid_approx(x),
        _ => relu(x),
    }
}

// ---------------------------------------------------------------------------
// Model parsing (RNNoise / nnnoiseless weights.rnn format)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct DenseLayer {
    nb_inputs: usize,
    nb_neurons: usize,
    activation: u8,
    weights: &'static [u8],
    bias: &'static [u8],
}

#[derive(Clone, Copy)]
struct GruLayer {
    nb_inputs: usize,
    nb_neurons: usize,
    activation: u8,
    input_weights: &'static [u8],
    recurrent_weights: &'static [u8],
    bias: &'static [u8],
}

/// Parsed RNNoise-0.1 GRU model referencing the embedded static weight bytes.
#[derive(Clone, Copy)]
struct Model {
    input_dense: DenseLayer,
    vad_gru: GruLayer,
    noise_gru: GruLayer,
    denoise_gru: GruLayer,
    denoise_output: DenseLayer,
    vad_output: DenseLayer,
}

impl Model {
    fn embedded() -> Model {
        Model::parse(WEIGHTS_BYTES).expect("embedded RNNoise weights are valid")
    }

    /// Parse a `weights.rnn` byte slice, keeping static references (no allocation).
    fn parse(bytes: &'static [u8]) -> Option<Model> {
        fn take(bytes: &mut &'static [u8], len: usize) -> Option<&'static [u8]> {
            if bytes.len() < len {
                return None;
            }
            let (head, tail) = bytes.split_at(len);
            *bytes = tail;
            Some(head)
        }
        fn dense(bytes: &mut &'static [u8]) -> Option<DenseLayer> {
            if bytes.len() < 3 {
                return None;
            }
            let nb_inputs = bytes[0] as usize;
            let nb_neurons = bytes[1] as usize;
            let activation = bytes[2];
            *bytes = &bytes[3..];
            if activation > 2 || nb_neurons > MAX_NEURONS {
                return None;
            }
            let weights = take(bytes, nb_neurons * nb_inputs)?;
            let bias = take(bytes, nb_neurons)?;
            Some(DenseLayer {
                nb_inputs,
                nb_neurons,
                activation,
                weights,
                bias,
            })
        }
        fn gru(bytes: &mut &'static [u8]) -> Option<GruLayer> {
            if bytes.len() < 3 {
                return None;
            }
            let nb_inputs = bytes[0] as usize;
            let nb_neurons = bytes[1] as usize;
            let activation = bytes[2];
            *bytes = &bytes[3..];
            if activation > 2 || nb_neurons > MAX_NEURONS {
                return None;
            }
            let input_weights = take(bytes, 3 * nb_neurons * nb_inputs)?;
            let recurrent_weights = take(bytes, 3 * nb_neurons * nb_neurons)?;
            let bias = take(bytes, 3 * nb_neurons)?;
            Some(GruLayer {
                nb_inputs,
                nb_neurons,
                activation,
                input_weights,
                recurrent_weights,
                bias,
            })
        }

        let mut rest: &'static [u8] = bytes;
        let input_dense = dense(&mut rest)?;
        let vad_gru = gru(&mut rest)?;
        let noise_gru = gru(&mut rest)?;
        let denoise_gru = gru(&mut rest)?;
        let denoise_output = dense(&mut rest)?;
        let vad_output = dense(&mut rest)?;
        if !rest.is_empty() {
            return None;
        }
        if input_dense.nb_inputs != NB_FEATURES || denoise_output.nb_neurons != NB_BANDS || vad_output.nb_neurons != 1 {
            return None;
        }
        if input_dense.nb_neurons != vad_gru.nb_inputs || vad_gru.nb_neurons != vad_output.nb_inputs {
            return None;
        }
        if NB_FEATURES + input_dense.nb_neurons + vad_gru.nb_neurons != noise_gru.nb_inputs {
            return None;
        }
        if NB_FEATURES + vad_gru.nb_neurons + noise_gru.nb_neurons != denoise_gru.nb_inputs {
            return None;
        }
        if denoise_gru.nb_neurons != denoise_output.nb_inputs {
            return None;
        }
        Some(Model {
            input_dense,
            vad_gru,
            noise_gru,
            denoise_gru,
            denoise_output,
            vad_output,
        })
    }
}

fn dense_compute(layer: &DenseLayer, out: &mut [f32], input: &[f32]) {
    let n = layer.nb_neurons;
    for (k, o) in out[..n].iter_mut().enumerate() {
        *o = (layer.bias[k] as i8) as f32;
    }
    for (j, &inp) in input.iter().enumerate() {
        let base = j * n;
        let w = &layer.weights[base..base + n];
        for (k, &wb) in w.iter().enumerate() {
            out[k] += ((wb as i8) as f32) * inp;
        }
    }
    for o in out[..n].iter_mut() {
        *o = activation(layer.activation, *o * WEIGHTS_SCALE);
    }
}

fn gru_compute(
    layer: &GruLayer,
    state: &mut [f32],
    input: &[f32],
    z: &mut [f32; MAX_NEURONS],
    r: &mut [f32; MAX_NEURONS],
    h: &mut [f32; MAX_NEURONS],
) {
    let n = layer.nb_neurons;
    let ni = layer.nb_inputs;
    let stride = 3 * n;

    // Update gate z.
    for (k, zk) in z[..n].iter_mut().enumerate() {
        *zk = (layer.bias[k] as i8) as f32;
    }
    for (j, &inp) in input[..ni].iter().enumerate() {
        let base = j * stride;
        for (k, zk) in z[..n].iter_mut().enumerate() {
            *zk += ((layer.input_weights[base + k] as i8) as f32) * inp;
        }
    }
    for (j, &s) in state[..n].iter().enumerate() {
        let base = j * stride;
        for (k, zk) in z[..n].iter_mut().enumerate() {
            *zk += ((layer.recurrent_weights[base + k] as i8) as f32) * s;
        }
    }
    for zk in z[..n].iter_mut() {
        *zk = sigmoid_approx(*zk * WEIGHTS_SCALE);
    }

    // Reset gate r (stored pre-multiplied by the previous state).
    for (k, rk) in r[..n].iter_mut().enumerate() {
        *rk = (layer.bias[n + k] as i8) as f32;
    }
    for (j, &inp) in input[..ni].iter().enumerate() {
        let base = j * stride + n;
        for (k, rk) in r[..n].iter_mut().enumerate() {
            *rk += ((layer.input_weights[base + k] as i8) as f32) * inp;
        }
    }
    for (j, &s) in state[..n].iter().enumerate() {
        let base = j * stride + n;
        for (k, rk) in r[..n].iter_mut().enumerate() {
            *rk += ((layer.recurrent_weights[base + k] as i8) as f32) * s;
        }
    }
    for (rk, &sk) in r[..n].iter_mut().zip(state[..n].iter()) {
        *rk = sk * sigmoid_approx(*rk * WEIGHTS_SCALE);
    }

    // Candidate h.
    for (k, hk) in h[..n].iter_mut().enumerate() {
        *hk = (layer.bias[2 * n + k] as i8) as f32;
    }
    for (j, &inp) in input[..ni].iter().enumerate() {
        let base = j * stride + 2 * n;
        for (k, hk) in h[..n].iter_mut().enumerate() {
            *hk += ((layer.input_weights[base + k] as i8) as f32) * inp;
        }
    }
    for (j, &s) in r[..n].iter().enumerate() {
        let base = j * stride + 2 * n;
        for (k, hk) in h[..n].iter_mut().enumerate() {
            *hk += ((layer.recurrent_weights[base + k] as i8) as f32) * s;
        }
    }
    for ((&zk, &hk), sk) in z[..n].iter().zip(h[..n].iter()).zip(state[..n].iter_mut()) {
        let hh = activation(layer.activation, hk * WEIGHTS_SCALE);
        *sk = zk * *sk + (1.0 - zk) * hh;
    }
}

fn rnn_compute(
    model: &Model,
    vad_state: &mut [f32; MAX_NEURONS],
    noise_state: &mut [f32; MAX_NEURONS],
    denoise_state: &mut [f32; MAX_NEURONS],
    input: &[f32; NB_FEATURES],
    gains: &mut [f32; NB_BANDS],
) -> f32 {
    let mut z = [0.0f32; MAX_NEURONS];
    let mut r = [0.0f32; MAX_NEURONS];
    let mut h = [0.0f32; MAX_NEURONS];

    let mut dense_out = [0.0f32; MAX_NEURONS];
    let dense_n = model.input_dense.nb_neurons;
    dense_compute(&model.input_dense, &mut dense_out[..dense_n], input);

    let vn = model.vad_gru.nb_neurons;
    gru_compute(
        &model.vad_gru,
        &mut vad_state[..vn],
        &dense_out[..dense_n],
        &mut z,
        &mut r,
        &mut h,
    );
    let mut vad_out = [0.0f32; 1];
    dense_compute(&model.vad_output, &mut vad_out, &vad_state[..vn]);

    // Noise GRU input: [input_dense_out, vad_state, input features].
    let mut noise_in = [0.0f32; 3 * MAX_NEURONS];
    let mut np = 0;
    for &v in &dense_out[..dense_n] {
        noise_in[np] = v;
        np += 1;
    }
    for &v in &vad_state[..vn] {
        noise_in[np] = v;
        np += 1;
    }
    for &v in input.iter() {
        noise_in[np] = v;
        np += 1;
    }
    let nn = model.noise_gru.nb_neurons;
    gru_compute(
        &model.noise_gru,
        &mut noise_state[..nn],
        &noise_in[..np],
        &mut z,
        &mut r,
        &mut h,
    );

    // Denoise GRU input: [vad_state, noise_state, input features].
    let mut denoise_in = [0.0f32; 3 * MAX_NEURONS];
    let mut dp = 0;
    for &v in &vad_state[..vn] {
        denoise_in[dp] = v;
        dp += 1;
    }
    for &v in &noise_state[..nn] {
        denoise_in[dp] = v;
        dp += 1;
    }
    for &v in input.iter() {
        denoise_in[dp] = v;
        dp += 1;
    }
    let dn = model.denoise_gru.nb_neurons;
    gru_compute(
        &model.denoise_gru,
        &mut denoise_state[..dn],
        &denoise_in[..dp],
        &mut z,
        &mut r,
        &mut h,
    );
    dense_compute(&model.denoise_output, &mut gains[..NB_BANDS], &denoise_state[..dn]);

    vad_out[0]
}

// ---------------------------------------------------------------------------
// Spectral helpers
// ---------------------------------------------------------------------------

fn compute_band_corr(out: &mut [f32; NB_BANDS], x: &[Complex32; FREQ_SIZE], p: &[Complex32; FREQ_SIZE]) {
    for y in out.iter_mut() {
        *y = 0.0;
    }
    for i in 0..(NB_BANDS - 1) {
        let band_size = (EBAND_5MS[i + 1] - EBAND_5MS[i]) << 2;
        let base = EBAND_5MS[i] << 2;
        for j in 0..band_size {
            let frac = j as f32 / band_size as f32;
            let idx = base + j;
            let corr = x[idx].re * p[idx].re + x[idx].im * p[idx].im;
            out[i] += (1.0 - frac) * corr;
            out[i + 1] += frac * corr;
        }
    }
    out[0] *= 2.0;
    out[NB_BANDS - 1] *= 2.0;
}

fn dct(out: &mut [f32; NB_BANDS], x: &[f32; NB_BANDS], table: &[f32; NB_BANDS * NB_BANDS]) {
    let scale = (2.0 / NB_BANDS as f64).sqrt();
    for (i, o) in out.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        for (j, &xj) in x.iter().enumerate() {
            sum += xj * table[j * NB_BANDS + i];
        }
        *o = (sum as f64 * scale) as f32;
    }
}

// ---------------------------------------------------------------------------
// Pitch finder
// ---------------------------------------------------------------------------

#[inline(always)]
fn inner_prod(xs: &[f32], ys: &[f32], n: usize) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let n4 = n - n % 4;
    let mut i = 0;
    while i < n4 {
        s0 += xs[i] * ys[i];
        s1 += xs[i + 1] * ys[i + 1];
        s2 += xs[i + 2] * ys[i + 2];
        s3 += xs[i + 3] * ys[i + 3];
        i += 4;
    }
    let mut sum = s0 + s1 + s2 + s3;
    while i < n {
        sum += xs[i] * ys[i];
        i += 1;
    }
    sum
}

fn pitch_xcorr(xs: &[f32], ys: &[f32], xcorr: &mut [f32]) {
    let len = xcorr.len();
    let len4 = len - len % 4;
    let xs4 = xs.len() - xs.len() % 4;
    let mut i = 0;
    while i < len4 {
        let mut c0 = 0.0f32;
        let mut c1 = 0.0f32;
        let mut c2 = 0.0f32;
        let mut c3 = 0.0f32;
        let mut y0 = ys[i];
        let mut y1 = ys[i + 1];
        let mut y2 = ys[i + 2];
        let mut y3 = ys[i + 3];
        let mut j = 0;
        while j < xs4 {
            let x0 = xs[j];
            let x1 = xs[j + 1];
            let x2 = xs[j + 2];
            let x3 = xs[j + 3];
            let yy = &ys[i + 4 + j..];

            c0 += x0 * y0;
            c1 += x0 * y1;
            c2 += x0 * y2;
            c3 += x0 * y3;

            y0 = yy[0];
            c0 += x1 * y1;
            c1 += x1 * y2;
            c2 += x1 * y3;
            c3 += x1 * y0;

            y1 = yy[1];
            c0 += x2 * y2;
            c1 += x2 * y3;
            c2 += x2 * y0;
            c3 += x2 * y1;

            y2 = yy[2];
            c0 += x3 * y3;
            c1 += x3 * y0;
            c2 += x3 * y1;
            c3 += x3 * y2;

            y3 = yy[3];
            j += 4;
        }
        while j < xs.len() {
            let x = xs[j];
            c0 += x * ys[i + j];
            c1 += x * ys[i + j + 1];
            c2 += x * ys[i + j + 2];
            c3 += x * ys[i + j + 3];
            j += 1;
        }
        xcorr[i] = c0;
        xcorr[i + 1] = c1;
        xcorr[i + 2] = c2;
        xcorr[i + 3] = c3;
        i += 4;
    }
    while i < len {
        let mut sum = 0.0f32;
        let mut j = 0;
        while j < xs.len() {
            sum += xs[j] * ys[i + j];
            j += 1;
        }
        xcorr[i] = sum;
        i += 1;
    }
}

fn find_best_pitch(xcorr: &[f32], ys: &[f32], len: usize) -> (usize, usize) {
    let mut best_num = -1.0f32;
    let mut second_best_num = -1.0f32;
    let mut best_den = 0.0f32;
    let mut second_best_den = 0.0f32;
    let mut best_pitch = 0usize;
    let mut second_best_pitch = 1usize;
    let mut y_sq_norm = 1.0f32;
    for &y in &ys[..len] {
        y_sq_norm += y * y;
    }
    for (i, &corr) in xcorr.iter().enumerate() {
        if corr > 0.0 {
            let num = corr * corr;
            if num * second_best_den > second_best_num * y_sq_norm {
                if num * best_den > best_num * y_sq_norm {
                    second_best_num = best_num;
                    second_best_den = best_den;
                    second_best_pitch = best_pitch;
                    best_num = num;
                    best_den = y_sq_norm;
                    best_pitch = i;
                } else {
                    second_best_num = num;
                    second_best_den = y_sq_norm;
                    second_best_pitch = i;
                }
            }
        }
        y_sq_norm += ys[i + len].powi(2) - ys[i] * ys[i];
        y_sq_norm = y_sq_norm.max(1.0);
    }
    (best_pitch, second_best_pitch)
}

fn lpc(lpc: &mut [f32; 4], ac: &[f32; 5]) {
    let p = lpc.len();
    let mut error = ac[0];
    for b in lpc.iter_mut() {
        *b = 0.0;
    }
    if ac[0] == 0.0 {
        return;
    }
    for i in 0..p {
        let mut rr = 0.0f32;
        for j in 0..i {
            rr += lpc[j] * ac[i - j];
        }
        rr += ac[i + 1];
        let r = -rr / error;
        lpc[i] = r;
        for j in 0..i.div_ceil(2) {
            let tmp1 = lpc[j];
            let tmp2 = lpc[i - 1 - j];
            lpc[j] = tmp1 + r * tmp2;
            lpc[i - 1 - j] = tmp2 + r * tmp1;
        }
        error -= r * r * error;
        if error < 0.001 * ac[0] {
            return;
        }
    }
}

fn fir5_in_place(xs: &mut [f32], num: &[f32; 5]) {
    let mut mem0 = 0.0f32;
    let mut mem1 = 0.0f32;
    let mut mem2 = 0.0f32;
    let mut mem3 = 0.0f32;
    let mut mem4 = 0.0f32;
    for x in xs.iter_mut() {
        let out = *x + num[0] * mem0 + num[1] * mem1 + num[2] * mem2 + num[3] * mem3 + num[4] * mem4;
        mem4 = mem3;
        mem3 = mem2;
        mem2 = mem1;
        mem1 = mem0;
        mem0 = *x;
        *x = out;
    }
}

fn celt_autocorr(x: &[f32], ac: &mut [f32; 5]) {
    let n = x.len();
    let lag = ac.len() - 1;
    let fast_n = n - lag;
    pitch_xcorr(&x[..fast_n], x, ac);
    for (k, ac_k) in ac.iter_mut().enumerate() {
        let mut d = 0.0f32;
        for i in (k + fast_n)..n {
            d += x[i] * x[i - k];
        }
        *ac_k += d;
    }
}

fn pitch_downsample(x: &[f32], x_lp: &mut [f32]) {
    let mut ac = [0.0f32; 5];
    let mut lpc_coeffs = [0.0f32; 4];
    let mut lpc_coeffs2 = [0.0f32; 5];
    let half = x.len() / 2;
    for i in 1..half {
        x_lp[i] = ((x[2 * i - 1] + x[2 * i + 1]) / 2.0 + x[2 * i]) / 2.0;
    }
    x_lp[0] = (x[1] / 2.0 + x[0]) / 2.0;

    celt_autocorr(&x_lp[..half], &mut ac);
    ac[0] *= 1.0001;
    for (i, ac_i) in ac.iter_mut().enumerate().skip(1) {
        *ac_i -= *ac_i * (0.008 * i as f32) * (0.008 * i as f32);
    }
    lpc(&mut lpc_coeffs, &ac);
    let mut tmp = 1.0f32;
    for c in lpc_coeffs.iter_mut() {
        tmp *= 0.9;
        *c *= tmp;
    }
    lpc_coeffs2[0] = lpc_coeffs[0] + 0.8;
    lpc_coeffs2[1] = lpc_coeffs[1] + 0.8 * lpc_coeffs[0];
    lpc_coeffs2[2] = lpc_coeffs[2] + 0.8 * lpc_coeffs[1];
    lpc_coeffs2[3] = lpc_coeffs[3] + 0.8 * lpc_coeffs[2];
    lpc_coeffs2[4] = 0.8 * lpc_coeffs[3];
    fir5_in_place(&mut x_lp[..half], &lpc_coeffs2);
}

#[inline(always)]
fn pitch_gain(xy: f32, xx: f32, yy: f32) -> f32 {
    xy / (1.0 + xx * yy).sqrt()
}

struct PitchState<'a> {
    pitch_buf: &'a mut [f32; PITCH_BUF_SIZE / 2],
    scratch: &'a mut [f32; PITCH_MAX_PERIOD + 1],
    scratch2: &'a mut [f32; PITCH_FRAME_SIZE / 4],
    scratch3: &'a mut [f32; (PITCH_MAX_PERIOD - 3 * PITCH_MIN_PERIOD) / 2],
    last_period: usize,
    last_gain: f32,
}

fn pitch_search(st: &mut PitchState) -> usize {
    let len = PITCH_FRAME_SIZE;
    let max_pitch = PITCH_MAX_PERIOD - 3 * PITCH_MIN_PERIOD;
    let pitch_buf = &st.pitch_buf[..];
    let x_lp = &pitch_buf[(PITCH_MAX_PERIOD / 2)..];
    let y = pitch_buf;
    let scratch2 = &mut st.scratch2[..];
    let scratch = &mut st.scratch[..];
    let scratch3 = &mut st.scratch3[..];
    let x_lp4 = &mut scratch2[..(len / 4)];
    let y_lp4 = &mut scratch[..(len / 4 + max_pitch / 4)];
    let xcorr = &mut scratch3[..];

    for (j, v) in x_lp4.iter_mut().enumerate() {
        *v = x_lp[2 * j];
    }
    for (j, v) in y_lp4.iter_mut().enumerate() {
        *v = y[2 * j];
    }

    pitch_xcorr(x_lp4, y_lp4, &mut xcorr[0..(max_pitch / 4)]);
    let (best_pitch, second_best_pitch) = find_best_pitch(&xcorr[0..(max_pitch / 4)], y_lp4, len / 4);

    for i in 0..(max_pitch / 2) {
        xcorr[i] = 0.0;
        if (i as isize - 2 * best_pitch as isize).abs() > 2 && (i as isize - 2 * second_best_pitch as isize).abs() > 2 {
            continue;
        }
        xcorr[i] = inner_prod(x_lp, &y[i..], len / 2).max(-1.0);
    }
    let (best_pitch, _) = find_best_pitch(&xcorr[..(max_pitch / 2)], y, len / 2);

    let offset: isize = if best_pitch > 0 && best_pitch < (max_pitch / 2) - 1 {
        let a = xcorr[best_pitch - 1];
        let b = xcorr[best_pitch];
        let c = xcorr[best_pitch + 1];
        if c - a > 0.7 * (b - a) {
            1
        } else if a - c > 0.7 * (b - c) {
            -1
        } else {
            0
        }
    } else {
        0
    };
    (2 * best_pitch as isize - offset) as usize
}

fn remove_doubling(st: &mut PitchState, pitch_idx: usize) -> (usize, f32) {
    let x = &st.pitch_buf[..];
    let min_period = PITCH_MIN_PERIOD / 2;
    let max_period = PITCH_MAX_PERIOD / 2;
    let n = PITCH_FRAME_SIZE / 2;
    let t0 = (pitch_idx / 2).min(max_period - 1);
    let prev_period = st.last_period / 2;

    let scratch = &mut st.scratch[..];
    let mut t = t0;

    let xx = inner_prod(&x[max_period..], &x[max_period..], n);
    let mut xy = inner_prod(&x[max_period..], &x[(max_period - t0)..], n);
    scratch[0] = xx;

    let mut yy = xx;
    for (i, s) in scratch.iter_mut().enumerate().take(max_period + 1).skip(1) {
        yy += x[max_period - i] * x[max_period - i] - x[max_period + n - i] * x[max_period + n - i];
        *s = yy.max(0.0);
    }
    yy = scratch[t0];
    let mut best_xy = xy;
    let mut best_yy = yy;
    let g0 = pitch_gain(xy, xx, yy);
    let mut g = g0;

    for (k, &second) in SECOND_CHECK.iter().enumerate().skip(2) {
        let t1 = (2 * t0 + k) / (2 * k);
        if t1 < min_period {
            break;
        }
        let t1b = if k == 2 {
            if t1 + t0 > max_period { t0 } else { t0 + t1 }
        } else {
            (2 * second * t0 + k) / (2 * k)
        };
        xy = inner_prod(&x[max_period..], &x[(max_period - t1)..], n);
        let xy2 = inner_prod(&x[max_period..], &x[(max_period - t1b)..], n);
        xy = (xy + xy2) / 2.0;
        yy = (scratch[t1] + scratch[t1b]) / 2.0;

        let g1 = pitch_gain(xy, xx, yy);
        let cont = if (t1 as isize - prev_period as isize).abs() <= 1 {
            st.last_gain
        } else if (t1 as isize - prev_period as isize).abs() <= 2 && 5 * k * k < t0 {
            st.last_gain / 2.0
        } else {
            0.0
        };
        let thresh = if t1 < 3 * min_period {
            (0.85 * g0 - cont).max(0.4)
        } else if t1 < 2 * min_period {
            (0.9 * g0 - cont).max(0.5)
        } else {
            (0.7 * g0 - cont).max(0.3)
        };
        if g1 > thresh {
            best_xy = xy;
            best_yy = yy;
            t = t1;
            g = g1;
        }
    }
    let best_xy = best_xy.max(0.0);
    let pg = if best_yy <= best_xy {
        1.0
    } else {
        best_xy / (best_yy + 1.0)
    };

    let mut xcorr = [0.0f32; 3];
    for (k, c) in xcorr.iter_mut().enumerate() {
        *c = inner_prod(&x[max_period..], &x[(max_period - (t + k - 1))..], n);
    }
    let offset: isize = if xcorr[2] - xcorr[0] > 0.7 * (xcorr[1] - xcorr[0]) {
        1
    } else if xcorr[0] - xcorr[2] > 0.7 * (xcorr[1] - xcorr[2]) {
        -1
    } else {
        0
    };
    let pg = pg.min(g);
    let period = (2 * t).wrapping_add(offset as usize).max(PITCH_MIN_PERIOD);
    (period, pg)
}

fn pitch_process(input: &[f32], st: &mut PitchState) -> usize {
    pitch_downsample(input, &mut st.pitch_buf[..]);
    let pitch_idx = pitch_search(st);
    let pitch_idx = PITCH_MAX_PERIOD - pitch_idx;
    let (period, gain) = remove_doubling(st, pitch_idx);
    st.last_period = period;
    st.last_gain = gain;
    period
}

// ---------------------------------------------------------------------------
// Feature extraction
// ---------------------------------------------------------------------------

fn hp_filter(input: &[f32], output: &mut [f32], mem: &mut [f32; 2]) {
    // The reference stores these as f32 coefficients and widens to f64, so
    // round through f32 first to keep the filter bit-exact.
    const A0: f64 = -1.99599f32 as f64;
    const A1: f64 = 0.99600f32 as f64;
    const B0: f64 = -2.0f32 as f64;
    const B1: f64 = 1.0f32 as f64;
    for (&x, y) in input.iter().zip(output.iter_mut()) {
        let x64 = x as f64;
        let y64 = x64 + mem[0] as f64;
        mem[0] = (mem[1] as f64 + (B0 * x64 - A0 * y64)) as f32;
        mem[1] = (B1 * x64 - A1 * y64) as f32;
        *y = y64 as f32;
    }
}

#[allow(clippy::too_many_arguments)]
fn transform_input(
    input_mem: &[f32],
    lag: usize,
    window: &[f32; WINDOW_SIZE],
    wnorm: f32,
    fft: &dyn Fft<f32>,
    fft_buf: &mut [Complex32; WINDOW_SIZE],
    scratch: &mut [Complex32],
    out_bins: &mut [Complex32; FREQ_SIZE],
    ex: &mut [f32; NB_BANDS],
) {
    let start = input_mem.len() - (WINDOW_SIZE + lag);
    let src = &input_mem[start..start + WINDOW_SIZE];
    for (dst, (&s, &w)) in fft_buf.iter_mut().zip(src.iter().zip(window.iter())) {
        *dst = Complex32::new(s * w, 0.0);
    }
    fft.process_with_scratch(fft_buf, scratch);
    for (dst, &bin) in out_bins.iter_mut().zip(fft_buf[..FREQ_SIZE].iter()) {
        *dst = bin * wnorm;
    }
    compute_band_corr(ex, out_bins, out_bins);
}

/// RNNoise-0.1 analysis engine and recurrent state.
pub(crate) struct Rnnoise {
    model: Model,
    window: [f32; WINDOW_SIZE],
    dct_table: [f32; NB_BANDS * NB_BANDS],
    wnorm: f32,
    fft_fwd: Arc<dyn Fft<f32>>,
    fft_buf: [Complex32; WINDOW_SIZE],
    fft_scratch: Vec<Complex32>,
    input_mem: [f32; INPUT_MEM_SIZE],
    cepstral_mem: [[f32; NB_BANDS]; CEPS_MEM],
    mem_id: usize,
    mem_hp_x: [f32; 2],
    x: [Complex32; FREQ_SIZE],
    p: [Complex32; FREQ_SIZE],
    ex: [f32; NB_BANDS],
    ep: [f32; NB_BANDS],
    exp: [f32; NB_BANDS],
    features: [f32; NB_FEATURES],
    last_period: usize,
    last_gain: f32,
    pitch_buf: [f32; PITCH_BUF_SIZE / 2],
    pitch_scratch: [f32; PITCH_MAX_PERIOD + 1],
    pitch_scratch2: [f32; PITCH_FRAME_SIZE / 4],
    pitch_scratch3: [f32; (PITCH_MAX_PERIOD - 3 * PITCH_MIN_PERIOD) / 2],
    vad_state: [f32; MAX_NEURONS],
    noise_state: [f32; MAX_NEURONS],
    denoise_state: [f32; MAX_NEURONS],
}

impl Rnnoise {
    /// Construct an engine. FFT planning and scratch allocation happen here; the processing
    /// methods allocate nothing.
    pub(crate) fn new() -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let fft_fwd = planner.plan_fft_forward(WINDOW_SIZE);
        let scratch_len = fft_fwd.get_inplace_scratch_len();
        let fft_scratch = vec![Complex32::new(0.0, 0.0); scratch_len];

        let mut window = [0.0f32; WINDOW_SIZE];
        for i in 0..FRAME_SIZE {
            let s = (0.5 * PI * (i as f64 + 0.5) / FRAME_SIZE as f64).sin();
            let w = (0.5 * PI * s * s).sin() as f32;
            window[i] = w;
            window[WINDOW_SIZE - i - 1] = w;
        }
        let wnorm = 1.0f32 / window.iter().map(|x| x * x).sum::<f32>();

        let mut dct_table = [0.0f32; NB_BANDS * NB_BANDS];
        for i in 0..NB_BANDS {
            for j in 0..NB_BANDS {
                dct_table[i * NB_BANDS + j] = ((i as f64 + 0.5) * j as f64 * PI / NB_BANDS as f64).cos() as f32;
                if j == 0 {
                    dct_table[i * NB_BANDS + j] *= 0.5f32.sqrt();
                }
            }
        }
        Self {
            model: Model::embedded(),
            window,
            dct_table,
            wnorm,
            fft_fwd,
            fft_buf: [Complex32::new(0.0, 0.0); WINDOW_SIZE],
            fft_scratch,
            input_mem: [0.0; INPUT_MEM_SIZE],
            cepstral_mem: [[0.0; NB_BANDS]; CEPS_MEM],
            mem_id: 0,
            mem_hp_x: [0.0; 2],
            x: [Complex32::new(0.0, 0.0); FREQ_SIZE],
            p: [Complex32::new(0.0, 0.0); FREQ_SIZE],
            ex: [0.0; NB_BANDS],
            ep: [0.0; NB_BANDS],
            exp: [0.0; NB_BANDS],
            features: [0.0; NB_FEATURES],
            last_period: 0,
            last_gain: 0.0,
            pitch_buf: [0.0; PITCH_BUF_SIZE / 2],
            pitch_scratch: [0.0; PITCH_MAX_PERIOD + 1],
            pitch_scratch2: [0.0; PITCH_FRAME_SIZE / 4],
            pitch_scratch3: [0.0; (PITCH_MAX_PERIOD - 3 * PITCH_MIN_PERIOD) / 2],
            vad_state: [0.0; MAX_NEURONS],
            noise_state: [0.0; MAX_NEURONS],
            denoise_state: [0.0; MAX_NEURONS],
        }
    }

    /// Clear all streaming and recurrent state, restoring the engine to its freshly constructed
    /// state. No allocation.
    pub(crate) fn reset(&mut self) {
        self.input_mem.fill(0.0);
        self.cepstral_mem = [[0.0; NB_BANDS]; CEPS_MEM];
        self.mem_id = 0;
        self.mem_hp_x = [0.0; 2];
        self.x = [Complex32::new(0.0, 0.0); FREQ_SIZE];
        self.p = [Complex32::new(0.0, 0.0); FREQ_SIZE];
        self.ex = [0.0; NB_BANDS];
        self.ep = [0.0; NB_BANDS];
        self.exp = [0.0; NB_BANDS];
        self.features = [0.0; NB_FEATURES];
        self.last_period = 0;
        self.last_gain = 0.0;
        self.pitch_buf = [0.0; PITCH_BUF_SIZE / 2];
        self.pitch_scratch = [0.0; PITCH_MAX_PERIOD + 1];
        self.pitch_scratch2 = [0.0; PITCH_FRAME_SIZE / 4];
        self.pitch_scratch3 = [0.0; (PITCH_MAX_PERIOD - 3 * PITCH_MIN_PERIOD) / 2];
        self.vad_state = [0.0; MAX_NEURONS];
        self.noise_state = [0.0; MAX_NEURONS];
        self.denoise_state = [0.0; MAX_NEURONS];
    }

    fn shift_and_filter_input(&mut self, input: &[f32; FRAME_SIZE]) {
        self.input_mem.copy_within(FRAME_SIZE.., 0);
        let new_idx = INPUT_MEM_SIZE - FRAME_SIZE;
        hp_filter(input, &mut self.input_mem[new_idx..], &mut self.mem_hp_x);
    }

    fn find_pitch(&mut self) -> usize {
        let input_start = INPUT_MEM_SIZE - PITCH_BUF_SIZE;
        let input = &self.input_mem[input_start..];
        let mut st = PitchState {
            pitch_buf: &mut self.pitch_buf,
            scratch: &mut self.pitch_scratch,
            scratch2: &mut self.pitch_scratch2,
            scratch3: &mut self.pitch_scratch3,
            last_period: self.last_period,
            last_gain: self.last_gain,
        };
        let period = pitch_process(input, &mut st);
        self.last_period = st.last_period;
        self.last_gain = st.last_gain;
        period
    }

    /// Returns `true` on silence, having zeroed the feature vector.
    fn compute_frame_features(&mut self) -> bool {
        {
            let Self {
                input_mem,
                window,
                wnorm,
                fft_fwd,
                fft_buf,
                fft_scratch,
                x,
                ex,
                ..
            } = self;
            transform_input(
                input_mem,
                0,
                window,
                *wnorm,
                fft_fwd.as_ref(),
                fft_buf,
                fft_scratch,
                x,
                ex,
            );
        }

        let pitch_idx = self.find_pitch();

        {
            let Self {
                input_mem,
                window,
                wnorm,
                fft_fwd,
                fft_buf,
                fft_scratch,
                p,
                ep,
                ..
            } = self;
            transform_input(
                input_mem,
                pitch_idx,
                window,
                *wnorm,
                fft_fwd.as_ref(),
                fft_buf,
                fft_scratch,
                p,
                ep,
            );
        }

        {
            let Self {
                x,
                p,
                ex,
                ep,
                exp,
                features,
                dct_table,
                ..
            } = self;
            compute_band_corr(exp, x, p);
            for i in 0..NB_BANDS {
                exp[i] /= (0.001 + ex[i] * ep[i]).sqrt();
            }
            let mut tmp = [0.0f32; NB_BANDS];
            dct(&mut tmp, exp, dct_table);
            for i in 0..NB_DELTA_CEPS {
                features[NB_BANDS + 2 * NB_DELTA_CEPS + i] = tmp[i];
            }
            features[NB_BANDS + 2 * NB_DELTA_CEPS] -= 1.3;
            features[NB_BANDS + 2 * NB_DELTA_CEPS + 1] -= 0.9;
            features[NB_BANDS + 3 * NB_DELTA_CEPS] = 0.01 * (pitch_idx as f32 - 300.0);

            let mut ly = [0.0f32; NB_BANDS];
            let mut log_max = -2.0f32;
            let mut follow = -2.0f32;
            let mut e = 0.0f32;
            for i in 0..NB_BANDS {
                ly[i] = (1e-2 + ex[i]).log10().max(log_max - 7.0).max(follow - 1.5);
                log_max = log_max.max(ly[i]);
                follow = (follow - 1.5).max(ly[i]);
                e += ex[i];
            }

            if e < 0.04 {
                for f in features.iter_mut() {
                    *f = 0.0;
                }
                return true;
            }

            let mut ceps = [0.0f32; NB_BANDS];
            dct(&mut ceps, &ly, dct_table);
            features[..NB_BANDS].copy_from_slice(&ceps);
            features[0] -= 12.0;
            features[1] -= 4.0;

            let ceps_0_idx = self.mem_id;
            let ceps_1_idx = if self.mem_id < 1 {
                CEPS_MEM + self.mem_id - 1
            } else {
                self.mem_id - 1
            };
            let ceps_2_idx = if self.mem_id < 2 {
                CEPS_MEM + self.mem_id - 2
            } else {
                self.mem_id - 2
            };
            self.cepstral_mem[ceps_0_idx].copy_from_slice(&features[..NB_BANDS]);
            self.mem_id += 1;

            let ceps_0 = self.cepstral_mem[ceps_0_idx];
            let ceps_1 = self.cepstral_mem[ceps_1_idx];
            let ceps_2 = self.cepstral_mem[ceps_2_idx];
            for i in 0..NB_DELTA_CEPS {
                features[i] = ceps_0[i] + ceps_1[i] + ceps_2[i];
                features[NB_BANDS + i] = ceps_0[i] - ceps_2[i];
                features[NB_BANDS + NB_DELTA_CEPS + i] = ceps_0[i] - 2.0 * ceps_1[i] + ceps_2[i];
            }

            let mut spec_variability = 0.0f32;
            if self.mem_id == CEPS_MEM {
                self.mem_id = 0;
            }
            for i in 0..CEPS_MEM {
                let mut min_dist = 1e15f32;
                for j in 0..CEPS_MEM {
                    let mut dist = 0.0f32;
                    for k in 0..NB_BANDS {
                        let d = self.cepstral_mem[i][k] - self.cepstral_mem[j][k];
                        dist += d * d;
                    }
                    if j != i {
                        min_dist = min_dist.min(dist);
                    }
                }
                spec_variability += min_dist;
            }
            features[NB_BANDS + 3 * NB_DELTA_CEPS + 1] = spec_variability / CEPS_MEM as f32 - 2.1;
        }
        false
    }

    /// Analyzes one 480-sample 48 kHz mono frame in [-1.0, 1.0].
    ///
    /// Writes 22 raw linear band gains in [0.0, 1.0] into `gains_out` and returns voice activity
    /// probability in [0.0, 1.0]. Realtime contract: no allocation, blocking or I/O, and no panic;
    /// non-finite input samples are treated as silence.
    pub(crate) fn analyze_frame(&mut self, frame: &[f32; FRAME_SIZE], gains_out: &mut [f32; NB_BANDS]) -> f32 {
        // Scale to the i16 range the reference feature extractor expects, mapping non-finite
        // samples (and any overflow from scaling) to silence.
        let mut raw = [0.0f32; FRAME_SIZE];
        for (dst, &x) in raw.iter_mut().zip(frame.iter()) {
            *dst = sanitize(x * 32768.0);
        }
        self.shift_and_filter_input(&raw);

        let silence = self.compute_frame_features();
        if silence {
            for g in gains_out.iter_mut() {
                *g = 1.0;
            }
            return 0.0;
        }

        let vad = rnn_compute(
            &self.model,
            &mut self.vad_state,
            &mut self.noise_state,
            &mut self.denoise_state,
            &self.features,
            gains_out,
        );
        for g in gains_out.iter_mut() {
            *g = sanitize(*g).clamp(0.0, 1.0);
        }
        sanitize(vad).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VOICE_HZ: f32 = 130.0;

    fn voiced_frame(phase: &mut f32) -> [f32; FRAME_SIZE] {
        let mut frame = [0.0f32; FRAME_SIZE];
        for sample in frame.iter_mut() {
            let t = *phase / 48000.0;
            let mut v = 0.0f32;
            for k in 1..=12 {
                let f = VOICE_HZ * k as f32;
                v += (2.0 * std::f32::consts::PI * f * t).sin() / k as f32;
            }
            *sample = 0.25 * v;
            *phase += 1.0;
            if *phase >= 48000.0 {
                *phase -= 48000.0;
            }
        }
        frame
    }

    struct NoiseSource {
        prng: u32,
        lp: f32,
    }

    fn noise_frame(src: &mut NoiseSource) -> [f32; FRAME_SIZE] {
        let mut frame = [0.0f32; FRAME_SIZE];
        for sample in frame.iter_mut() {
            let mut x = src.prng;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            src.prng = x;
            let white = (x as f32 / u32::MAX as f32) * 2.0 - 1.0;
            // Heavy low-pass turns white noise into a fan-like room rumble.
            src.lp = 0.99 * src.lp + 0.01 * white;
            *sample = src.lp;
        }
        frame
    }

    #[test]
    fn silence_is_transparent_and_quiet() {
        let mut rn = Rnnoise::new();
        let frame = [0.0f32; FRAME_SIZE];
        for _ in 0..4 {
            let mut gains = [0.0f32; NB_BANDS];
            let vad = rn.analyze_frame(&frame, &mut gains);
            assert_eq!(vad, 0.0);
            assert!(gains.iter().all(|&g| g == 1.0));
        }
    }

    #[test]
    fn voiced_signal_scores_above_noise() {
        let mut rn_voice = Rnnoise::new();
        let mut rn_noise = Rnnoise::new();
        let mut phase = 0.0f32;
        let mut src = NoiseSource {
            prng: 0x1234_5678,
            lp: 0.0,
        };
        let (mut voice_vad, mut noise_vad) = (0.0f32, 0.0f32);
        let (mut voice_gain, mut noise_gain) = (0.0f32, 0.0f32);
        const FRAMES: usize = 30;
        for _ in 0..FRAMES {
            let vf = voiced_frame(&mut phase);
            let nf = noise_frame(&mut src);
            let mut vg = [0.0f32; NB_BANDS];
            let mut ng = [0.0f32; NB_BANDS];
            let vv = rn_voice.analyze_frame(&vf, &mut vg);
            let nv = rn_noise.analyze_frame(&nf, &mut ng);
            assert!((0.0..=1.0).contains(&vv) && (0.0..=1.0).contains(&nv));
            assert!(vg.iter().chain(ng.iter()).all(|&g| (0.0..=1.0).contains(&g)));
            voice_vad += vv;
            noise_vad += nv;
            voice_gain += vg.iter().sum::<f32>() / NB_BANDS as f32;
            noise_gain += ng.iter().sum::<f32>() / NB_BANDS as f32;
        }
        assert!(
            voice_vad > noise_vad + 10.0,
            "VAD sums: voice {voice_vad}, noise {noise_vad}"
        );
        assert!(
            voice_gain > noise_gain + 10.0,
            "mean gain sums: voice {voice_gain}, noise {noise_gain}"
        );
    }

    #[test]
    fn non_finite_inputs_are_sanitized() {
        let mut bad = Rnnoise::new();
        let mut clean = Rnnoise::new();
        let mut phase = 0.0f32;
        let mut noise = [0.0f32; FRAME_SIZE];
        noise[7] = f32::NAN;
        noise[100] = f32::INFINITY;
        noise[200] = f32::NEG_INFINITY;
        noise[300] = f32::MAX;
        let zeros = [0.0f32; FRAME_SIZE];
        let mut bad_gains = [0.0f32; NB_BANDS];
        let mut clean_gains = [0.0f32; NB_BANDS];
        let bad_vad = bad.analyze_frame(&noise, &mut bad_gains);
        let clean_vad = clean.analyze_frame(&zeros, &mut clean_gains);
        assert!(bad_vad.is_finite() && (0.0..=1.0).contains(&bad_vad));
        assert!(bad_gains.iter().all(|&g| g.is_finite() && (0.0..=1.0).contains(&g)));
        assert_eq!(bad_vad.to_bits(), clean_vad.to_bits());
        assert_eq!(bad_gains.map(f32::to_bits), clean_gains.map(f32::to_bits));

        // A voiced signal followed by poisoned frames must still stay finite and bounded.
        for _ in 0..8 {
            let vf = voiced_frame(&mut phase);
            let vv = bad.analyze_frame(&vf, &mut bad_gains);
            assert!(vv.is_finite() && (0.0..=1.0).contains(&vv));
        }
        let mut poisoned = [0.0f32; FRAME_SIZE];
        poisoned[0] = f32::NAN;
        poisoned[1] = f32::INFINITY;
        for _ in 0..4 {
            let v = bad.analyze_frame(&poisoned, &mut bad_gains);
            assert!(v.is_finite() && (0.0..=1.0).contains(&v));
            assert!(bad_gains.iter().all(|&g| g.is_finite() && (0.0..=1.0).contains(&g)));
        }
    }

    #[test]
    fn reset_restores_initial_state() {
        fn run(rn: &mut Rnnoise) -> Vec<(u32, [u32; NB_BANDS])> {
            let mut phase = 0.0f32;
            let mut src = NoiseSource {
                prng: 0x9e37_79b9,
                lp: 0.0,
            };
            let mut out = Vec::new();
            for i in 0..8 {
                let input = if i % 2 == 0 {
                    voiced_frame(&mut phase)
                } else {
                    noise_frame(&mut src)
                };
                let mut gains = [0.0f32; NB_BANDS];
                let vad = rn.analyze_frame(&input, &mut gains);
                out.push((vad.to_bits(), gains.map(f32::to_bits)));
            }
            out
        }

        let mut rn = Rnnoise::new();
        let first = run(&mut rn);
        rn.reset();
        let second = run(&mut rn);
        assert_eq!(first, second);
    }
}
