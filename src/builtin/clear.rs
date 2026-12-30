//! Clear. Noise reduction amount, state and reduction meter.
use crate::device::{Param, Processor};
use crate::dsp::clear;
use crate::util::AtomicF32;
use parking_lot::Mutex;
use std::any::Any;
use std::sync::atomic::{AtomicU64, Ordering};

/// Stereo noise reduction with a fixed processing latency.
pub struct Clear {
    /// Amount.
    params: [Param; 1],
    dsp: Mutex<clear::Clear>,
    sr: AtomicU64,
    removing: AtomicF32,
}

impl Default for Clear {
    fn default() -> Self {
        Self::new()
    }
}

impl Clear {
    /// Full noise reduction by default.
    pub fn new() -> Self {
        Self {
            params: [Param::new("Amount", "%", 0.0, 100.0, 100.0)],
            dsp: Mutex::new(clear::Clear::new(48_000.0)),
            sr: AtomicU64::new(48_000.0_f64.to_bits()),
            removing: AtomicF32::new(0.0),
        }
    }

    fn sample_rate(&self) -> f64 {
        f64::from_bits(self.sr.load(Ordering::Relaxed))
    }

    /// Reduction of the last completed block in dB (`-40.0..=0.0`).
    pub fn removing(&self) -> f32 {
        self.removing.get()
    }

    #[cfg(test)]
    pub(crate) fn set_removing(&self, db: f32) {
        self.removing.set(db);
    }
}

impl Processor for Clear {
    fn prepare(&self, sr: f64, max_block: usize) {
        let sr = clear::sanitize_sr(sr);
        self.sr.store(sr.to_bits(), Ordering::Relaxed);
        self.dsp.lock().prepare(sr, max_block);
        self.removing.set(0.0);
    }

    fn process(&self, l: &mut [f32], r: &mut [f32]) {
        let Some(mut dsp) = self.dsp.try_lock() else { return };
        let amount = self.params[0].get();
        let removed = dsp.process(l, r, amount);
        self.removing.set(removed);
    }

    fn latency_samples(&self) -> usize {
        clear::latency_samples(self.sample_rate())
    }

    fn params(&self) -> &[Param] {
        &self.params
    }

    fn state(&self) -> Vec<u8> {
        super::params_state(&self.params)
    }

    fn set_state(&self, bytes: &[u8]) {
        super::set_params_state(&self.params, bytes);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(words: &[f32]) -> Vec<u8> {
        words.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn default_amount_and_state() {
        let dev = Clear::new();
        assert_eq!(dev.params().len(), 1);
        let p = &dev.params()[0];
        assert_eq!(
            (p.name, p.unit, p.min, p.max, p.default, p.get()),
            ("Amount", "%", 0.0, 100.0, 100.0, 100.0)
        );
        assert_eq!(dev.state(), 100.0_f32.to_le_bytes());
        assert_eq!(dev.state(), bytes(&[100.0]));
        assert_eq!(dev.removing(), 0.0);
        assert!(!dev.is_busy());
        assert!(!dev.has_sidechain());
    }

    #[test]
    fn state_round_trip() {
        let a = Clear::new();
        a.params[0].set(35.0);
        let b = Clear::default();
        b.set_state(&a.state());
        assert_eq!(b.state(), a.state());
        assert_eq!(b.params[0].get(), 35.0);
        let c = Clear::new();
        c.params[0].set(0.0);
        let d = Clear::new();
        d.set_state(&c.state());
        assert_eq!(d.params[0].get(), 0.0);
    }

    #[test]
    fn amount_clamps_and_bad_values_restore_default() {
        let dev = Clear::new();
        dev.params[0].set(-5.0);
        assert_eq!(dev.params[0].get(), 0.0);
        dev.params[0].set(150.0);
        assert_eq!(dev.params[0].get(), 100.0);
        dev.params[0].set(50.0);
        assert_eq!(dev.params[0].get(), 50.0);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            dev.params[0].set(bad);
            assert_eq!(dev.params[0].get(), 100.0);
            dev.params[0].set(50.0);
        }
    }

    #[test]
    fn truncated_states_leave_current_amount_untouched() {
        let dev = Clear::new();
        dev.params[0].set(42.0);
        let before = dev.state();
        for len in 0..4 {
            dev.set_state(&vec![0xff; len]);
            assert_eq!(dev.params[0].get(), 42.0, "{len} bytes");
            assert_eq!(dev.state(), before, "{len} bytes");
        }
        // A full four-byte state still restores, even with trailing bytes.
        dev.set_state(&[0x00, 0x00, 0x48, 0x42, 0x99, 0x99]);
        assert_eq!(dev.params[0].get(), 50.0);
    }

    #[test]
    fn latency_is_fixed_and_ignores_amount() {
        let dev = Clear::new();
        dev.prepare(48_000.0, 128);
        assert_eq!(dev.latency_samples(), 480);
        for amount in [100.0, 50.0, 0.0, 100.0] {
            dev.params[0].set(amount);
            let mut l = vec![0.5; 128];
            let mut r = vec![-0.5; 128];
            dev.process(&mut l, &mut r);
            assert_eq!(dev.latency_samples(), 480, "amount {amount}");
        }
    }

    #[test]
    fn prepare_sanitizes_sample_rate_and_resets_removing() {
        let dev = Clear::new();
        for sr in [0.0, -48_000.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            dev.sr.store(44_100.0_f64.to_bits(), Ordering::Relaxed);
            dev.prepare(sr, 128);
            assert_eq!(dev.sample_rate(), 48_000.0, "sample rate {sr}");
            assert_eq!(dev.latency_samples(), 480, "sample rate {sr}");
        }
        dev.prepare(44_100.0, 128);
        assert_eq!(dev.sample_rate(), 44_100.0);
        dev.removing.set(-12.5);
        dev.prepare(44_100.0, 128);
        assert_eq!(dev.removing(), 0.0);
    }

    #[test]
    fn impulse_peak_matches_latency_at_zero_and_full_amount() {
        let dev = Clear::new();
        const BLOCK: usize = 128;
        for amount in [0.0_f32, 100.0] {
            dev.prepare(48_000.0, BLOCK);
            dev.params[0].set(amount);
            let latency = dev.latency_samples();
            assert_eq!(latency, 480);
            let len = latency + 2 * BLOCK;
            let mut l = vec![0.0_f32; len];
            let mut r = vec![0.0_f32; len];
            l[10] = 0.5;
            r[10] = 0.5;
            for (l, r) in l.chunks_mut(BLOCK).zip(r.chunks_mut(BLOCK)) {
                dev.process(l, r);
            }
            let peak = |samples: &[f32]| {
                samples
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
                    .map(|(i, _)| i)
                    .unwrap()
            };
            assert_eq!(peak(&l), latency + 10, "left, amount {amount}");
            assert_eq!(peak(&r), latency + 10, "right, amount {amount}");
        }
    }
}
