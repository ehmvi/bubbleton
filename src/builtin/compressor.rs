//! RL-8 parameters, saved state and realtime meters.
use super::{params_state, set_params_state};
use crate::device::{Param, Processor};
use crate::dsp::compressor::{self, DistMode, RATIO_COUNT};
use crate::util::AtomicF32;
use parking_lot::Mutex;
use std::any::Any;

/// The tile and editor window read the same atomic meters without touching the audio lock.
pub struct Compressor {
    params: [Param; 8],
    dsp: Mutex<compressor::Compressor>,
    reduction: AtomicF32,
    dist_glow: AtomicF32,
}

impl Default for Compressor {
    fn default() -> Self {
        Self {
            params: [
                Param::new("Input", "", 0.0, 10.0, 5.0),
                Param::new("Attack", "", 0.0, 10.0, 4.0),
                Param::new("Release", "", 0.0, 10.0, 4.0),
                Param::new("Output", "", 0.0, 10.0, 5.0),
                Param::new("Ratio", "", 0.0, (RATIO_COUNT - 1) as f32, 3.0),
                Param::new("Dist", "", 0.0, 2.0, 0.0),
                Param::new("HP", "on", 0.0, 1.0, 0.0),
                Param::new("Mix", "%", 0.0, 100.0, 100.0),
            ],
            dsp: Mutex::new(compressor::Compressor::new(48000.0)),
            reduction: AtomicF32::default(),
            dist_glow: AtomicF32::default(),
        }
    }
}

impl Compressor {
    /// Gain reduction (<= 0.0 dB) and smoothed distortion drive intensity (0.0..=1.0).
    pub fn meters(&self) -> (f32, f32) {
        (self.reduction.get(), self.dist_glow.get())
    }
}

impl Processor for Compressor {
    fn prepare(&self, sr: f64, _: usize) {
        *self.dsp.lock() = compressor::Compressor::new(sr);
        self.reduction.set(0.0);
        self.dist_glow.set(0.0);
    }

    fn process(&self, l: &mut [f32], r: &mut [f32]) {
        let Some(mut dsp) = self.dsp.try_lock() else { return };
        let [input, attack, release, output, ratio, dist, hp, mix] = &self.params;
        let settings = compressor::Settings {
            input: input.get(),
            attack: attack.get(),
            release: release.get(),
            output: output.get(),
            ratio: (ratio.get().round().max(0.0) as usize).min(RATIO_COUNT - 1),
            dist: DistMode::from_param(dist.get()),
            hp: hp.get() >= 0.5,
            mix: mix.get(),
        };
        let (gr, glow) = dsp.process(l, r, settings);
        self.reduction.set(gr);
        self.dist_glow.set(glow);
    }

    fn params(&self) -> &[Param] {
        &self.params
    }

    fn state(&self) -> Vec<u8> {
        params_state(&self.params)
    }

    fn set_state(&self, bytes: &[u8]) {
        set_params_state(&self.params, bytes);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{builtin, device::DevKind, model::BUILTIN_8};

    #[test]
    fn registration_state_round_trip_and_short_state() {
        let (kind, dev) = builtin::create(BUILTIN_8).unwrap();
        assert_eq!(kind, DevKind::Compressor);
        assert_eq!(
            dev.params().iter().map(|p| p.name).collect::<Vec<_>>(),
            ["Input", "Attack", "Release", "Output", "Ratio", "Dist", "HP", "Mix"]
        );
        for (p, value) in dev.params().iter().zip([7.5, 2.0, 6.5, 4.5, 7.0, 2.0, 1.0, 65.0]) {
            p.set(value);
        }
        let restored = Compressor::default();
        restored.set_state(&dev.state());
        assert_eq!(restored.state(), dev.state());
        // A truncated state leaves all controls intact.
        restored.set_state(&dev.state()[..31]);
        assert_eq!(restored.state(), dev.state());
        let fresh = Compressor::default();
        fresh.set_state(&dev.state()[..12]);
        assert_eq!(
            fresh.params.each_ref().map(Param::get),
            [5.0, 4.0, 4.0, 5.0, 3.0, 0.0, 0.0, 100.0]
        );
        restored.set_state(
            &[f32::NAN, -1.0, 99.0, f32::INFINITY, 12.0, 5.0, 2.0, 150.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        );
        assert_eq!(
            restored.params.each_ref().map(Param::get),
            [5.0, 0.0, 10.0, 5.0, 7.0, 2.0, 1.0, 100.0]
        );
    }

    #[test]
    fn no_latency_and_prepare_clears_audio_history_only() {
        let dev = Compressor::default();
        dev.params[0].set(8.0);
        dev.params[5].set(1.0); // Dist 2
        let state = dev.state();
        assert_eq!(dev.latency_samples(), 0);
        let mut l = [0.6; 512];
        let mut r = [0.6; 512];
        dev.process(&mut l, &mut r);
        assert!(dev.meters().0 < 0.0 && dev.meters().1 > 0.0);
        dev.prepare(96000.0, 128);
        assert_eq!(dev.meters(), (0.0, 0.0));
        assert_eq!(dev.state(), state);
        let mut silence = [0.0; 128];
        dev.process(&mut silence, &mut [0.0; 128]);
        assert_eq!(silence, [0.0; 128]);
    }
}
