//! When the window may stop drawing 30 times a second, and what must wake it again.
//!
//! The window rests only while the regular frames would all show the same picture: every meter
//! empty, no display of a device moving, no work waiting for the tick. It is then drawn when
//! something happens. Input and MIDI ask for a frame themselves. Everything else that is
//! written by another thread is listed in [`App::watch`], which the shell looks at from a
//! helper thread at the rate of the regular frames. A slow frame every [`HEARTBEAT`] keeps the
//! tick going and catches what is not worth watching.
use super::{App, leveler, panels, strip};
use crate::builtin::{eq::Eq, gate::AdaptiveGate, ircapture, leveler::Leveler, voice::VoiceCleaner};
use crate::device::{DeviceRef, Processor};
use crate::shell::Rest;
use eframe::egui;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Time between frames at rest.
const HEARTBEAT: Duration = Duration::from_millis(500);
/// How long everything must have been still, so that a pause in speech, or work still running
/// after a click, does not change the pace.
pub(super) const HOLD: Duration = Duration::from_secs(2);
/// How often a missing audio server is looked for.
pub(super) const SERVER_RETRY: Duration = Duration::from_secs(1);

/// True once something no longer matches the picture. Called on the helper thread too.
type Check = Box<dyn Fn() -> bool + Send + Sync>;

/// State owned by this module.
#[derive(Default)]
pub struct State {
    /// The last time something moved.
    moved: Option<Instant>,
    /// The displays drawn in this frame, against what they show in it.
    displays: Vec<Check>,
    /// The same, handed to the helper thread for a rest.
    resting: Arc<Vec<Check>>,
    /// Loudness texts in tenths, and the load in percent, as this frame shows them.
    loudness: Vec<Option<i32>>,
    load: i32,
}

/// Whether the display of a built-in device differs from what it shows now.
fn display(dev: &DeviceRef) -> Option<Check> {
    fn check<T: Processor + 'static>(dev: &DeviceRef, moved: impl Fn(&T) -> bool + Send + Sync + 'static) -> Check {
        // Weak: a removed device must not live on here.
        let dev = Arc::downgrade(dev);
        Box::new(move || {
            dev.upgrade()
                .is_some_and(|d| d.imp.as_any().downcast_ref::<T>().is_some_and(&moved))
        })
    }
    let any = dev.imp.as_any();
    if let Some(d) = any.downcast_ref::<Leveler>() {
        let shown = leveler::reading(d);
        Some(check(dev, move |d: &Leveler| leveler::reading(d) != shown))
    } else if let Some(d) = any.downcast_ref::<VoiceCleaner>() {
        let shown = panels::removing(d);
        Some(check(dev, move |d: &VoiceCleaner| {
            panels::removing(d) != shown || d.learn_remaining_secs().is_some()
        }))
    } else if let Some(d) = any.downcast_ref::<AdaptiveGate>() {
        let shown = d.gain_and_threshold();
        Some(check(dev, move |d: &AdaptiveGate| {
            d.gain_and_threshold() != shown || d.is_triggered() || d.is_learning()
        }))
    } else if let Some(d) = any.downcast_ref::<Eq>() {
        let shown = d.measurements().live_gains();
        Some(check(dev, move |d: &Eq| {
            // Less than a fiftieth of a point in the largest view.
            let now = d.measurements().live_gains();
            now.iter().zip(&shown).any(|(a, b)| (a - b).abs() > 0.001)
        }))
    } else {
        None
    }
}

/// Wakes an open RL-EQ window whose spectrum has come to rest.
fn spectrum(dev: &DeviceRef) -> Check {
    let dev = Arc::downgrade(dev);
    Box::new(move || {
        dev.upgrade().is_some_and(|d| {
            d.imp
                .as_any()
                .downcast_ref::<Eq>()
                .is_some_and(|e| e.measurements().is_audible())
        })
    })
}

impl State {
    /// A device's display is about to be drawn: called before it reads anything, for the same
    /// reason as [`App::observe`].
    pub(super) fn shows(&mut self, dev: &DeviceRef) {
        self.displays.extend(display(dev));
    }

    /// The same for an RL-EQ window, which also shows the spectrum.
    pub(super) fn shows_spectrum(&mut self, dev: &DeviceRef) {
        self.shows(dev);
        self.displays.push(spectrum(dev));
    }
}

fn percent(load: f32) -> i32 {
    (load * 100.0).round() as i32
}

impl App {
    /// At the start of a frame, before anything is drawn: a value that changes while the frame
    /// is drawn then wakes the window once too often, never once too few.
    pub(super) fn observe(&mut self, ui: &egui::Ui) {
        let input = ui.input(|i| !i.events.is_empty() || i.pointer.any_down());
        let sound = self
            .chans
            .iter()
            .any(|c| c.disp.iter().any(|&peak| strip::meter_shows(peak)));
        let midi = self.last_midi.is_some_and(|t| t.elapsed() < HOLD);
        let waits = self.tick_waits();
        let state = &mut self.rest_ui;
        let mut displays = std::mem::take(&mut state.resting);
        if displays.is_empty() {
            displays = Arc::new(std::mem::take(&mut state.displays));
        }
        if input || sound || midi || waits || displays.iter().any(|moved| moved()) {
            state.moved = Some(Instant::now());
        }
        state.displays.clear();
        state.loudness.clear();
        state
            .loudness
            .extend(self.chans.iter().map(|c| strip::lufs_tenths(c.meter.lufs.get())));
        state.load = percent(self.engine.cpu.get());
    }

    /// Work that only the regular tick finishes, or that shows its progress.
    fn tick_waits(&self) -> bool {
        self.loading
            || self.scanning
            || self.dirty
            || self.core.history.pending
            || self.need_rebuild
            || self.need_sync
            || ircapture::is_pending()
            || self.top_ui.monitor.open
            || self.audio.as_ref().is_some_and(|b| b.ports_retiring())
    }

    /// After a frame: how long it stands unless something happens, or `None` while the next
    /// regular frame may look different.
    pub fn rest(&mut self) -> Option<Rest> {
        let moved = self.rest_ui.moved.get_or_insert_with(Instant::now);
        if moved.elapsed() < HOLD || self.tick_waits() || !self.bubbles.settled() {
            return None;
        }
        let retry = self.server_retry().unwrap_or(HEARTBEAT);
        Some(Rest {
            wait: HEARTBEAT.min(retry),
            stirred: self.watch(),
        })
    }

    /// True as soon as a regular frame would show or do something new.
    fn watch(&mut self) -> Box<dyn Fn() -> bool + Send> {
        let displays = Arc::new(std::mem::take(&mut self.rest_ui.displays));
        self.rest_ui.resting = displays.clone();
        let strips: Vec<_> = self
            .chans
            .iter()
            .zip(&self.rest_ui.loudness)
            .map(|(c, shown)| (c.meter.clone(), *shown))
            .collect();
        let (cpu, load) = (self.engine.cpu.clone(), self.rest_ui.load);
        let audio = self.audio.as_ref().map(|b| b.watch());
        #[cfg(target_os = "linux")]
        let programs = self.core.programs.watch();
        Box::new(move || {
            #[cfg(target_os = "linux")]
            if programs.as_ref().is_some_and(|news| news()) || crate::plugin::isolated::has_news() {
                return true;
            }
            strips.iter().any(|(m, shown)| {
                m.peak.iter().any(|p| strip::meter_shows(p.get())) || strip::lufs_tenths(m.lufs.get()) != *shown
            }) || displays.iter().any(|moved| moved())
                || audio.as_ref().is_some_and(|news| news())
                || crate::plugin::clap::LATENCY_CHANGED.load(std::sync::atomic::Ordering::Relaxed)
                || percent(cpu.get()) != load
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{DevKind, Live, load};
    use crate::dsp::eq::Band;
    use crate::model::{BUILTIN_2A, BUILTIN_EQ, BUILTIN_GATE, BUILTIN_VOICE, PluginDesc, Session};
    use crate::ui::frame::frame;

    /// A window without a screen, whose frames come every 33 ms of its own clock.
    struct Window {
        app: App,
        ctx: egui::Context,
        time: f64,
        /// When the last frame wanted the next one.
        asked: Duration,
        /// A capture of another test would keep the regular rate.
        _no_capture: parking_lot::MutexGuard<'static, ()>,
    }

    impl Window {
        fn new(devices: &[&str]) -> Window {
            let no_capture = ircapture::SERIAL.lock();
            let mut app = App::blank(Session::default());
            app.last_save = Instant::now() + Duration::from_secs(3600);
            for path in devices {
                let desc = PluginDesc::builtin(path, "Device");
                app.chans[0].live.push(Live::Dev(load(&desc, 48000.0, 256).unwrap()));
                app.chans[0].s.plugins.push(desc);
            }
            let mut w = Window {
                app,
                ctx: egui::Context::default(),
                time: 0.0,
                asked: Duration::ZERO,
                _no_capture: no_capture,
            };
            w.app.attach(&w.ctx);
            w
        }

        /// The picture of the next frame.
        fn frame(&mut self) -> Vec<egui::epaint::ClippedShape> {
            self.time += 0.033;
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1800.0, 900.0))),
                time: Some(self.time),
                ..Default::default()
            };
            let mut out = self.ctx.run_ui(input, |ui| frame(&mut self.app, ui));
            out.textures_delta.clear();
            self.asked = out.viewport_output[&egui::ViewportId::ROOT].repaint_delay;
            // The glass is a callback, new in every frame: what it shows is tested in `bubble`.
            out.shapes.retain(|s| !matches!(s.shape, egui::Shape::Callback(_)));
            out.shapes
        }

        /// The next frame, as if nothing had moved for long before it. Its picture and its rest.
        fn later(&mut self) -> (Vec<egui::epaint::ClippedShape>, Option<Rest>) {
            self.app.rest_ui.moved = Instant::now().checked_sub(HOLD);
            let picture = self.frame();
            (picture, self.app.rest())
        }

        /// Frames until the window rests.
        fn settle(&mut self) -> (Vec<egui::epaint::ClippedShape>, Rest) {
            for _ in 0..3000 {
                if let (picture, Some(rest)) = self.later() {
                    return (picture, rest);
                }
            }
            panic!("the window never rests");
        }

        /// White noise through a device.
        fn play(&self, device: usize, level: f32) {
            let Live::Dev(d) = &self.app.chans[0].live[device] else {
                panic!()
            };
            let mut seed = 1u32;
            for _ in 0..12 {
                let mut l: [f32; 256] = std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    level * (seed as i32 as f32 / i32::MAX as f32)
                });
                let mut r = l;
                d.imp.process(&mut l, &mut r);
            }
        }

        fn peak(&self, db: f32) {
            self.app.chans[0].meter.peak[0].raise(10f32.powf(db / 20.0));
        }
    }

    #[test]
    fn it_rests_only_once_everything_was_still_for_a_while() {
        let mut w = Window::new(&[]);
        w.frame();
        assert!(w.app.rest().is_none(), "right after the start");
        assert!(w.later().1.is_some());
        w.peak(-6.0);
        assert!(w.later().1.is_none(), "a meter is up");
        // The meter falls at the regular rate, and then the wait starts anew.
        while w.app.chans[0].disp[0] > 1e-4 {
            w.frame();
            assert!(w.app.rest().is_none());
        }
        w.settle();
    }

    /// From loud sound to silence: whenever the window would rest, the next regular frame shows
    /// the same picture, or the rest ends before it.
    fn follow_to_silence(names: &[&str], fader_up: bool, windows: bool) {
        let mut w = Window::new(names);
        let devices: Vec<_> = w.app.chans[0]
            .live
            .iter()
            .filter_map(|l| if let Live::Dev(d) = l { Some(d.clone()) } else { None })
            .collect();
        for d in devices.iter().filter(|_| windows) {
            match d.kind {
                DevKind::Eq => w.app.panel_ui.eqs.open(&w.ctx, d),
                DevKind::Leveler => w.app.panel_ui.levelers.open(&w.ctx, d),
                _ => {}
            }
        }
        for (i, d) in devices.iter().enumerate() {
            if let Some(eq) = d.imp.as_any().downcast_ref::<Eq>() {
                let mut settings = eq.settings();
                settings.bands.push(Band {
                    dynamic: true,
                    range: -12.0,
                    auto: false,
                    ..Band::default()
                });
                eq.set_settings(settings);
                assert!(eq.wait_for_build(Duration::from_secs(10)));
            }
            w.play(i, 0.5);
        }
        if fader_up {
            w.peak(0.0);
            w.app.chans[0].meter.lufs.set(-12.0);
        }
        let loud = w.frame();
        let mut shown: Option<(Vec<egui::epaint::ClippedShape>, Rest)> = None;
        let mut rested = 0;
        for n in 0..250 {
            for i in 0..names.len() {
                w.play(i, 0.0);
            }
            if n == 90 {
                w.app.chans[0].meter.lufs.set(f32::NEG_INFINITY);
            }
            let stirred = shown.as_ref().is_some_and(|(_, rest)| (rest.stirred)());
            let (picture, rest) = w.later();
            if let Some((before, _)) = shown {
                assert!(stirred || picture == before, "{names:?}: frame {n} is missed");
                rested += 1;
            }
            shown = rest
                .filter(|_| w.asked > Duration::from_millis(33))
                .map(|rest| (picture, rest));
        }
        assert!(rested > 50, "{names:?}: {rested}");
        assert!(shown.is_some_and(|(picture, _)| picture != loud), "{names:?}");
    }

    const DISPLAYS: [&str; 4] = [BUILTIN_VOICE, BUILTIN_GATE, BUILTIN_EQ, BUILTIN_2A];

    #[test]
    fn no_rest_misses_a_change() {
        follow_to_silence(&DISPLAYS, true, true);
    }

    /// With the fader down only the device moves. Each alone, so that none hides another.
    #[test]
    fn no_rest_misses_a_change_of_a_single_device() {
        for name in DISPLAYS {
            follow_to_silence(&[name], false, false);
        }
        follow_to_silence(&[BUILTIN_EQ], false, true);
        follow_to_silence(&[BUILTIN_2A], false, true);
    }

    /// The first frame after a rest comes half a second after the one before it.
    #[test]
    fn colours_fade_in_after_a_rest_as_they_do_otherwise() {
        let mut w = Window::new(&[]);
        w.settle();
        w.peak(-3.0);
        w.time += HEARTBEAT.as_secs_f64();
        w.frame();
        let share = w.app.bubbles.share(w.app.chans[0].s.id);
        assert!(share > 0.0 && share < 0.5, "{share}");
        // A preset can take the meters down at once. The colours still fade.
        w.app.chans[0].disp = [0.0; 2];
        while w.app.bubbles.share(w.app.chans[0].s.id) > 0.0 {
            assert!(w.app.rest().is_none());
            w.later();
        }
    }

    #[test]
    fn sound_and_numbers_end_the_rest_and_hidden_noise_does_not() {
        let mut w = Window::new(&[]);
        let (picture, rest) = w.settle();
        assert_eq!(rest.wait, HEARTBEAT);
        w.peak(-70.5);
        w.app.chans[0].meter.lufs.set(-71.0);
        w.app.engine.cpu.set(0.004);
        assert!(!(rest.stirred)());
        assert!(w.frame() == picture, "it would have shown");
        w.peak(-69.5);
        assert!((rest.stirred)());
        assert!(w.frame() != picture, "the meter shows from the same level on");

        let (_, rest) = w.settle();
        w.app.chans[0].meter.lufs.set(-60.0);
        assert!((rest.stirred)());
        // A number alone needs one frame, not the regular rate.
        let (_, rest) = w.later();
        let rest = rest.unwrap();
        assert!(!(rest.stirred)());
        w.app.engine.cpu.set(0.02);
        assert!((rest.stirred)());
    }

    #[test]
    fn device_displays_end_the_rest() {
        // Voice shows what it takes away, which is nothing of a loud sound.
        for (name, level) in [(BUILTIN_VOICE, 1e-3), (BUILTIN_GATE, 1e-3), (BUILTIN_2A, 0.5)] {
            let mut w = Window::new(&[name]);
            let (_, rest) = w.settle();
            assert!(!(rest.stirred)(), "{name}");
            w.play(0, level);
            assert!((rest.stirred)(), "{name}");
            assert!(w.later().1.is_none(), "{name} moves");
        }
    }

    #[test]
    fn an_open_eq_window_rests_in_silence_and_wakes_with_the_sound() {
        let mut w = Window::new(&[BUILTIN_EQ]);
        let Live::Dev(eq) = &w.app.chans[0].live[0] else {
            panic!()
        };
        let eq = eq.clone();
        w.app.panel_ui.eqs.open(&w.ctx, &eq);
        for _ in 0..8 {
            w.play(0, 0.5);
        }
        w.frame();
        // A level far under every meter still shows in the spectrum.
        for level in [0.5, 1e-6] {
            w.play(0, level);
            assert!(w.later().1.is_none(), "{level}");
        }
        for _ in 0..16 {
            w.play(0, 0.0);
        }
        // The columns fall for some seconds.
        for _ in 0..600 {
            w.frame();
        }
        let (picture, rest) = w.settle();
        w.play(0, 0.0);
        assert!(!(rest.stirred)());
        assert!(w.frame() == picture);
        w.play(0, 1e-6);
        assert!((rest.stirred)());
    }

    #[test]
    fn waiting_work_keeps_the_regular_rate() {
        type Set = fn(&mut App, bool);
        let set: [(&str, Set); 5] = [
            ("scan", |a, on| a.scanning = on),
            ("unsaved", |a, on| a.dirty = on),
            ("undo entry", |a, on| a.core.history.pending = on),
            ("monitor", |a, on| a.top_ui.monitor.open = on),
            ("rebuild", |a, on| a.need_rebuild = on),
        ];
        let mut w = Window::new(&[]);
        for (what, set) in set {
            w.settle();
            set(&mut w.app, true);
            assert!(w.app.rest().is_none(), "{what}");
            set(&mut w.app, false);
        }
        // Playing a controller is shown by a light that goes out by itself.
        w.app.last_midi = Some(Instant::now());
        assert!(w.later().1.is_none());
    }

    #[test]
    fn a_new_latency_does_not_wait_for_the_slow_frame() {
        let mut w = Window::new(&[]);
        let (_, rest) = w.settle();
        // The tick of another test may take the flag before the look.
        assert!((0..1000).any(|_| {
            crate::plugin::clap::LATENCY_CHANGED.store(true, std::sync::atomic::Ordering::Relaxed);
            (rest.stirred)()
        }));
    }
}
