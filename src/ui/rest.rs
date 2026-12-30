//! When the window may stop drawing 30 times a second, and what must wake it again.
//!
//! The window rests only while the regular frames would all show the same picture: every meter
//! empty, no display of a device moving, no work waiting for the tick. It is then drawn when
//! something happens. Input and MIDI ask for a frame themselves. Everything else that is
//! written by another thread is listed in [`App::watch`], which the shell looks at from a
//! helper thread at the rate of the regular frames. A slow frame every [`HEARTBEAT`] keeps the
//! tick going and catches what is not worth watching. `shell::wake`, which tells of an audio server
//! that is back, ends a rest too.
//!
//! Nothing here can be forgotten quietly: a new field of [`App`], of its state, of the engine's
//! handle or of the meters, and a new kind of device, do not compile until their rule is written.
//! A display of a built-in device that moves with the sound without a rule fails a test below.
use super::{App, compressor, leveler, panels, strip};
use crate::builtin::{
    clear::Clear, compressor::Compressor, eq::Eq, gate::AdaptiveGate, ircapture, leveler::Leveler, voice::VoiceCleaner,
};
use crate::device::{self, DevKind, DeviceRef, Processor};
use crate::engine::{EngineHandle, Meter};
use crate::shell::Rest;
use eframe::egui;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Time between frames at rest.
const HEARTBEAT: Duration = Duration::from_millis(500);
/// How long everything must have been still, so that a pause in speech, or work still running
/// after a click, does not change the pace.
pub(super) const HOLD: Duration = Duration::from_secs(2);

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

/// Whether the tile or the window of a device differs from what it shows now. `None` if it only
/// follows the input and the tick, or asks for its frames itself.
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
    // No `_`: a new kind must say how its picture moves.
    match dev.kind {
        DevKind::Leveler => {
            let shown = leveler::reading(any.downcast_ref()?);
            Some(check(dev, move |d: &Leveler| leveler::reading(d) != shown))
        }
        DevKind::Compressor => {
            let shown = compressor::reading(any.downcast_ref()?);
            Some(check(dev, move |d: &Compressor| compressor::reading(d) != shown))
        }
        DevKind::Voice => {
            let shown = panels::removing(any.downcast_ref()?);
            Some(check(dev, move |d: &VoiceCleaner| {
                panels::removing(d) != shown || d.learn_remaining_secs().is_some()
            }))
        }
        DevKind::Clear => {
            let shown = panels::clear_removing(any.downcast_ref()?);
            Some(check(dev, move |d: &Clear| panels::clear_removing(d) != shown))
        }
        DevKind::Gate => {
            let shown = any.downcast_ref::<AdaptiveGate>()?.gain_and_threshold();
            Some(check(dev, move |d: &AdaptiveGate| {
                d.gain_and_threshold() != shown || d.is_triggered() || d.is_learning()
            }))
        }
        DevKind::Eq => {
            let shown = any.downcast_ref::<Eq>()?.measurements().live_gains();
            Some(check(dev, move |d: &Eq| d.measurements().live_gains() != shown))
        }
        DevKind::Vst2 | DevKind::Vst3 | DevKind::Clap => {
            // Its editor's own close button. In a process of its own, `poll` tells of it.
            let (shown, dev) = (dev.imp.editor_open(), Arc::downgrade(dev));
            Some(Box::new(move || {
                dev.upgrade().is_some_and(|d| d.imp.editor_open() != shown)
            }))
        }
        // The tuner asks for its frames; a capture is work of the tick.
        DevKind::Tuner | DevKind::IrCapture => None,
        DevKind::Limiter | DevKind::Utility | DevKind::IrLoader => None,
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
        // No `..`: a new field must say whether the tick does something about it by itself, or
        // whether another thread changes it (then it belongs in `watch`).
        let App {
            loading,
            scanning,
            // `save_waits` looks at it.
            dirty: _,
            need_rebuild,
            need_sync,
            top_ui,
            audio,
            core,
            // `observe` and `watch` look at these.
            chans: _,
            engine: _,
            last_midi: _,
            bubbles: _,
            rest_ui: _,
            // It asks for a frame with every message.
            midi: _,
            // The rest changes by input only, or by the tick for one of the reasons above, or
            // belongs to a window that asks for its own frames.
            sess: _,
            sel: _,
            cur: _,
            devsel: _,
            rename: _,
            map_mode: _,
            armed: _,
            map_ctrls: _,
            last_save: _,
            status: _,
            show_prefs: _,
            browser: _,
            whats_new: _,
            cmds: _,
            missing_plugins: _,
            frame_ui: _,
            mixer_ui: _,
            strip_ui: _,
            dev_ui: _,
            panel_ui: _,
            browser_ui: _,
            prefs_ui: _,
            dialog_ui: _,
        } = self;
        *loading
            || *scanning
            || self.save_waits()
            || *need_rebuild
            || *need_sync
            || core.tick_waits()
            || ircapture::is_pending()
            || top_ui.monitor.open
            || audio.as_ref().is_some_and(|b| b.ports_retiring())
    }

    /// After a frame: how long it stands unless something happens, or `None` while the next
    /// regular frame may look different.
    pub fn rest(&mut self) -> Option<Rest> {
        let moved = self.rest_ui.moved.get_or_insert_with(Instant::now);
        if moved.elapsed() < HOLD || self.tick_waits() || !self.bubbles.settled() {
            return None;
        }
        Some(Rest {
            wait: self.next_poll().unwrap_or(HEARTBEAT).min(HEARTBEAT),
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
        let mut told = Vec::new();
        for c in &self.chans {
            device::for_each(&c.live, &mut |d| told.push(Arc::downgrade(d)));
        }
        // No `..`: what else the engine publishes must be watched, if it is shown.
        let EngineHandle {
            cpu,
            engine: _,
            park: _,
        } = &self.engine;
        let (cpu, load) = (cpu.clone(), self.rest_ui.load);
        let audio = self.audio.as_ref().map(|b| b.watch());
        #[cfg(target_os = "linux")]
        let programs = self.core.programs.watch();
        Box::new(move || {
            #[cfg(target_os = "linux")]
            if programs.as_ref().is_some_and(|news| news()) || crate::plugin::isolated::has_news() {
                return true;
            }
            strips.iter().any(|(m, shown)| {
                // Only the Performance Monitor shows parking, and it never rests.
                let Meter { peak, lufs, parked: _ } = &**m;
                peak.iter().any(|p| strip::meter_shows(p.get())) || strip::lufs_tenths(lufs.get()) != *shown
            }) || displays.iter().any(|moved| moved())
                || told.iter().any(|d| d.upgrade().is_some_and(|d| d.invalid.is_new()))
                || audio.as_ref().is_some_and(|news| news())
                || crate::plugin::clap::LATENCY_CHANGED.load(std::sync::atomic::Ordering::Relaxed)
                || percent(cpu.get()) != load
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{Live, load};
    use crate::dsp::eq::Band;
    use crate::model::{
        BUILTIN_2A, BUILTIN_8, BUILTIN_CLEAR, BUILTIN_EQ, BUILTIN_GATE, BUILTIN_TUNER, BUILTIN_VOICE, PluginDesc,
        Session,
    };
    use crate::ui::frame::frame;

    type Picture = Vec<egui::epaint::ClippedShape>;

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
        fn frame(&mut self) -> Picture {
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
        fn later(&mut self) -> (Picture, Option<Rest>) {
            self.app.rest_ui.moved = Instant::now().checked_sub(HOLD);
            let picture = self.frame();
            (picture, self.app.rest())
        }

        /// Frames until the window rests.
        fn settle(&mut self) -> (Picture, Rest) {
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

    /// Plays a short burst, then up from silence and down again: whenever the window would rest, the
    /// next regular frame shows the same picture, or the rest ends before it. Returns whether
    /// the picture ever moved, and in how many frames it could rest; `None` without a window.
    fn follow(names: &[&str], fader_up: bool, windows: bool) -> Option<(bool, usize)> {
        let mut w = Window::new(names);
        let devices: Vec<_> = w.app.chans[0]
            .live
            .iter()
            .filter_map(|l| if let Live::Dev(d) = l { Some(d.clone()) } else { None })
            .collect();
        for d in &devices {
            let opened = windows && w.app.panel_ui.open_window(&w.ctx, d);
            if windows && !opened && names.len() == 1 {
                return None;
            }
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
        }
        // The first frames lay out the texts and the windows.
        for _ in 0..3 {
            w.frame();
        }
        let silent = w.frame();
        let mut shown: Option<(Picture, Rest)> = None;
        let (mut moved, mut rested) = (false, 0);
        for n in 0..450 {
            let level = match n {
                5 => 0.5,
                230..280 => [1e-6, 1e-4, 1e-3, 0.05, 0.5][(n - 230) / 10],
                _ => 0.0,
            };
            for i in 0..names.len() {
                w.play(i, level);
            }
            if fader_up && n == 50 {
                w.peak(0.0);
                w.app.chans[0].meter.lufs.set(-12.0);
            }
            if n == 150 {
                w.app.chans[0].meter.lufs.set(f32::NEG_INFINITY);
            }
            let stirred = shown.as_ref().is_some_and(|(_, rest)| (rest.stirred)());
            let (picture, rest) = w.later();
            if let Some((before, _)) = shown {
                assert!(stirred || picture == before, "{names:?}: frame {n} is missed");
                rested += 1;
            }
            moved |= picture != silent;
            shown = rest
                .filter(|_| w.asked > Duration::from_millis(33))
                .map(|rest| (picture, rest));
        }
        Some((moved, rested))
    }

    #[test]
    fn no_rest_misses_a_change() {
        let (moved, rested) = follow(
            &[
                BUILTIN_VOICE,
                BUILTIN_GATE,
                BUILTIN_CLEAR,
                BUILTIN_EQ,
                BUILTIN_2A,
                BUILTIN_8,
            ],
            true,
            true,
        )
        .unwrap();
        assert!(moved && rested > 50, "{rested}");
    }

    /// With the fader down only the device moves. Each alone, so that none hides another, and all
    /// there are, so that a new one cannot be forgotten.
    #[test]
    fn no_rest_misses_a_change_of_a_single_device() {
        let mut moving = Vec::new();
        for (name, _) in crate::builtin::LIST {
            for windows in [false, true] {
                let Some((moved, rested)) = follow(&[name], false, windows) else {
                    continue;
                };
                // The tuner always asks for the regular frames.
                assert!(rested > 50 || *name == BUILTIN_TUNER, "{name}: {rested}");
                if moved && !moving.contains(name) {
                    moving.push(*name);
                }
            }
        }
        for name in [
            BUILTIN_VOICE,
            BUILTIN_GATE,
            BUILTIN_CLEAR,
            BUILTIN_EQ,
            BUILTIN_2A,
            BUILTIN_8,
        ] {
            assert!(moving.contains(&name), "the test does not move {name}");
        }
    }

    /// Everything that opens over the mixer: it rests with the same picture, or asks for its
    /// frames itself.
    #[test]
    fn open_panels_do_not_move_in_a_rest() {
        type Open = fn(&mut App);
        let set: [(&str, Open); 7] = [
            ("settings", |a| a.show_prefs = true),
            ("browser", |a| {
                a.browser = Some(crate::ui::BrowserTarget { strip: 0, chain: None });
            }),
            ("news", |a| a.whats_new = true),
            ("save preset", |a| a.dialog_ui.save = Some("Name".into())),
            ("map mode", |a| a.map_mode = true),
            ("rename", |a| a.rename = Some((0, "Name".into()))),
            ("status", |a| a.status = "Text".into()),
        ];
        for (what, open) in set {
            let mut w = Window::new(&[]);
            open(&mut w.app);
            let mut shown: Option<Picture> = None;
            for n in 0..90 {
                let (picture, rest) = w.later();
                if let Some(before) = shown {
                    assert!(picture == before, "{what}: frame {n} is missed");
                }
                shown = (rest.is_some() && w.asked > Duration::from_millis(33)).then_some(picture);
            }
        }
    }

    #[test]
    fn invalid_audio_ends_the_rest() {
        let mut w = Window::new(&[BUILTIN_2A]);
        let (_, rest) = w.settle();
        assert!(!(rest.stirred)());
        let Live::Dev(d) = &w.app.chans[0].live[0] else {
            panic!()
        };
        d.invalid.blocks.store(1, std::sync::atomic::Ordering::Relaxed);
        assert!((rest.stirred)());
        w.frame();
        assert!(w.app.status.contains("invalid audio"));
        // Told once: it can rest again.
        assert!(!(w.settle().1.stirred)());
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
        for (name, level) in [
            (BUILTIN_VOICE, 1e-3),
            (BUILTIN_GATE, 1e-3),
            (BUILTIN_CLEAR, 1e-2),
            (BUILTIN_2A, 0.5),
            (BUILTIN_8, 0.5),
        ] {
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
        let set: [(&str, Set); 6] = [
            ("scan", |a, on| a.scanning = on),
            ("unsaved", |a, on| a.dirty = on),
            ("unsaved, and noted", |a, on| a.core.unsaved = on),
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
