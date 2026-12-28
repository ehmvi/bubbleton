//! Plugins that were just switched off. They stay loaded for a while, so that switching them on
//! again is instant. Nothing processes them: they have left the engine, and their slots are
//! empty like those of any unloaded device. Saving, Undo and copies only know the description.
use super::Channel;
use crate::device::{self, DeviceRef, Health, Live};
use crate::model::PluginDesc;
use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// How long a plugin stays loaded after it was switched off.
pub(super) const KEEP: Duration = Duration::from_secs(600);
/// How long a plugin has to be silent to count as cleared, in seconds of sound: longer than the
/// pauses between the repeats of a delay.
const QUIET: f64 = 3.0;
/// The most time that may take. One that sounds by itself is never cleared.
const PATIENCE: Duration = Duration::from_secs(2);
/// How long a strip that is switched on again waits for that, before its plugin is loaded anew.
const WAIT: Duration = Duration::from_millis(300);

/// By the uid of the description.
#[derive(Default)]
pub(super) struct Standby(HashMap<u64, Kept>);

struct Kept {
    dev: DeviceRef,
    /// The description it has the settings of, see [`print`].
    print: u64,
    since: Instant,
    cleared: Option<Clearing>,
}

/// One run of [`clear`].
struct Clearing {
    rate: (f64, usize),
    since: Instant,
    /// Set at its end: whether the plugin is silent now.
    silent: Arc<OnceLock<bool>>,
}

/// What [`Standby::take`] finds.
pub(super) enum Found {
    Ready(DeviceRef),
    /// Its old sound is still being cleared: ask again at the next flush.
    Soon,
    Nothing,
}

/// All that decides how a plugin sounds. A description that an Undo or a paste has changed no
/// longer fits, and is loaded as it says.
fn print(p: &PluginDesc) -> u64 {
    let mut h = DefaultHasher::new();
    (&p.path, &p.cid, &p.name, &p.state).hash(&mut h);
    h.finish()
}

/// Not worth keeping: switching a plugin in trouble off and on is how a user starts it anew.
fn sound(dev: &DeviceRef) -> bool {
    dev.imp.health() == Health::Running
        && dev.imp.past_crash().is_none()
        && dev.invalid.blocks.load(Ordering::Relaxed) == 0
}

impl Standby {
    /// Takes in a device whose slot has just been emptied, with its settings in `p`.
    pub(super) fn put(&mut self, p: &PluginDesc, dev: &DeviceRef) {
        // Without processes of their own (macOS), plugins do everything but audio on the main
        // thread. Clearing one there would hold up the window.
        let here = cfg!(target_os = "linux");
        if here && p.uid != 0 && !device::is_builtin(&p.path) && sound(dev) {
            let kept = Kept {
                dev: dev.clone(),
                print: print(p),
                since: Instant::now(),
                cleared: None,
            };
            self.0.insert(p.uid, kept);
        }
    }

    /// Whether the slot of `p` need not be loaded.
    pub(super) fn holds(&self, p: &PluginDesc) -> bool {
        self.0.get(&p.uid).is_some_and(|k| sound(&k.dev) && k.print == print(p))
    }

    /// The device for the slot of `p`, as if just loaded for `rate`.
    pub(super) fn take(&mut self, p: &PluginDesc, rate: (f64, usize)) -> Found {
        if !self.holds(p) {
            self.0.remove(&p.uid);
            return Found::Nothing;
        }
        let Some(k) = self.0.get_mut(&p.uid) else {
            return Found::Nothing;
        };
        match &k.cleared {
            Some(c) if c.rate == rate => {
                let silent = c.silent.get().copied();
                if silent.is_none() && c.since.elapsed() < WAIT {
                    return Found::Soon;
                }
                let kept = self.0.remove(&p.uid).filter(|_| silent == Some(true));
                kept.map_or(Found::Nothing, |k| Found::Ready(k.dev))
            }
            _ => {
                // The rate changed meanwhile, or it was taken in by this very flush.
                k.cleared = None;
                Found::Soon
            }
        }
    }

    /// At the end of every engine flush, when the engine has let go of what was taken in. Drops
    /// what nobody will switch on any more, and clears delays, tails and notes of the others.
    pub(super) fn tend(&mut self, chans: &[Channel], rate: (f64, usize)) {
        if self.0.is_empty() {
            return;
        }
        let empty = empty_slots(chans);
        self.0.retain(|uid, k| {
            let loud = k.cleared.as_ref().is_some_and(|c| c.silent.get() == Some(&false));
            !loud && k.since.elapsed() < KEEP && empty.contains(uid) && sound(&k.dev)
        });
        let mut jobs = Vec::new();
        for k in self.0.values_mut().filter(|k| k.cleared.is_none()) {
            let silent = Arc::new(OnceLock::new());
            jobs.push((k.dev.clone(), silent.clone()));
            k.cleared = Some(Clearing {
                rate,
                since: Instant::now(),
                silent,
            });
        }
        if jobs.is_empty() {
            return;
        }
        let work = move || {
            for (dev, silent) in jobs {
                let cleared = clear(&dev, rate);
                // Before the UI thread hears of it, which then holds the only one.
                drop(dev);
                let _ = silent.set(cleared);
                // Its strip may be waiting.
                crate::shell::wake();
            }
        };
        if let Err(e) = std::thread::Builder::new().name("clear plugins".into()).spawn(work) {
            eprintln!("bubbleton: cannot start the thread that clears plugins: {e}");
            self.0.clear();
        }
    }
}

/// Ends all that `dev` still sounds of, so that nothing of it is heard later. False if that
/// failed: it then has to be loaded anew. Nothing else plays it at that time.
///
/// `prepare` should do it, but some plugins (the Dragonfly reverbs) keep their tail over that. So it
/// then runs on silence, faster than real time, until it has given none but silence for a while.
fn clear(dev: &DeviceRef, rate: (f64, usize)) -> bool {
    let end = Instant::now() + PATIENCE;
    dev.imp.prepare(rate.0, rate.1);
    // Short pieces: the plugin may run at realtime priority, beside those that play.
    let block = rate.1.clamp(1, 256);
    let (mut l, mut r) = (vec![0.0; block], vec![0.0; block]);
    let mut quiet = 0;
    let enough = (rate.0 * QUIET) as usize + dev.imp.latency_samples();
    while quiet < enough {
        // The last one to hold it: it is no longer kept.
        if Instant::now() >= end || !sound(dev) || Arc::strong_count(dev) == 1 {
            return false;
        }
        l.fill(0.0);
        r.fill(0.0);
        dev.imp.process(&mut l, &mut r);
        // A block that is not back yet tells nothing.
        let silent = !dev.imp.settling() && !crate::engine::above_silence(&l, &r);
        quiet = if silent { quiet + block } else { 0 };
    }
    true
}

/// The uids of all descriptions without a device.
fn empty_slots(chans: &[Channel]) -> HashSet<u64> {
    let mut empty = HashSet::new();
    for ch in chans.iter().filter(|ch| ch.live.len() == ch.s.plugins.len()) {
        for (p, live) in ch.s.plugins.iter().zip(&ch.live) {
            match (live, &p.chains) {
                (Live::Unloaded, _) => {
                    empty.insert(p.uid);
                }
                (Live::Rack(live), Some(chains)) => {
                    let slots = chains.iter().zip(live).flat_map(|(c, l)| c.plugins.iter().zip(l));
                    empty.extend(slots.filter(|(_, d)| d.is_none()).map(|(p, _)| p.uid));
                }
                _ => {}
            }
        }
    }
    empty
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::super::App;
    use super::*;
    use crate::device::{Device, Processor, slow};
    use crate::model::Session;
    use parking_lot::Mutex;
    use std::sync::Weak;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    /// Repeats its input for ever quieter, and keeps that over `prepare` as some reverbs do.
    struct Echo {
        past: Mutex<Vec<f32>>,
        decay: f32,
        state: Mutex<Vec<u8>>,
        health: Mutex<Health>,
        prepared: Mutex<Vec<(f64, usize)>>,
        blocks: AtomicUsize,
    }

    impl Processor for Echo {
        fn prepare(&self, sr: f64, block: usize) {
            self.prepared.lock().push((sr, block));
        }
        fn process(&self, l: &mut [f32], r: &mut [f32]) {
            self.blocks.fetch_add(1, Relaxed);
            let mut past = self.past.lock();
            for (l, r) in l.iter_mut().zip(r) {
                let old = past.remove(0);
                past.push((old + *l) * self.decay);
                (*l, *r) = (*l + old, *r + old);
            }
        }
        fn state(&self) -> Vec<u8> {
            self.state.lock().clone()
        }
        fn set_state(&self, bytes: &[u8]) {
            *self.state.lock() = bytes.to_vec();
        }
        fn health(&self) -> Health {
            self.health.lock().clone()
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    fn echo(d: &DeviceRef) -> &Echo {
        d.imp.as_any().downcast_ref().unwrap()
    }

    /// An app whose first strip plays an [`Echo`], and that device. Loading its description anew
    /// gives another device.
    fn playing(key: &str, decay: f32) -> (App, Weak<Device>) {
        let mut app = App::blank(Session::default());
        app.last_save = Instant::now() + Duration::from_secs(3600);
        let p = PluginDesc::builtin(&slow::path(key), key);
        let mut dev = device::load(&p, 48000.0, 128).unwrap();
        Arc::get_mut(&mut dev).unwrap().imp = Box::new(Echo {
            past: Mutex::new(vec![0.0; 1000]),
            decay,
            state: Mutex::new(vec![7]),
            health: Mutex::new(Health::Running),
            prepared: Mutex::default(),
            blocks: AtomicUsize::new(0),
        });
        let weak = Arc::downgrade(&dev);
        app.chans[0].s.plugins = vec![p];
        app.chans[0].live = vec![Live::Dev(dev)];
        app.touch_structure();
        app.tick();
        app.checkpoint();
        play(&app, 0.5, 20);
        assert_eq!(app.chans[0].s.plugins[0].state, "");
        (app, weak)
    }

    /// The peak of the first strip over some blocks with this input.
    fn play(app: &App, input: f32, blocks: usize) -> f32 {
        app.chans[0].meter.peak[0].swap(0.0);
        let input = vec![input; 64];
        let mut cfgs = app.build_cfgs();
        cfgs[0].in_ports = crate::engine::Ports { off: 0, n: 2 };
        assert!(app.engine.sync(&cfgs));
        for _ in 0..blocks {
            app.engine.engine.lock().process(&[&input, &input], &mut [], 64, &[]);
        }
        app.chans[0].meter.peak[0].swap(0.0)
    }

    fn switch(app: &mut App, on: bool) {
        app.chans[0].s.active = on;
        app.touch();
        app.tick();
        if !on {
            play(app, 0.5, 2);
            app.tick();
            assert!(matches!(app.chans[0].live[0], Live::Unloaded));
        }
    }

    fn until(app: &mut App, done: impl Fn(&App) -> bool) {
        let end = Instant::now() + Duration::from_secs(20);
        while !done(app) {
            assert!(Instant::now() < end, "condition not reached");
            app.tick();
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    fn cleared(app: &App) -> bool {
        let done = |k: &Kept| k.cleared.as_ref().is_some_and(|c| c.silent.get().is_some());
        app.core.standby.0.values().all(done)
    }

    /// As if the kept plugin had been cleared since `ago`, without an end.
    fn still_clearing(app: &mut App, ago: Duration) -> Arc<OnceLock<bool>> {
        let c = app
            .core
            .standby
            .0
            .values_mut()
            .next()
            .unwrap()
            .cleared
            .as_mut()
            .unwrap();
        c.since = Instant::now().checked_sub(ago).unwrap();
        c.silent = Arc::default();
        c.silent.clone()
    }

    fn live(app: &App) -> Option<&DeviceRef> {
        match &app.chans[0].live[0] {
            Live::Dev(d) => Some(d),
            _ => None,
        }
    }

    fn is(app: &App, dev: &Weak<Device>) -> bool {
        live(app).is_some_and(|d| std::ptr::eq(Arc::as_ptr(d), dev.as_ptr()))
    }

    #[test]
    fn a_plugin_switched_on_again_is_there_at_once_and_plays_nothing_old() {
        let (mut app, dev) = playing("standby-again", 0.9);
        // Without the clearing its echo would be heard.
        assert!(play(&app, 0.0, 10) > 0.1);
        switch(&mut app, false);
        // Its settings are in the description, like those of an unloaded device.
        assert_eq!(app.chans[0].s.plugins[0].state, "07");
        until(&mut app, cleared);
        let blocks = echo(&dev.upgrade().unwrap()).blocks.load(Relaxed);
        play(&app, 0.5, 10);
        app.tick();
        assert_eq!(
            echo(&dev.upgrade().unwrap()).blocks.load(Relaxed),
            blocks,
            "a kept plugin costs nothing"
        );
        switch(&mut app, true);
        assert!(is(&app, &dev) && !app.loading);
        assert!(play(&app, 0.0, 40) < 1e-6);
        assert!(play(&app, 0.5, 40) > 0.4);
        assert!(app.core.standby.0.is_empty());
    }

    #[test]
    fn plugins_chains_and_racks_come_back_like_strips() {
        type Switch = fn(&mut PluginDesc, bool);
        let switches: [Switch; 3] = [
            |rack, on| rack.enabled = on,
            |rack, on| rack.chains.as_mut().unwrap()[0].active = on,
            |rack, on| rack.chains.as_mut().unwrap()[0].plugins[0].enabled = on,
        ];
        for (i, switch) in switches.into_iter().enumerate() {
            let (mut app, dev) = playing("standby-rack", 0.9);
            let Channel { s, live, .. } = &mut app.chans[0];
            let mut rack = PluginDesc::rack();
            rack.chains.as_mut().unwrap()[0].plugins = std::mem::take(&mut s.plugins);
            s.plugins.push(rack);
            *live = vec![Live::Rack(vec![vec![dev.upgrade()]])];
            let there = |app: &App| match &app.chans[0].live[0] {
                Live::Rack(c) => c[0][0]
                    .as_ref()
                    .is_some_and(|d| std::ptr::eq(Arc::as_ptr(d), dev.as_ptr())),
                _ => false,
            };
            app.touch_structure();
            app.tick();
            app.checkpoint();
            play(&app, 0.5, 20);
            for on in [false, true] {
                switch(&mut app.chans[0].s.plugins[0], on);
                app.touch();
                app.tick();
                play(&app, 0.0, 2);
                app.tick();
                assert_eq!(there(&app), on, "switch {i}");
                until(&mut app, cleared);
            }
            assert!(!app.loading);
        }
    }

    #[test]
    fn a_strip_switched_on_too_soon_waits_in_silence() {
        let (mut app, dev) = playing("standby-soon", 0.9);
        switch(&mut app, false);
        // As if the plugin were still being cleared.
        let silent = still_clearing(&mut app, Duration::ZERO);
        switch(&mut app, true);
        assert!(live(&app).is_none() && !app.loading);
        assert_eq!(play(&app, 0.5, 40), 0.0, "neither the raw input nor the old echo");
        silent.set(true).unwrap();
        app.tick();
        assert!(is(&app, &dev));
    }

    /// Its plugin may be stuck, or sound by itself.
    #[test]
    fn a_strip_does_not_wait_long_for_a_plugin_to_fall_silent() {
        let (mut app, _dev) = playing("standby-wait", 0.9);
        switch(&mut app, false);
        let _silent = still_clearing(&mut app, WAIT);
        switch(&mut app, true);
        assert!(app.loading);
        until(&mut app, |a| live(a).is_some());
    }

    #[test]
    fn a_plugin_that_does_not_fall_silent_is_loaded_anew() {
        let (mut app, dev) = playing("standby-loud", 1.0);
        switch(&mut app, false);
        until(&mut app, |a| a.core.standby.0.is_empty());
        until(&mut app, |_| dev.strong_count() == 0);
        switch(&mut app, true);
        assert!(app.loading);
        until(&mut app, |a| live(a).is_some());
    }

    #[test]
    fn undo_and_redo_bring_a_kept_plugin_back() {
        let (mut app, dev) = playing("standby-undo", 0.9);
        switch(&mut app, false);
        app.checkpoint();
        until(&mut app, cleared);
        app.undo_redo(false);
        assert!(app.chans[0].s.active && !app.loading);
        assert!(is(&app, &dev));
        assert_eq!(app.chans[0].s.plugins[0].state, "07");
        app.undo_redo(true);
        play(&app, 0.5, 2);
        app.tick();
        assert!(!app.chans[0].s.active && live(&app).is_none());
        assert_eq!(app.core.standby.0.len(), 1);
    }

    /// Whatever wrote them there: the settings in the description win.
    #[test]
    fn other_settings_are_never_played_by_the_kept_plugin() {
        let (mut app, dev) = playing("standby-other", 0.9);
        switch(&mut app, false);
        until(&mut app, cleared);
        app.chans[0].s.plugins[0].state = "08".into();
        switch(&mut app, true);
        assert!(app.loading);
        until(&mut app, |a| live(a).is_some() && dev.strong_count() == 0);
    }

    #[test]
    fn a_kept_plugin_goes_with_its_slot_its_time_or_its_health() {
        type Lose = fn(&mut App);
        let ways: [(&str, Lose); 4] = [
            ("deleted", |a| {
                a.chans.remove(0);
                a.touch_structure();
            }),
            ("late", |a| {
                let k = a.core.standby.0.values_mut().next().unwrap();
                k.since = Instant::now().checked_sub(KEEP).unwrap();
            }),
            ("crashed", |a| {
                let k = a.core.standby.0.values().next().unwrap();
                *echo(&k.dev).health.lock() = Health::Restarting("crashed".into());
            }),
            ("other mixer", |a| {
                for ch in &mut a.chans {
                    ch.s.plugins.clear();
                    ch.live.clear();
                }
                a.touch_structure();
            }),
        ];
        for (what, lose) in ways {
            let (mut app, dev) = playing("standby-gone", 0.9);
            switch(&mut app, false);
            until(&mut app, cleared);
            app.tick();
            assert!(dev.upgrade().is_some(), "{what}");
            lose(&mut app);
            app.tick();
            assert!(app.core.standby.0.is_empty(), "{what}");
            // Undo may still read its settings.
            until(&mut app, |_| dev.strong_count() == 0);
        }
    }

    #[test]
    fn a_plugin_in_trouble_is_not_kept() {
        let (mut app, dev) = playing("standby-trouble", 0.9);
        dev.upgrade().unwrap().invalid.blocks.fetch_add(1, Relaxed);
        switch(&mut app, false);
        assert!(app.core.standby.0.is_empty());
        until(&mut app, |_| dev.strong_count() == 0);
    }

    #[test]
    fn a_kept_plugin_follows_the_rate_and_block_size() {
        let (mut app, dev) = playing("standby-rate", 0.9);
        switch(&mut app, false);
        until(&mut app, cleared);
        app.sess.audio.sr = 96000;
        app.sess.audio.block = 256;
        switch(&mut app, true);
        until(&mut app, |a| live(a).is_some());
        assert!(is(&app, &dev));
        let dev = dev.upgrade().unwrap();
        assert_eq!(echo(&dev).prepared.lock().last(), Some(&(96000.0, 256)));
    }

    #[test]
    fn a_copy_gets_a_plugin_of_its_own() {
        let (mut app, dev) = playing("standby-copy", 0.9);
        switch(&mut app, false);
        until(&mut app, cleared);
        // The same uid until the next checkpoint.
        let p = app.chans[0].s.plugins[0].clone();
        app.chans[1].s.plugins = vec![p];
        app.chans[1].live = vec![Live::Unloaded];
        app.chans[1].s.active = true;
        switch(&mut app, true);
        until(&mut app, |a| {
            live(a).is_some() && matches!(a.chans[1].live[0], Live::Dev(_)) && !a.loading
        });
        assert!(is(&app, &dev));
        let Live::Dev(copy) = &app.chans[1].live[0] else {
            panic!()
        };
        assert!(!std::ptr::eq(Arc::as_ptr(copy), dev.as_ptr()));
    }

    #[test]
    fn quitting_releases_kept_plugins() {
        let Some(_home) = super::super::app::isolated_home() else {
            return;
        };
        let (mut app, dev) = playing("standby-quit", 0.9);
        switch(&mut app, false);
        until(&mut app, cleared);
        app.shutdown();
        assert!(dev.upgrade().is_none());
        let saved = std::fs::read_to_string(crate::paths::session_file()).unwrap();
        assert!(saved.contains(r#""state":"07""#) || saved.contains(r#""state": "07""#));
    }
}
