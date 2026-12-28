//! Devices of the mixer a preset replaces that go on in the preset, instead of being loaded again:
//! those it holds too, with exactly the same state, on a strip that plays the same.
use super::Channel;
use crate::audio::programs::OWN_DEVICE;
use crate::device::{self, DeviceRef, Health, Live};
use crate::model::{self, Input, Kind, PluginDesc, Strip};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

/// How long all plugins together have to tell their states. The window waits for them, and the old
/// mixer plays on. One that needs longer is loaded again.
const PATIENCE: Duration = Duration::from_millis(if cfg!(test) { 2000 } else { 50 });
/// Threads that ask for states: one plugin that hangs does not hold up the others.
#[cfg(target_os = "linux")]
const READERS: usize = 8;

/// What a strip plays. A device stays with it: whatever it may still sound of then comes from
/// that same source.
#[derive(Clone, Debug, PartialEq)]
enum Source {
    /// Audio From, with the strip's own device where it uses that.
    Input(Input, String, u64),
    Bus(Kind, u32),
}

impl Source {
    /// `None` for a MIDI track: nothing tells a plugin for sure to forget the notes it holds.
    fn of(s: &Strip) -> Option<Source> {
        match s.kind {
            Kind::Track if s.is_midi() => None,
            Kind::Track => {
                let own = if s.in_dev == OWN_DEVICE { s.win } else { 0 };
                Some(Source::Input(s.input, s.in_dev.clone(), own))
            }
            Kind::Master => Some(Source::Bus(Kind::Master, 0)),
            kind => Some(Source::Bus(kind, s.id)),
        }
    }
}

/// What goes on in the new mixer.
#[derive(Default)]
pub(super) struct Kept {
    /// Strips whose devices all go on as they are, as (new id, old id). They play on.
    pub(super) whole: Vec<(u32, u32)>,
    /// Plugins for other strips, by the uid of their new description. They have to be prepared
    /// first.
    pub(super) single: HashMap<u64, DeviceRef>,
    /// All of these with their state (hex).
    pub(super) devices: Vec<(DeviceRef, String)>,
}

/// The states of devices (hex), by the address of the device. No entry: it must not go on.
type States = HashMap<*const device::Device, String>;

fn sound(dev: &DeviceRef) -> bool {
    dev.imp.health() == Health::Running && !dev.imp.starting() && dev.invalid.blocks.load(Ordering::Relaxed) == 0
}

/// UI thread, while `old` still plays: finds what goes on in `new`, whose devices have their uids,
/// and fills the live lists of the strips that go on whole.
pub(super) fn keep(old: &[Channel], new: &mut [Channel]) -> Kept {
    let mut kept = Kept::default();
    let states = states(old, new);
    let mut used = Vec::new();
    for ch in new.iter_mut() {
        let found = (0..old.len()).find_map(|j| {
            let live = (!used.contains(&j)).then(|| go_on(&old[j], &ch.s, &states))??;
            Some((j, live))
        });
        if let Some((j, live)) = found {
            used.push(j);
            kept.whole.push((ch.s.id, old[j].s.id));
            for (p, dev) in device::pairs(&mut ch.s.plugins, &live) {
                dev.set_on(p.enabled);
                kept.devices.push((dev.clone(), p.state.clone()));
            }
            ch.live = live;
        }
    }
    // What is left goes on one by one. Not the built-ins: they load in no time.
    let mut spare = Vec::new();
    for (_, c) in old.iter().enumerate().filter(|(j, _)| !used.contains(j)) {
        let Some(source) = Source::of(&c.s) else { continue };
        device::for_each(&c.live, &mut |d| {
            if !device::is_builtin(&d.path)
                && let Some(state) = states.get(&Arc::as_ptr(d))
            {
                spare.push((source.clone(), d.clone(), state));
            }
        });
    }
    for ch in new.iter().filter(|ch| ch.live.is_empty()) {
        let Some(source) = Source::of(&ch.s) else { continue };
        for_devices(&ch.s, &mut |p| {
            let fits = |(s, d, state): &(Source, DeviceRef, &String)| {
                *s == source && d.path == p.path && d.cid == p.cid && d.name == p.name && **state == p.state
            };
            if let Some(k) = spare.iter().position(fits) {
                let (_, d, _) = spare.swap_remove(k);
                kept.devices.push((d.clone(), p.state.clone()));
                kept.single.insert(p.uid, d);
            }
        });
    }
    kept
}

/// The live devices of `old` for `new`, if that has the same ones in the same order and
/// everything else about them is the same too, but for the levels.
fn go_on(old: &Channel, new: &Strip, states: &States) -> Option<Vec<Live>> {
    let s = &old.s;
    let on = |s: &Strip| s.active || s.kind == Kind::Master;
    if !on(s) || !on(new) || Source::of(s)? != Source::of(new)? {
        return None;
    }
    if old.live.len() != s.plugins.len() || s.plugins.len() != new.plugins.len() {
        return None;
    }
    let same = |a: &PluginDesc, b: &PluginDesc| {
        let what = |p: &PluginDesc| (p.path.clone(), p.cid.clone(), p.name.clone());
        what(a) == what(b) && a.enabled == b.enabled && a.sidechain == b.sidechain
    };
    let stays = |a: &PluginDesc, b: &PluginDesc, d: &DeviceRef| {
        same(a, b) && states.get(&Arc::as_ptr(d)).is_some_and(|state| *state == b.state)
    };
    let mut live = Vec::new();
    for ((a, b), l) in s.plugins.iter().zip(&new.plugins).zip(&old.live) {
        match (l, &a.chains, &b.chains) {
            (Live::Dev(d), None, None) if stays(a, b, d) => {}
            (Live::Unloaded, None, None) if same(a, b) && !a.enabled => {}
            (Live::Rack(devs), Some(x), Some(y)) if same(a, b) && x.len() == y.len() && x.len() == devs.len() => {
                for ((x, y), devs) in x.iter().zip(y).zip(devs) {
                    if x.active != y.active || x.plugins.len() != y.plugins.len() || x.plugins.len() != devs.len() {
                        return None;
                    }
                    for ((p, q), d) in x.plugins.iter().zip(&y.plugins).zip(devs) {
                        let stays = match d {
                            Some(d) => stays(p, q, d),
                            None => same(p, q) && !device::should_load(true, p.enabled, a.enabled, x.active),
                        };
                        if !stays {
                            return None;
                        }
                    }
                }
            }
            _ => return None,
        }
        live.push(match l {
            Live::Dev(d) => Live::Dev(d.clone()),
            Live::Rack(devs) => Live::Rack(devs.clone()),
            _ => Live::Unloaded,
        });
    }
    Some(live)
}

/// The states of the devices of `old` that `new` may have use for.
fn states(old: &[Channel], new: &[Channel]) -> States {
    let mut wanted = Vec::new();
    for c in new {
        let Some(source) = Source::of(&c.s) else { continue };
        let inner =
            c.s.plugins
                .iter()
                .flat_map(|d| d.chains.iter().flatten().flat_map(|c| &c.plugins));
        // Without a state it cannot be told whether the settings are the same.
        let known = c.s.plugins.iter().chain(inner).filter(|p| !p.state.is_empty());
        wanted.extend(known.map(|p| (source.clone(), p)));
    }
    let mut states = States::new();
    let mut plugins = Vec::new();
    for c in old {
        let Some(source) = Source::of(&c.s) else { continue };
        device::for_each(&c.live, &mut |d| {
            let fits =
                |(s, p): &(Source, &PluginDesc)| *s == source && d.path == p.path && d.cid == p.cid && d.name == p.name;
            // An impulse response may have changed on disk, and a capture is a measurement.
            let files = [model::BUILTIN_IRLOADER, model::BUILTIN_IRCAPTURE].contains(&d.path.as_str());
            if files || !sound(d) || !wanted.iter().any(fits) {
                return;
            }
            if device::is_builtin(&d.path) {
                states.insert(Arc::as_ptr(d), model::hex_encode(&d.imp.state()));
            } else {
                plugins.push(d.clone());
            }
        });
    }
    ask(plugins, &mut states);
    states
}

#[cfg(target_os = "linux")]
fn ask(plugins: Vec<DeviceRef>, states: &mut States) {
    let until = Instant::now() + PATIENCE;
    let (tx, answers) = crossbeam_channel::unbounded();
    let (jobs, rx) = crossbeam_channel::unbounded();
    let readers = plugins.len().min(READERS);
    for d in plugins {
        let _ = jobs.send(d);
    }
    drop(jobs);
    for _ in 0..readers {
        let (rx, tx) = (rx.clone(), tx.clone());
        let reader = move || {
            for dev in rx {
                let state = dev.imp.fresh_state();
                // Nobody waits any more.
                if tx.send((dev, state)).is_err() {
                    break;
                }
            }
        };
        // Without readers everything is loaded.
        if let Err(e) = std::thread::Builder::new().name("spare states".into()).spawn(reader) {
            eprintln!("bubbleton: cannot read the states of running plugins: {e}");
        }
    }
    drop((tx, rx));
    // Ends when every plugin has answered, or at the limit.
    while let Ok((dev, state)) = answers.recv_deadline(until) {
        if let Some(state) = state.filter(|_| sound(&dev)) {
            states.insert(Arc::as_ptr(&dev), model::hex_encode(&state));
        }
    }
}

/// On macOS plugin calls run on the main thread, which is this one.
#[cfg(not(target_os = "linux"))]
fn ask(plugins: Vec<DeviceRef>, states: &mut States) {
    let until = Instant::now() + PATIENCE;
    for dev in plugins {
        if Instant::now() < until
            && let Some(state) = dev.imp.fresh_state()
        {
            states.insert(Arc::as_ptr(&dev), model::hex_encode(&state));
        }
    }
}

/// Loader thread. `dev` as if it had just been loaded: `prepare` clears its delays and levels.
/// Nothing plays it at that time. `None` if it did not come through.
pub(super) fn renew(dev: &DeviceRef, rate: (f64, usize)) -> Option<DeviceRef> {
    dev.imp.prepare(rate.0, rate.1);
    dev.set_on(true);
    sound(dev).then(|| dev.clone())
}

/// Every device of a strip that should run.
fn for_devices<'a>(s: &'a Strip, f: &mut impl FnMut(&'a PluginDesc)) {
    for d in &s.plugins {
        if !d.is_rack() && device::should_load(s.active, d.enabled, true, true) {
            f(d);
        }
        for chain in d.chains.iter().flatten() {
            for p in &chain.plugins {
                if !p.is_rack() && device::should_load(s.active, p.enabled, d.enabled, chain.active) {
                    f(p);
                }
            }
        }
    }
}
