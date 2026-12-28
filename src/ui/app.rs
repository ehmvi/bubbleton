//! Application logic that is not drawing: start-up, the per-frame tick, engine rebuild and
//! parameter sync, audio start and restart, plugin loading, scanning, presets, session saving,
//! MIDI messages for the UI, shutdown.
//! Specs: `app-shell` (order, timing), `engine` section 2.12,
//! `audio-devices` sections 2.4 and 2.9, `midi` sections 2.5 and 2.6,
//! `ui-main` section 2.7 (presets), `strip-ops` section 2.10.
use super::standby::{Found, Standby};
use super::{App, Channel, DevLoc, spares};
use crate::audio::{
    Backend,
    programs::{self, Dir, OWN_DEVICE},
};
use crate::device::{self, DeviceRef, Live};
use crate::engine::{Chain, Ports, RackSlot, Slot, StripCfg};
use crate::midi;
use crate::model::{self, Input, Map, Out, PluginDesc, Preset, Session, Strip, Target, Theme};
use crate::persist;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Exit time limits (see [`App::shutdown`]): plugin states, audio client close, engine lock,
/// editor close and device release.
#[cfg(target_os = "linux")]
const EXIT_STATE_WAIT: Duration = Duration::from_secs(5);
/// Pause before the second try of a failed save at exit.
const EXIT_SAVE_RETRY: Duration = Duration::from_millis(500);
const EXIT_AUDIO_WAIT: Duration = Duration::from_secs(3);
const EXIT_ENGINE_WAIT: Duration = Duration::from_secs(2);
#[cfg(target_os = "linux")]
const EXIT_DEVICE_WAIT: Duration = Duration::from_secs(5);

/// Start of the status after a failed audio start.
const AUDIO_ERROR: &str = "Audio device error: ";
/// At start-up audio starts before the plugins load. Not in unit tests, which must never open a
/// real audio device, and not on macOS, where plugins load on the thread that draws the window.
const AUDIO_FIRST: bool = cfg!(all(target_os = "linux", not(test)));
/// Loaded devices are installed when the whole load ends, not one by one.
const AT_END: bool = cfg!(target_os = "macos");

/// Why plugins are being loaded; decides the status text when the load is done.
#[derive(Clone, Debug, PartialEq)]
enum LoadWhy {
    /// The session's plugins at start-up, with audio ([`AUDIO_FIRST`]).
    Start,
    /// A preset (name) was applied.
    Preset(String),
    /// Empty slots that should hold a device are filled; every device already live stays as
    /// it is.
    Slots(SlotWhy),
    /// Devices from the browser or a drop, inserted once they are loaded.
    Insert(super::ops::PendingInsert),
}

/// What put the empty slots of a [`LoadWhy::Slots`] there.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum SlotWhy {
    /// Undo (false) or Redo (true) restored devices that are not loaded.
    Restore(bool),
    /// Paste, Duplicate or a device, chain, rack or strip switched on: only failures are told.
    Edit,
    /// A saved rack was added: its name, and the built-ins of it that could not be loaded.
    Rack(String, Vec<String>),
}

/// What the loader thread sends as soon as it is loaded.
struct Part {
    /// Its place among the parts of this load, for the order of the messages.
    index: usize,
    loaded: Loaded,
    /// Names of the devices that could not be loaded.
    failed: Vec<String>,
    /// "name: error" of each failure, for the rack wording.
    errors: Vec<String>,
    missing: HashSet<String>,
}

enum Loaded {
    /// All devices of the strip at [`Part::index`], for a session.
    Strip(Vec<Live>),
    /// The device of one slot ([`LoadWhy::Slots`]).
    Slot(Restored, Live),
}

/// One empty slot a [`LoadWhy::Slots`] load fills: strip index and id, top-level index, the
/// rack chain and index inside it, and the description it was loaded from.
#[derive(Clone)]
struct Restored {
    strip: usize,
    strip_id: u32,
    dev: usize,
    chain: Option<(usize, usize)>,
    desc: PluginDesc,
}

/// A running loader thread and what it was given.
struct Loader {
    /// Ends with the loaded devices to insert ([`LoadWhy::Insert`]); all others are sent.
    handle: JoinHandle<Vec<(PluginDesc, super::ops::Inserted)>>,
    parts: crossbeam_channel::Receiver<Part>,
    /// Failures of the parts installed so far.
    failed: Vec<(usize, Vec<String>)>,
    /// Paths that could not be loaded. Known to the mixer only at the end of the load: until then
    /// another strip may still wait for the same plugin.
    missing: HashSet<String>,
    why: LoadWhy,
    /// Strip ids and device paths at the time of the request. A strip is only installed if it
    /// still has this shape.
    shape: Vec<(u32, Vec<String>)>,
    /// Rate and block size the devices were prepared for.
    rate: (f64, usize),
    /// [`State::epoch`] when it started: a preset or session applied since makes it stale.
    epoch: u64,
}

/// A session being written by a thread of its own.
struct Autosave {
    writer: JoinHandle<std::io::Result<()>>,
    started: Instant,
    /// The status told that it takes long.
    slow: bool,
}

/// Plugin states being read by a thread of their own, for the next save: a plugin may take long
/// to answer, or never do.
#[cfg(target_os = "linux")]
struct Reading {
    /// Each device with its state (hex), as they come.
    states: crossbeam_channel::Receiver<(DeviceRef, String)>,
    reader: JoinHandle<()>,
    started: Instant,
    /// How many of those that reported an edit, which are read first, are still to come.
    edited: usize,
    /// Devices the UI thread read too meanwhile: this reading may have an older state of them.
    synced: Vec<std::sync::Weak<device::Device>>,
}

/// State owned by this module (worker thread handles, timers, ...).
#[derive(Default)]
pub struct State {
    pub(super) clipboard: super::ops::Clipboard,
    pub(super) history: super::history::History,
    /// Number of `tick` calls so far (the first load waits for the second one).
    ticks: u64,
    /// Load requests not started yet, run one after the other.
    pending: VecDeque<LoadWhy>,
    loader: Option<Loader>,
    /// Plugins of the mixer a preset has just replaced, for its load to put into their slots
    /// (by the uid of the description there: the strips may move before the load starts).
    spares: HashMap<u64, DeviceRef>,
    /// Counts the session and preset loads: a slot or insert load started before the
    /// latest one is for strips that are gone.
    epoch: u64,
    scan: Option<JoinHandle<crate::plugin::scan::Report>>,
    /// Extra audio devices last given to `Backend::set_extra`.
    extra: Option<Vec<(String, bool)>>,
    pub(super) programs: programs::Programs,
    /// egui context of the current window, for re-styling after a dropped theme.
    ctx: Option<eframe::egui::Context>,
    /// The plugin and strip the status last told about, while it is in trouble.
    #[cfg(target_os = "linux")]
    trouble: Option<String>,
    /// The status last set about a strip that waits for a plugin.
    waiting: Option<String>,
    /// The status last set about another program's buffer size.
    #[cfg(target_os = "linux")]
    buffer: Option<String>,
    /// Where `save_session` writes; `None` = `paths::session_file()`. Set by tests.
    session_path: Option<std::path::PathBuf>,
    /// What opening the session or the last preset lost, for the status after its load.
    notice: Option<String>,
    /// Edits the session file does not have yet, except for a new one `App::dirty` still marks.
    pub(super) unsaved: bool,
    /// The autosave being written. While there is one, nothing else writes the session file.
    autosave: Option<Autosave>,
    #[cfg(target_os = "linux")]
    reading: Option<Reading>,
    /// When plugin states were last read for a save.
    #[cfg(target_os = "linux")]
    last_read: Option<Instant>,
    /// Status text of a failed or slow session save, until one works.
    save_error: Option<String>,
    /// Audio is down for want of a server or a device, and starts again when this says so.
    wait: Option<crate::audio::Wait>,
    /// The main devices of the backend that ran last, for the next `wait`.
    #[cfg(target_os = "linux")]
    mains: crate::audio::Mains,
    /// Main devices that were not back when a `wait` led to a start: the next `wait` still
    /// expects them.
    #[cfg(target_os = "linux")]
    missing: crate::audio::Mains,
    /// When a `wait` last led to a start.
    #[cfg(target_os = "linux")]
    retried: Option<Instant>,
    /// Plugins that were switched off and are still loaded.
    pub(super) standby: Standby,
    /// Since when devices wait to be unloaded until their strip or chain has faded out.
    fading: Option<Instant>,
    /// Ids of strips removed since the engine last installed the strip list. `ops` hands none
    /// of them to a new strip until then: `Engine::install` would carry the removed strip's
    /// ramps, held notes and loudness to it, and the prune of maps and sidechain sources in
    /// `rebuild_engine` would miss it.
    pub(super) retired: Vec<u32>,
}

impl State {
    /// Work here that only the regular tick finishes.
    pub(super) fn tick_waits(&self) -> bool {
        // No `..`: see `App::tick_waits`.
        let State {
            history,
            // `App::loading` and `App::scanning` are set while there is one.
            pending: _,
            // Its worker wakes the window. A time that is up can wait for the heartbeat.
            standby: _,
            // `App::need_sync` is set while there is one.
            fading: _,
            loader: _,
            spares: _,
            scan: _,
            // It wakes the window, or `App::next_poll` times it.
            wait: _,
            // `App::save_waits` looks at them.
            unsaved: _,
            autosave: _,
            // The slow frame at rest is soon enough to take states and to start a read.
            #[cfg(target_os = "linux")]
                reading: _,
            #[cfg(target_os = "linux")]
                last_read: _,
            // `App::watch` looks at the worker.
            programs: _,
            // Tried again after `SAVE_RETRY`, far longer than a rest.
            save_error: _,
            clipboard: _,
            ticks: _,
            epoch: _,
            extra: _,
            ctx: _,
            #[cfg(target_os = "linux")]
                trouble: _,
            #[cfg(target_os = "linux")]
                buffer: _,
            session_path: _,
            notice: _,
            retired: _,
            waiting: _,
            #[cfg(target_os = "linux")]
                mains: _,
            #[cfg(target_os = "linux")]
                retried: _,
            // Only the next start of audio asks for it.
            #[cfg(target_os = "linux")]
                missing: _,
        } = self;
        history.pending
    }
}

/// What to say when `now` samples run instead of the `chosen` ones.
#[cfg(target_os = "linux")]
fn buffer_note(chosen: usize, now: usize) -> Option<String> {
    (chosen != 0 && now != chosen).then(|| {
        format!("Another program set the buffer to {now} samples. Your {chosen} samples return when it lets go.")
    })
}

/// Copies the state of the built-in devices of a chain (racks included) into their
/// descriptions; plugins are left alone.
pub(super) fn sync_builtin_states(descs: &mut [PluginDesc], live: &[Live]) {
    let builtin = |d: &DeviceRef| !is_plugin(d);
    for (desc, l) in descs.iter_mut().zip(live) {
        match l {
            Live::Dev(d) if builtin(d) => desc.state = model::hex_encode(&d.imp.state()),
            Live::Rack(chains) => {
                let Some(cd) = desc.chains.as_mut() else { continue };
                for (c, devs) in cd.iter_mut().zip(chains) {
                    for (p, d) in c.plugins.iter_mut().zip(devs) {
                        if let Some(d) = d.as_ref().filter(|d| builtin(d)) {
                            p.state = model::hex_encode(&d.imp.state());
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

/// How the status about ticked MIDI inputs that are not connected starts.
const MIDI_ERROR: &str = "MIDI input unavailable: ";

fn is_plugin(d: &DeviceRef) -> bool {
    use device::DevKind::{Clap, Vst2, Vst3};
    matches!(d.kind, Vst2 | Vst3 | Clap)
}

/// How long a device that is switched off waits for its strip or chain to fade out.
const FADE_WAIT: Duration = Duration::from_secs(1);
/// Quiet time after a change before the session is saved.
const SAVE_DIRTY: Duration = Duration::from_secs(2);
/// Quiet time after a plugin reported an edit before the session is saved.
const SAVE_EDITED: Duration = Duration::from_secs(5);

/// Time from a failed save to the next try.
const SAVE_RETRY: Duration = Duration::from_secs(10);
/// An autosave that takes this long is told in the status.
const SAVE_SLOW: Duration = Duration::from_secs(10);

/// How long a save waits for the states of edited plugins. They then go into the next one.
#[cfg(target_os = "linux")]
const READ_WAIT: Duration = Duration::from_secs(1);
/// Longest time between reads of the plugin states when no plugin reports an edit: not all do.
#[cfg(target_os = "linux")]
const READ_ANYWAY: Duration = Duration::from_secs(300);

/// Session edits save at two seconds. Plugin-only edits wait beyond five seconds.
fn save_due(dirty: bool, edited: bool, elapsed: Duration) -> bool {
    (dirty && elapsed >= SAVE_DIRTY) || (edited && elapsed > SAVE_EDITED)
}

/// True when a plugin reported a parameter change since the last save.
fn plugin_edited() -> bool {
    crate::plugin::vst2::PLUGIN_EDITED.load(Ordering::Relaxed)
        || crate::plugin::vst3::PLUGIN_EDITED.load(Ordering::Relaxed)
        || crate::plugin::clap::PLUGIN_EDITED.load(Ordering::Relaxed)
}

#[cfg(any(target_os = "linux", test))]
fn mark_plugin_edited() {
    crate::plugin::vst2::PLUGIN_EDITED.store(true, Ordering::Relaxed);
}

fn clear_plugin_edited() {
    crate::plugin::vst2::PLUGIN_EDITED.store(false, Ordering::Relaxed);
    crate::plugin::vst3::PLUGIN_EDITED.store(false, Ordering::Relaxed);
    crate::plugin::clap::PLUGIN_EDITED.store(false, Ordering::Relaxed);
}

/// Only an active rack slot with no instance represents a load failure.
pub(super) fn record_failures(
    descs: &[PluginDesc],
    live: &[Live],
    active: bool,
    missing: &mut HashSet<String>,
    names: &mut Vec<String>,
) {
    record_failures_where(descs, live, active, missing, names, &|_| true);
}

/// [`record_failures`] for the descriptions `tried` accepts.
fn record_failures_where(
    descs: &[PluginDesc],
    live: &[Live],
    active: bool,
    missing: &mut HashSet<String>,
    names: &mut Vec<String>,
    tried: &dyn Fn(&PluginDesc) -> bool,
) {
    let mut record = |p: &PluginDesc| {
        if tried(p) {
            missing.insert(p.path.clone());
            names.push(p.name.clone());
        }
    };
    for (d, l) in descs.iter().zip(live) {
        match l {
            Live::Missing(_) => record(d),
            Live::Dev(_) | Live::Unloaded => {}
            Live::Rack(chains) => {
                let Some(cd) = &d.chains else { continue };
                for (c, devs) in cd.iter().zip(chains) {
                    for (p, dev) in c.plugins.iter().zip(devs) {
                        if dev.is_none() && !p.is_rack() && device::should_load(active, p.enabled, d.enabled, c.active)
                        {
                            record(p);
                        }
                    }
                }
            }
        }
    }
}

/// What a slot is given when its plugin failed to load before.
pub(super) const NOT_FOUND: &str = "Plugin not found";

/// [`record_failures`] for a chain whose built-ins alone were loaded: the empty plugin slots
/// are waiting for the loader thread, not missing.
pub(super) fn record_builtin_failures(
    descs: &[PluginDesc],
    live: &[Live],
    active: bool,
    missing: &mut HashSet<String>,
    names: &mut Vec<String>,
) {
    record_failures_where(descs, live, active, missing, names, &|p| device::is_builtin(&p.path));
}

/// Forgets the earlier failures of the plugins of `descs`, racks included: adding a plugin
/// again looks for it again (an Undo does not).
pub(super) fn retry_plugins(descs: &[PluginDesc], missing: &mut HashSet<String>) {
    for d in descs {
        missing.remove(&d.path);
        for c in d.chains.iter().flatten() {
            retry_plugins(&c.plugins, missing);
        }
    }
}

/// The status after a saved rack was added, with the devices of it that could not be loaded.
fn rack_status(name: &str, errors: &[String]) -> String {
    let mut status = format!("Loaded rack '{name}'");
    if !errors.is_empty() {
        status.push_str(&format!(". Not installed on this PC: {}", errors.join(", ")));
    }
    status
}

/// A replacement for a single slot, or None when its current instance should stay as it is.
/// A plugin that should run is never loaded here, on the UI thread, where a slow one would
/// freeze the window: `defer` is set for the loader thread to take it. One that failed to
/// load before is not looked for again: it shows as missing at once.
/// A plugin that is switched off goes to `standby`, and comes back from there.
#[allow(clippy::too_many_arguments)]
fn sync_device(
    desc: &mut PluginDesc,
    dev: Option<&DeviceRef>,
    wanted: bool,
    rate: (f64, usize),
    missing: &mut HashSet<String>,
    failed: &mut Vec<String>,
    defer: &mut bool,
    standby: &mut Standby,
) -> Option<Live> {
    match dev {
        Some(dev) if !wanted && !dev.imp.editor_open() => {
            let bytes = dev.imp.state();
            if !bytes.is_empty() {
                desc.state = model::hex_encode(&bytes);
            }
            standby.put(desc, dev);
            Some(Live::Unloaded)
        }
        None if wanted && !device::is_builtin(&desc.path) => {
            match standby.take(desc, rate) {
                Found::Ready(dev) => return Some(Live::Dev(dev)),
                Found::Soon => return None,
                Found::Nothing => {}
            }
            if missing.contains(&desc.path) {
                return Some(Live::Missing(NOT_FOUND.into()));
            }
            *defer = true;
            None
        }
        None if wanted => Some(match device::load(desc, rate.0, rate.1) {
            Ok(dev) => {
                missing.remove(&desc.path);
                Live::Dev(dev)
            }
            Err(err) => {
                missing.insert(desc.path.clone());
                failed.push(desc.name.clone());
                Live::Missing(err)
            }
        }),
        _ => None,
    }
}

/// Engine slot of one device description and its live side (`None` while not loaded).
pub(crate) fn slot(desc: &PluginDesc, live: Option<&Live>) -> Slot {
    match live {
        Some(Live::Dev(d)) => {
            d.set_on(desc.enabled);
            match desc.sidechain {
                Some(source) => Slot::Sidechain {
                    dev: Some(d.clone()),
                    source,
                },
                None => Slot::Dev(d.clone()),
            }
        }
        Some(Live::Rack(chains)) => {
            let Some(cd) = &desc.chains else { return Slot::Empty };
            let chains = cd
                .iter()
                .zip(chains)
                .map(|(c, devs)| Chain {
                    vol: c.vol,
                    pan: c.pan,
                    active: c.active,
                    devs: c
                        .plugins
                        .iter()
                        .zip(devs)
                        .filter_map(|(p, d)| {
                            if let Some(d) = d {
                                d.set_on(p.enabled);
                            } else if p.sidechain.is_none() {
                                return None;
                            }
                            Some(RackSlot {
                                dev: d.clone(),
                                sidechain: p.sidechain,
                            })
                        })
                        .collect(),
                })
                .collect();
            Slot::Rack {
                enabled: desc.enabled,
                chains,
            }
        }
        Some(Live::Missing(_) | Live::Unloaded) | None => match desc.sidechain {
            Some(source) => Slot::Sidechain { dev: None, source },
            None => Slot::Empty,
        },
    }
}

/// The channel's live devices when they are parallel to its descriptions, else `None`.
fn live_of(c: &Channel) -> Option<&[Live]> {
    (c.live.len() == c.s.plugins.len()).then_some(c.live.as_slice())
}

fn waits(p: &PluginDesc, dev: Option<&DeviceRef>, missing: &HashSet<String>) -> bool {
    dev.is_none() && !missing.contains(&p.path)
}

/// The first device a strip still waits for: one that should run, is not there and not known to be
/// `missing`. One that hangs is there after 10 s, and passes its input on until it is loaded: in a
/// show a dry strip is better than a silent one. The strip counts as switched on: one that is off
/// has its devices unloaded, and has to wait for them once it is switched on.
fn awaited<'a>(c: &'a Channel, missing: &HashSet<String>) -> Option<&'a PluginDesc> {
    first_device(c, |p, dev| waits(p, dev, missing))
}

/// The first device of a strip that should run and `is` so, given its description.
fn first_device(c: &Channel, is: impl Fn(&PluginDesc, Option<&DeviceRef>) -> bool) -> Option<&PluginDesc> {
    let live = live_of(c);
    c.s.plugins.iter().enumerate().find_map(|(i, desc)| {
        let live = live.and_then(|l| l.get(i));
        let Some(chains) = &desc.chains else {
            let dev = match live {
                Some(Live::Dev(d)) => Some(d),
                Some(Live::Missing(_)) => return None,
                _ => None,
            };
            return (desc.enabled && is(desc, dev)).then_some(desc);
        };
        let rack = match live {
            Some(Live::Rack(r)) => Some(r),
            _ => None,
        };
        chains.iter().enumerate().find_map(|(c, chain)| {
            let on = desc.enabled && chain.active;
            on.then(|| chain_device(chain, rack.and_then(|r| r.get(c)), &is))?
        })
    })
}

/// [`first_device`] for one rack chain that is switched on.
fn chain_device<'a>(
    chain: &'a model::ChainDesc,
    devs: Option<&Vec<Option<DeviceRef>>>,
    is: &impl Fn(&PluginDesc, Option<&DeviceRef>) -> bool,
) -> Option<&'a PluginDesc> {
    chain.plugins.iter().enumerate().find_map(|(j, p)| {
        let dev = devs.and_then(|d| d.get(j)?.as_ref());
        (p.enabled && !p.is_rack() && is(p, dev)).then_some(p)
    })
}

/// On a strip that plays, a rack or chain that was just switched on stays off in the engine until
/// it has its devices: without them it would add the raw input to the mix.
fn hold_racks(cfg: &mut StripCfg, c: &Channel, engine: &crate::engine::EngineHandle, missing: &HashSet<String>) {
    let waits = |p: &PluginDesc, dev: Option<&DeviceRef>| waits(p, dev, missing);
    for (at, (desc, slot)) in c.s.plugins.iter().zip(&mut cfg.slots).enumerate() {
        let (Some(descs), Some(Live::Rack(live))) = (&desc.chains, c.live.get(at)) else {
            continue;
        };
        let Slot::Rack { enabled, chains } = slot else { continue };
        for (i, (chain, out)) in descs.iter().zip(chains).enumerate() {
            if !(desc.enabled && out.active) || chain_device(chain, live.get(i), &waits).is_none() {
                continue;
            }
            match engine.chain_on(c.s.id, at, i) {
                Some((false, _)) => *enabled = false,
                Some((true, false)) => out.active = false,
                _ => {}
            }
        }
    }
}

/// The plugin that keeps a strip silent: [`awaited`], for a strip that is on.
pub(super) fn silent_for<'a>(c: &'a Channel, missing: &HashSet<String>) -> Option<&'a PluginDesc> {
    let on = c.s.active || c.s.kind == model::Kind::Master;
    on.then(|| awaited(c, missing)).flatten()
}

/// The plugin a strip that is on plays without, because it took too long and is still loading.
pub(super) fn plays_without(c: &Channel) -> Option<&PluginDesc> {
    let on = c.s.active || c.s.kind == model::Kind::Master;
    on.then(|| first_device(c, |_, dev| dev.is_some_and(|d| d.imp.starting())))
        .flatten()
}

/// The engine configuration of one channel.
fn strip_cfg(c: &Channel, audio: Option<&Backend>, missing: &HashSet<String>) -> StripCfg {
    let s = &c.s;
    let ports = |dev: &str, input: bool| {
        audio.map_or_else(no_ports, |b| {
            if dev == programs::LEGACY_DEVICE {
                Ports::default()
            } else if dev == OWN_DEVICE {
                b.ports(
                    &programs::node_name(s.win, if input { Dir::Play } else { Dir::Rec }),
                    input,
                )
            } else {
                b.ports(dev, input)
            }
        })
    };
    StripCfg {
        id: s.id,
        kind: s.kind,
        parent: s.parent,
        input: s.input,
        in_ports: ports(&s.in_dev, true),
        out: s.out,
        out_ports: ports(&s.out_dev, false),
        vol: s.vol,
        pan: s.pan,
        sends: s.sends.clone(),
        active: s.active,
        solo: s.solo,
        pre: s.pre,
        midi: if s.is_midi() { s.midi } else { None },
        // A live list that is not parallel to the descriptions (still loading) gives empty
        // slots, so no device ever runs in the slot of another.
        slots: s
            .plugins
            .iter()
            .enumerate()
            .map(|(i, d)| slot(d, live_of(c).and_then(|l| l.get(i))))
            .collect(),
        ready: awaited(c, missing).is_none(),
        meter: c.meter.clone(),
    }
}

/// The ports of every device while there is no audio.
fn no_ports() -> Ports {
    #[cfg(test)]
    return tests::PORTS.get();
    #[cfg(not(test))]
    Ports::default()
}

/// Distinct extra devices the strips name: `(name, true)` for audio tracks with an input
/// (audio-devices 2.7: only kind Track reads an input; MIDI tracks are left out since their
/// input is silence), `(name, false)` for strips that output to a device. `main_in` /
/// `main_out` are left out.
fn wanted_extra(strips: &[&Strip], main_in: &str, main_out: &str) -> Vec<(String, bool)> {
    let mut v: Vec<(String, bool)> = Vec::new();
    for s in strips {
        let audio_track = s.kind == model::Kind::Track && !s.is_midi();
        if audio_track
            && s.input != Input::None
            && !s.in_dev.is_empty()
            && !programs::reserved(&s.in_dev)
            && s.in_dev != main_in
        {
            let k = (s.in_dev.clone(), true);
            if !v.contains(&k) {
                v.push(k);
            }
        }
        if matches!(s.out, Out::Ext(_))
            && !s.out_dev.is_empty()
            && !programs::reserved(&s.out_dev)
            && s.out_dev != main_out
        {
            let k = (s.out_dev.clone(), false);
            if !v.contains(&k) {
                v.push(k);
            }
        }
    }
    v
}

/// Sets the saved theme. A new install starts with Night, and saves it like a theme picked in
/// Preferences; a session from an older version keeps the look it had. True when it set Night.
fn start_theme(sess: &mut Session, existed: bool) -> bool {
    if let Some(t) = persist::load_theme() {
        super::style::set_theme(t);
        return false;
    }
    if existed || crate::paths::theme_file().exists() {
        return false;
    }
    super::style::set_theme(Theme::NIGHT);
    let _ = persist::save_theme(&Theme::NIGHT);
    sess.theme = "Night".to_string();
    true
}

impl App {
    /// Start-up, without a window: theme, session, What's new decision, autostart first run,
    /// MIDI thread, plugin scan if the catalogue is empty. Plugins are loaded on a worker
    /// thread and audio is started by the following `tick`s.
    /// Built on `App::blank`.
    // No `Default`: start-up has side effects (threads, autostart entry); `blank` is the
    // side-effect-free constructor.
    #[allow(clippy::new_without_default)]
    pub fn new() -> App {
        let (mut sess, existed, notice) = persist::open_session(&crate::paths::session_file());
        let new_look = start_theme(&mut sess, existed);
        // Native Login Items are opt-in. Only Linux manages an autostart file.
        let first_run = cfg!(target_os = "linux") && !sess.autostart_set;
        let mut app = App::blank(sess);
        app.core.notice = notice;
        #[cfg(target_os = "linux")]
        if first_run {
            crate::shell::autostart::set(true);
            app.sess.autostart_set = true;
        } else if crate::shell::autostart::enabled() {
            // Rewrites the entry so a moved program is still found (app-shell 2.6 step 2).
            crate::shell::autostart::set(true);
        }
        app.init_whats_new(existed);
        app.dirty = first_run || new_look;
        midi::spawn(app.midi.clone(), app.engine.clone());
        // MIDI inputs are opened by `restart_audio` once audio runs.
        if app.sess.plugins.is_empty() {
            app.start_scan();
        }
        app.request_load(LoadWhy::Start);
        app
    }

    fn init_whats_new(&mut self, existed: bool) {
        if existed {
            self.dialog_ui.whats_new_items = super::dialogs::entries_since(&self.sess.seen_version);
        }
        self.whats_new = existed && !self.dialog_ui.whats_new_items.is_empty();
        self.sess.seen_version = model::VERSION.to_string();
    }

    /// Called when a window (and so an egui context) is created: applies the style.
    pub fn attach(&mut self, ctx: &eframe::egui::Context) {
        super::style::apply(ctx);
        self.core.ctx = Some(ctx.clone());
    }

    /// Everything that must happen regularly whether or not a window exists. Called at the
    /// start of every frame, and once per second while hidden (50 ms while loading).
    /// Order: finished plugin loads (audio starts with the first) -> audio restart if wanted -> finished
    /// scan -> MIDI messages (apply mappings to the model, or learn) -> IR capture tick ->
    /// `flush_engine` -> refresh the shared MIDI maps -> session save timer.
    pub fn tick(&mut self) {
        self.tick_before_ui();
        self.finish_edits(false);
    }

    pub(super) fn tick_before_ui(&mut self) {
        self.core.ticks += 1;
        self.share_trust();
        self.poll_loader();
        #[cfg(target_os = "linux")]
        if self.audio.as_ref().is_some_and(|a| a.server_lost()) {
            // Trying now could block on a server that is just coming back.
            self.stop_audio();
            self.audio_failed(crate::audio::NO_SERVER.into());
        }
        if self.audio.as_ref().is_some_and(|a| a.restart_wanted()) {
            self.restart_audio();
        }
        // The server went away (or never ran), or had no playback device yet (a session manager
        // still starting): start again once it is back.
        if self.core.wait.as_ref().is_some_and(|w| w.ready()) {
            #[cfg(target_os = "linux")]
            {
                self.core.retried = Some(Instant::now());
                let expected = crate::audio::Mains::expected(&self.sess.audio, &self.core.mains);
                self.restart_audio();
                let missing = self.audio.as_ref().map(|b| expected.missing(&b.mains()));
                self.core.missing = missing.unwrap_or_default();
            }
            #[cfg(target_os = "macos")]
            self.restart_audio();
        }
        #[cfg(target_os = "linux")]
        if self.audio.as_mut().is_some_and(|a| a.follow_block()) {
            self.tell_buffer(true);
        }
        #[cfg(target_os = "macos")]
        if self.audio.as_ref().is_some_and(|a| a.midi_changed()) {
            self.reopen_midi();
        }
        #[cfg(target_os = "linux")]
        self.program_tick();
        // A device that appeared later: give the strips that name it their ports.
        if self.audio.as_ref().is_some_and(|a| a.devices_changed()) {
            self.core.extra = None;
            self.need_rebuild = true;
            // The backend links a ticked MIDI input that appears later: say so.
            #[cfg(target_os = "linux")]
            if self.status.starts_with(MIDI_ERROR) {
                self.reopen_midi();
            }
        }
        self.poll_scan();
        self.midi_tick();
        self.invalid_audio_tick();
        if !self.need_rebuild {
            self.sync_sidechains();
        }
        crate::builtin::ircapture::ui_tick();
        #[cfg(target_os = "linux")]
        self.plugin_tick();
        self.flush_engine();
        // After the flush: a rebuild may have pruned maps of deleted strips.
        self.midi.set_maps(&self.sess.maps);
        self.note_edits();
        self.poll_autosave();
        #[cfg(target_os = "linux")]
        self.poll_states();
        if !self.loading {
            self.save_when_due();
        }
    }

    fn save_when_due(&mut self) {
        let since = self.last_save.elapsed();
        let free = self.core.autosave.is_none() && (self.core.save_error.is_none() || since >= SAVE_RETRY);
        #[cfg(target_os = "linux")]
        let free = {
            self.read_states_when_due(since);
            let reading = self.core.reading.as_ref();
            free && reading.is_none_or(|r| r.edited == 0 || r.started.elapsed() >= READ_WAIT)
        };
        // Plugin calls run on this thread, so there is no other to read them on.
        #[cfg(not(target_os = "linux"))]
        if free && plugin_edited() && save_due(self.core.unsaved, true, since) {
            self.sync_plugin_states();
            self.core.unsaved = true;
        }
        if free && save_due(self.core.unsaved, false, since) {
            self.autosave();
        }
    }

    /// Time until the tick next looks for something nobody tells it about: on macOS a missing
    /// playback device, and the devices that came or went.
    pub(super) fn next_poll(&self) -> Option<Duration> {
        #[cfg(target_os = "macos")]
        return match &self.audio {
            None => self.core.wait.as_ref().map(crate::audio::Wait::next_poll),
            Some(b) => Some(b.next_poll()),
        };
        #[cfg(not(target_os = "macos"))]
        None
    }

    /// Starts to read the plugin states for a save that is due, when a plugin reported an edit or
    /// they were not read for long. Those that reported one come first.
    #[cfg(target_os = "linux")]
    fn read_states_when_due(&mut self, since: Duration) {
        let past = |t: Option<Instant>, wait| t.is_none_or(|t| t.elapsed() >= wait);
        if self.core.reading.is_some() || !past(self.core.last_read, SAVE_DIRTY) {
            return;
        }
        let edited = plugin_edited();
        let anyway = past(self.core.last_read, READ_ANYWAY);
        if !(edited || anyway) {
            return;
        }
        let mut devs = Vec::new();
        for c in &self.chans {
            if let Some(live) = live_of(c) {
                device::for_each(live, &mut |d| {
                    if is_plugin(d) {
                        devs.push(d.clone());
                    }
                });
            }
        }
        // Settings may also change in an open window without any other edit.
        let open = || devs.iter().any(|d| d.imp.editor_open());
        if !save_due(self.core.unsaved, edited, since) && !(anyway && open()) {
            return;
        }
        self.core.last_read = Some(Instant::now());
        // Edits plugins tell of from here on belong to the next reading.
        clear_plugin_edited();
        if devs.is_empty() {
            return;
        }
        let (mut devs, rest): (Vec<_>, Vec<_>) = devs.into_iter().partition(|d| d.imp.edited());
        let edited = devs.len();
        devs.extend(rest);
        let (tx, states) = crossbeam_channel::unbounded();
        let reader = std::thread::Builder::new().name("plugin states".into()).spawn(move || {
            for dev in devs {
                let state = model::hex_encode(&dev.imp.state());
                // Nobody waits for the rest.
                if tx.send((dev, state)).is_err() {
                    break;
                }
            }
        });
        match reader {
            Ok(reader) => {
                self.core.reading = Some(Reading {
                    states,
                    reader,
                    started: Instant::now(),
                    edited,
                    synced: Vec::new(),
                })
            }
            Err(e) => {
                eprintln!("bubbleton: cannot start the reader of plugin states: {e}");
                mark_plugin_edited();
            }
        }
    }

    /// An autosave is reading plugin states.
    pub(super) fn reading_states(&self) -> bool {
        #[cfg(target_os = "linux")]
        return self.core.reading.is_some();
        #[cfg(not(target_os = "linux"))]
        false
    }

    /// Takes the plugin states read so far. A device that was removed meanwhile needs them no
    /// more.
    #[cfg(target_os = "linux")]
    fn poll_states(&mut self) {
        let Some(r) = &mut self.core.reading else { return };
        // Asked first, so that nothing sent before the end is missed.
        let ended = r.reader.is_finished();
        let mut got: Vec<_> = r.states.try_iter().collect();
        r.edited = r.edited.saturating_sub(got.len());
        let mut unsure = false;
        if !got.is_empty() {
            for c in &mut self.chans {
                if c.live.len() != c.s.plugins.len() {
                    continue;
                }
                for (d, live) in device::pairs(&mut c.s.plugins, &c.live) {
                    let Some(i) = got.iter().position(|(dev, _)| std::sync::Arc::ptr_eq(dev, live)) else {
                        continue;
                    };
                    let (_, state) = got.swap_remove(i);
                    if d.state == state {
                        continue;
                    }
                    if r.synced.iter().any(|n| std::ptr::eq(n.as_ptr(), &raw const **live)) {
                        unsure = true;
                        continue;
                    }
                    d.state = state;
                    self.core.unsaved = true;
                }
            }
        }
        if unsure {
            // Which of the two is newer is not known, and this one may have taken an edit along.
            mark_plugin_edited();
        }
        if ended {
            self.core.reading = None;
        }
    }

    /// Tells when a plugin's process ended, and when the plugin runs again.
    #[cfg(target_os = "linux")]
    fn plugin_tick(&mut self) {
        if !crate::plugin::isolated::poll() {
            return;
        }
        // A strip may have what it waited for.
        self.need_sync = true;
        self.tell_waiting(false);
        let trouble = self.chans.iter().find_map(|c| {
            let (plugin, what) = device::trouble(&c.live)?;
            Some((format!("{plugin} on {}", c.s.name), what))
        });
        match trouble {
            Some((who, what)) => {
                self.status = format!("{who} {what}");
                self.core.trouble = Some(who);
            }
            None => {
                let told = self.core.trouble.take();
                // A restart can be over before a tick sees it.
                let restarted = self.chans.iter().find_map(|c| {
                    let (plugin, how) = device::restarted(&c.live)?;
                    Some(format!("{plugin} on {} {how} and runs again", c.s.name))
                });
                if let Some(s) = restarted.or(told.map(|who| format!("{who} runs again"))) {
                    self.status = s;
                }
            }
        }
    }

    /// Tells which strip plays without a plugin that still loads, and takes that back once
    /// none is. Only the end of a load, or of an audio error, brings up `new` news.
    fn tell_waiting(&mut self, new: bool) {
        let shown = self.core.waiting.take().is_some_and(|s| s == self.status);
        if shown {
            self.status.clear();
        }
        if !shown && !new {
            return;
        }
        let without = |c| Some((c, plays_without(c)?));
        if let Some((c, p)) = self.chans.iter().find_map(without) {
            self.status = format!("{} plays without {} until it is loaded", c.s.name, p.name);
            self.core.waiting = Some(self.status.clone());
        }
    }

    /// The latest routing information, also available to a headless mixer.
    pub fn programs(&self) -> &programs::View {
        &self.core.programs.view
    }

    /// Sources for a routing popup, excluding this mixer's own devices.
    pub fn strip_sources(&self, input: bool) -> Vec<crate::audio::Dev> {
        #[cfg(target_os = "linux")]
        let mut sources = self.audio.as_ref().map_or_else(
            || crate::audio::all_sources(input),
            |b| b.strip_sources(input, self.programs()),
        );
        #[cfg(not(target_os = "linux"))]
        let mut sources = crate::audio::all_sources(input);
        sources.retain(|d| !programs::reserved(&d.name));
        sources
    }

    /// Creation defaults apply only to fresh strips, never to a paste or restore.
    pub(super) fn new_strip_device(&mut self, s: &mut Strip) {
        let text = match s.kind {
            model::Kind::Track if !s.is_midi() && self.programs().supports(Dir::Play) => {
                Dir::Play.select(s);
                "an output device for other programs. Pick it as a program's output, or choose another Audio From."
            }
            model::Kind::Return if self.programs().supports(Dir::Rec) => {
                Dir::Rec.select(s);
                "an input device for other programs. To hear this return in your mix instead, set its Audio To to Master."
            }
            _ => return,
        };
        self.status = format!(r#""{}" is now {text}"#, s.name);
    }

    pub(super) fn identify_strip_devices(&mut self) {
        if self.programs().available && programs::ensure_wins(self.chans.iter_mut().map(|c| &mut c.s)) {
            self.dirty = true;
        }
    }

    #[cfg(target_os = "linux")]
    fn program_tick(&mut self) {
        self.identify_strip_devices();
        let Some(b) = &mut self.audio else { return };
        b.collect_program_ports();
        let devices = programs::device_names(self.chans.iter().map(|c| &c.s), None)
            .into_iter()
            .filter(|d| d.win != 0)
            .collect();
        if self.core.programs.update(b.client_name(), devices, &mut self.status) {
            // A re-created node has the same stable key but different port serials.
            self.core.extra = None;
            self.need_rebuild = true;
        }
    }

    fn sync_unloaded_devices(&mut self) {
        if self.loading {
            return;
        }
        let rate = self.rate_block();
        let mut failed = Vec::new();
        let mut defer = false;
        let mut unloaded = false;
        let cut = self.core.fading.is_some_and(|t| t.elapsed() >= FADE_WAIT);
        let mut fading = false;
        let missing = &mut self.missing_plugins;
        let standby = &mut self.core.standby;
        for ch in &mut self.chans {
            if ch.live.len() != ch.s.plugins.len() {
                continue;
            }
            let active = ch.s.active;
            let id = ch.s.id;
            // Only asked for a device that would be unloaded.
            let fades = |chain| self.engine.fades_out(id, chain, cut);
            for (at, (desc, slot)) in ch.s.plugins.iter_mut().zip(&mut ch.live).enumerate() {
                if let Live::Rack(chains) = slot {
                    let Some(cs) = &mut desc.chains else { continue };
                    for (c, (chain, slots)) in cs.iter_mut().zip(chains).enumerate() {
                        for (p, dev) in chain.plugins.iter_mut().zip(slots) {
                            if p.is_rack() || (dev.is_none() && missing.contains(&p.path) && !standby.holds(p)) {
                                continue;
                            }
                            let wanted = device::should_load(active, p.enabled, desc.enabled, chain.active);
                            if !wanted && dev.is_some() && p.enabled && desc.enabled {
                                // The tick after the next block unloads it.
                                let off = if active { Some((at, c)) } else { None };
                                if fades(off) {
                                    fading = true;
                                    continue;
                                }
                            }
                            if let Some(next) =
                                sync_device(p, dev.as_ref(), wanted, rate, missing, &mut failed, &mut defer, standby)
                            {
                                // The state it had goes to the file.
                                self.core.unsaved |= matches!(next, Live::Unloaded);
                                unloaded |= matches!(next, Live::Unloaded);
                                *dev = match next {
                                    Live::Dev(d) => Some(d),
                                    _ => None,
                                };
                                self.need_rebuild = true;
                            }
                        }
                    }
                } else {
                    let dev = match slot {
                        Live::Dev(d) => Some(&*d),
                        Live::Unloaded if !desc.is_rack() => None,
                        _ => continue,
                    };
                    let wanted = device::should_load(active, desc.enabled, true, true);
                    if !wanted && dev.is_some() && desc.enabled && fades(None) {
                        fading = true;
                        continue;
                    }
                    if let Some(next) = sync_device(desc, dev, wanted, rate, missing, &mut failed, &mut defer, standby)
                    {
                        self.core.unsaved |= matches!(next, Live::Unloaded);
                        unloaded |= matches!(next, Live::Unloaded);
                        *slot = next;
                        self.need_rebuild = true;
                    }
                }
            }
        }
        self.need_sync |= fading;
        self.core.fading = fading.then(|| self.core.fading.unwrap_or_else(Instant::now));
        if !failed.is_empty() {
            self.status = format!("Could not load: {}", failed.join(", "));
        }
        // The last snapshot for Undo still holds what was unloaded. A new one lets go of it.
        self.core.history.pending |= unloaded;
        if defer && !self.slots_queued() {
            self.request_load(LoadWhy::Slots(SlotWhy::Edit));
        }
    }

    /// Validate stored sources even for unloaded devices. VST3 handles bus changes idempotently.
    fn sync_sidechains(&mut self) {
        let ids: HashSet<_> = self.chans.iter().map(|ch| ch.s.id).collect();
        let mut changed = false;
        let mut sync = |desc: &mut PluginDesc, dev: Option<&DeviceRef>| {
            if desc.sidechain.is_some_and(|id| id != 0 && !ids.contains(&id)) {
                desc.sidechain = None;
                changed = true;
            }
            if let Some(dev) = dev {
                dev.imp.set_sidechain_active(desc.sidechain.is_some());
            }
        };
        for ch in &mut self.chans {
            let live = (ch.live.len() == ch.s.plugins.len()).then_some(&ch.live);
            for (i, desc) in ch.s.plugins.iter_mut().enumerate() {
                let slot = live.and_then(|l| l.get(i));
                sync(
                    desc,
                    match slot {
                        Some(Live::Dev(d)) => Some(d),
                        _ => None,
                    },
                );
                let Some(chains) = &mut desc.chains else { continue };
                for (c, chain) in chains.iter_mut().enumerate() {
                    let devices = match slot {
                        Some(Live::Rack(r)) => r.get(c).filter(|v| v.len() == chain.plugins.len()),
                        _ => None,
                    };
                    for (j, p) in chain.plugins.iter_mut().enumerate() {
                        sync(p, devices.and_then(|v| v[j].as_ref()));
                    }
                }
            }
        }
        if changed {
            self.touch_structure();
        }
    }

    /// Brings the engine up to date: a rebuild if `need_rebuild`, else a parameter sync if
    /// `need_sync` (a sync that reports a mismatch falls back to a rebuild); clears both flags.
    /// Called by `tick` and at the end of every frame, so a control change is heard at once.
    ///
    /// Devices are loaded and unloaded first, to match what the strips, racks, chains and
    /// devices now switch on: the engine never gets a strip switched on with the built-ins it
    /// needs still unloaded, which would play it dry for a frame. Plugins go to the loader
    /// thread behind "LOADING PLUGINS..." instead. Until then the strip is silent
    /// (`StripCfg::ready`), or goes on as it was if it already played.
    pub fn flush_engine(&mut self) {
        self.engine.park.store(self.sess.park, Ordering::Relaxed);
        // The sync notices the new latency and rebuilds the delay compensation.
        if crate::plugin::clap::LATENCY_CHANGED.swap(false, Ordering::Relaxed) {
            self.need_sync = true;
        }
        self.sync_unloaded_devices();
        if self.need_rebuild {
            self.rebuild_engine();
        } else if self.need_sync {
            self.need_sync = false;
            self.reconcile_extra();
            let cfgs = self.build_cfgs();
            if !self.engine.sync(&cfgs) {
                self.rebuild_engine();
            }
        }
        self.need_rebuild = false;
        self.need_sync = false;
        self.core.standby.tend(&self.chans, self.rate_block());
    }

    /// Rebuilds the engine from `chans` now (also prunes MIDI maps of strips that are gone
    /// and reconciles the extra audio devices).
    pub fn rebuild_engine(&mut self) {
        self.install_mixer(None);
    }

    /// [`Self::rebuild_engine`]. `other` for a mixer whose strips are not those the engine has:
    /// the pairs of strips (new id, old id) that go on all the same.
    fn install_mixer(&mut self, other: Option<&[(u32, u32)]>) {
        self.sync_sidechains();
        self.need_rebuild = false;
        self.need_sync = false;
        let n = self.sess.maps.len();
        let ids: Vec<u32> = self.chans.iter().map(|c| c.s.id).collect();
        self.sess.maps.retain(|m| ids.contains(&m.target.strip()));
        if self.sess.maps.len() != n {
            self.dirty = true;
        }
        self.reconcile_extra();
        let cfgs = self.build_cfgs();
        let (sr, block) = self.rate_block();
        match other {
            Some(whole) => self.engine.replace(cfgs, whole, sr, block),
            None => self.engine.rebuild(cfgs, sr, block),
        }
        self.core.retired.clear();
    }

    /// Stops audio, starts it again with `sess.audio`, prepares every device for the new rate
    /// and block size and rebuilds the engine. On failure: status "Audio device error: ...".
    pub fn restart_audio(&mut self) {
        self.stop_audio();
        match Backend::start(&self.sess.audio, self.engine.clone(), self.midi.clone()) {
            Ok(b) => {
                self.clear_audio_error();
                #[cfg(target_os = "linux")]
                self.core.programs.restart(b.client_name());
                self.audio = Some(b);
                self.prepare_devices();
                #[cfg(target_os = "linux")]
                self.tell_buffer(false);
                self.reopen_midi();
                self.rebuild_engine();
            }
            Err(e) => self.audio_failed(e),
        }
    }

    /// Audio runs: an error from an earlier failed start no longer holds. It may have covered why
    /// a strip is still silent.
    fn clear_audio_error(&mut self) {
        if self.status.starts_with(AUDIO_ERROR) {
            self.status.clear();
            if !self.loading {
                self.tell_waiting(true);
            }
        }
    }

    fn stop_audio(&mut self) {
        let (sr, block) = self.rate_block();
        // Empty the engine first so no device is processed while it is prepared again.
        self.engine.rebuild(Vec::new(), sr, block);
        #[cfg(target_os = "linux")]
        if let Some(b) = &self.audio {
            let (missing, ran) = (std::mem::take(&mut self.core.missing), b.mains());
            self.core.mains = crate::audio::Mains {
                input: missing.input.or(ran.input),
                output: missing.output.or(ran.output),
            };
        }
        self.audio = None;
        self.core.wait = None;
        self.core.extra = None;
    }

    /// Goes on without audio, and waits for a server or a device when that is what is missing.
    fn audio_failed(&mut self, e: String) {
        self.core.programs = programs::Programs::default();
        // Both get better without the user: the server starts, or its devices appear.
        if e == crate::audio::NO_SERVER || e == "No output device" {
            #[cfg(target_os = "linux")]
            let wait = crate::audio::Wait::start(&self.sess.audio, &self.core.mains, self.core.retried);
            #[cfg(target_os = "macos")]
            let wait = crate::audio::Wait::start();
            self.core.wait = Some(wait);
        }
        self.status = format!("{AUDIO_ERROR}{e}");
        self.rebuild_engine();
    }

    /// Tells in the status that another program `changed` the buffer size, and takes that back
    /// once the chosen size runs. A session without a choice (0) follows the server silently.
    #[cfg(target_os = "linux")]
    fn tell_buffer(&mut self, changed: bool) {
        let Some(now) = self.audio.as_ref().map(|b| b.info().block) else {
            return;
        };
        let shown = self.core.buffer.take().is_some_and(|s| s == self.status);
        if shown {
            self.status.clear();
        }
        if shown || changed {
            self.core.buffer = buffer_note(self.sess.audio.block, now);
            if let Some(s) = &self.core.buffer {
                self.status = s.clone();
            }
        }
    }

    /// Prepares every device for the rate and block size of the running audio. The engine must be
    /// empty, so that none is processed meanwhile.
    fn prepare_devices(&self) {
        let (sr, block) = self.rate_block();
        for c in &self.chans {
            device::for_each(&c.live, &mut |d| d.imp.prepare(sr, block));
        }
    }

    /// Applies `sess.audio`, which was `before`. When only the buffer size changed, the connection
    /// to the server stays. Devices and the engine are prepared for the new size all the same: the
    /// latency of a plugin can depend on it, and an IR capture must end.
    pub fn apply_audio(&mut self, before: &model::AudioCfg) {
        #[cfg(target_os = "linux")]
        {
            let block = self.sess.audio.block;
            let only_block = model::AudioCfg {
                block,
                ..before.clone()
            } == self.sess.audio;
            // While another size than the chosen one runs, another program or the server decides,
            // and waiting for ours would be in vain.
            let ours = |b: &Backend| before.block == 0 || b.info().block == before.block;
            if only_block && self.audio.as_mut().is_some_and(|b| ours(b) && b.set_block(block)) {
                let (sr, block) = self.rate_block();
                self.engine.rebuild(Vec::new(), sr, block);
                self.prepare_devices();
                self.tell_buffer(false);
                self.rebuild_engine();
                return;
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = before;
        self.restart_audio();
    }

    /// Reconnects the ticked MIDI inputs; sets "MIDI input unavailable: ..." on errors.
    /// Ticked names saved with stray bytes after a NUL are cleaned first and saved back.
    pub fn reopen_midi(&mut self) {
        if crate::midi::clean_port_names(&mut self.sess.midi_in) {
            self.dirty = true;
        }
        // The audio backend owns MIDI input connections.
        let Some(b) = self.audio.as_mut() else { return };
        let errs = b.set_midi_inputs(&self.sess.midi_in);
        if !errs.is_empty() {
            self.status = format!("{MIDI_ERROR}{}", errs.join(", "));
        } else if self.status.starts_with(MIDI_ERROR) {
            self.status.clear();
        }
    }

    /// Starts a plugin scan on a worker thread (status "Scanning plugins...").
    pub fn start_scan(&mut self) {
        let dirs = self.sess.plugin_dirs.clone();
        self.status = "Scanning plugins...".to_string();
        // A scan still running is detached; its result is lost (plugins-vst2-scan 2.9).
        match std::thread::Builder::new()
            .name("scan".into())
            .spawn(move || crate::plugin::scan::scan(&dirs))
        {
            Ok(h) => {
                self.core.scan = Some(h);
                self.scanning = true;
            }
            Err(e) => eprintln!("bubbleton: cannot start the plugin scan: {e}"),
        }
    }

    /// Loads a device for a description at the current rate and block size.
    pub fn load_device(&self, desc: &PluginDesc) -> Result<DeviceRef, String> {
        if desc.is_rack() {
            // Choice: racks have no device of their own; callers load their chains instead.
            return Err(format!("Could not load {}", desc.name));
        }
        let (sr, block) = self.rate_block();
        device::load(desc, sr, block)
    }

    /// Copies the state of every live device into its description, waiting for each.
    pub fn sync_plugin_states(&mut self) {
        // Before the reads: an edit made during one belongs to the next save.
        clear_plugin_edited();
        for i in 0..self.chans.len() {
            self.sync_states_of(i, 0..usize::MAX);
        }
    }

    /// [`App::sync_plugin_states`] for some top-level devices of one strip, racks with all in them.
    pub(super) fn sync_states_of(&mut self, strip: usize, devs: std::ops::Range<usize>) {
        let Some(c) = self.chans.get_mut(strip) else { return };
        let n = c.live.len();
        // A strip whose devices are not loaded keeps the states it was loaded with.
        if n != c.s.plugins.len() {
            return;
        }
        let devs = devs.start.min(n)..devs.end.min(n);
        let live = &c.live[devs.clone()];
        // The file does not have them yet, whether or not the plugin told of an edit.
        self.core.unsaved |= device::sync_states(&mut c.s.plugins[devs], live);
        #[cfg(target_os = "linux")]
        if let Some(r) = &mut self.core.reading {
            device::for_each(live, &mut |d| r.synced.push(std::sync::Arc::downgrade(d)));
        }
    }

    /// The mixer has changes the session file does not have yet.
    pub fn unsaved(&self) -> bool {
        self.dirty || self.core.unsaved
    }

    /// The tick has a save to start or to end soon. Not while the disk fails or takes long: the
    /// window need not draw at full speed until that is over.
    pub(super) fn save_waits(&self) -> bool {
        let writing = self.core.autosave.is_some();
        self.dirty || self.core.save_error.is_none() && (writing || self.core.unsaved)
    }

    /// Saves the session and returns once it is on the disk or could not be written. `force`
    /// also collects plugin states first.
    pub fn save_session(&mut self, force: bool) {
        self.end_autosave();
        if force {
            self.sync_plugin_states();
        } else {
            self.collect_builtin_states();
        }
        self.write_session();
    }

    /// Copies the states of built-in devices into the descriptions before a save: their edits
    /// only mark the session dirty, and reading them needs no plugin call.
    fn collect_builtin_states(&mut self) {
        for c in &mut self.chans {
            if c.live.len() == c.s.plugins.len() {
                sync_builtin_states(&mut c.s.plugins, &c.live);
            }
        }
    }

    fn session_path(&self) -> std::path::PathBuf {
        self.core.session_path.clone().unwrap_or_else(default_session_path)
    }

    /// Saves a copy of the session on a thread of its own: a busy disk can take seconds, and
    /// the window must not wait for it. The next one starts only after [`App::poll_autosave`]
    /// saw this one end, with the mixer as it is by then, so an older session never replaces a
    /// newer one.
    fn autosave(&mut self) {
        self.collect_builtin_states();
        let mut sess = self.sess.clone();
        sess.strips = self.chans.iter().map(|c| c.s.clone()).collect();
        let path = self.session_path();
        let writer = std::thread::Builder::new()
            .name("autosave".into())
            .spawn(move || persist::save_session_to(&path, &sess));
        match writer {
            Ok(writer) => {
                self.core.unsaved = false;
                self.core.autosave = Some(Autosave {
                    writer,
                    started: Instant::now(),
                    slow: false,
                });
            }
            Err(_) => self.write_session(),
        }
    }

    /// Takes the outcome of an autosave that has ended, and tells of one that takes long.
    fn poll_autosave(&mut self) {
        let Some(save) = &mut self.core.autosave else { return };
        if !save.writer.is_finished() {
            if !save.slow && save.started.elapsed() >= SAVE_SLOW {
                save.slow = true;
                self.status = "The session is not saved yet: the disk is taking long.".into();
                self.core.save_error = Some(self.status.clone());
            }
            return;
        }
        self.end_autosave();
    }

    /// Waits for the autosave, if there is one, and takes its outcome.
    fn end_autosave(&mut self) {
        let Some(save) = self.core.autosave.take() else { return };
        match save.writer.join() {
            Ok(saved) => self.session_saved(saved),
            // The writer panicked: this save is made here instead, with the edits made since.
            Err(_) => self.save_session(false),
        }
    }

    /// Writes the session file from the descriptions as they are (no state collection) and
    /// waits for the disk.
    fn write_session(&mut self) {
        // Every caller ended the autosave first: both use the same temporary file.
        debug_assert!(self.core.autosave.is_none());
        // The file gets the newest edits too, and undo must still hear of them.
        self.note_edits();
        self.sess.strips = self.chans.iter().map(|c| c.s.clone()).collect();
        let saved = persist::save_session_to(&self.session_path(), &self.sess);
        self.sess.strips.clear();
        if saved.is_ok() {
            self.core.unsaved = false;
        }
        self.session_saved(saved);
    }

    /// After a save. A failed one leaves the changes marked as unsaved, and the status says so
    /// at each try. The plugin states read for it are in the descriptions, so the next try
    /// writes them too.
    fn session_saved(&mut self, saved: std::io::Result<()>) {
        self.last_save = Instant::now();
        let told = self.core.save_error.take();
        match saved {
            Ok(()) => {
                if told.is_some_and(|t| t == self.status) {
                    self.status.clear();
                }
            }
            Err(e) => {
                self.core.unsaved = true;
                self.status = format!("Could not save the session, will try again: {e}");
                self.core.save_error = Some(self.status.clone());
            }
        }
    }

    /// Saves the current mixer as preset `name` (status "Saved preset '...'").
    pub fn save_preset(&mut self, name: &str) {
        self.sync_plugin_states();
        let p = Preset {
            strips: self.chans.iter().map(|c| c.s.clone()).collect(),
            maps: self.sess.maps.clone(),
        };
        match persist::save_preset(name, &p) {
            Ok(()) => {
                self.status = format!("Saved preset '{name}'");
                self.sess.preset = name.to_string();
                self.dirty = true;
            }
            Err(e) => self.status = format!("Could not save preset: {e}"),
        }
    }

    /// Loads preset `name`: replaces strips and maps, loads its plugins on the loader thread.
    pub fn load_preset(&mut self, name: &str) {
        let path = crate::paths::presets_dir().join(format!("{name}.json"));
        match persist::open_preset(&path) {
            Ok((p, notice)) => {
                self.core.notice = notice;
                self.apply_preset(name, p);
            }
            Err(e) => self.status = e,
        }
    }

    /// Tells the plugin check which folders and files the session allows.
    fn share_trust(&self) {
        crate::plugin::trust::share(&self.sess.plugin_dirs, &self.sess.allowed_plugins);
    }

    /// The user chose this plugin file (dropped it on the window): it may load wherever it is.
    pub fn allow_plugin(&mut self, path: &str) {
        if !self.sess.allowed_plugins.iter().any(|p| p == path) {
            self.sess.allowed_plugins.push(path.to_string());
            self.dirty = true;
        }
        self.share_trust();
    }

    /// Append a saved rack to a strip, preserving the unloaded slots of inactive chains.
    pub fn load_rack(&mut self, strip: usize, path: &Path) {
        let rack = match persist::load_rack_desc(path) {
            Ok(rack) => rack,
            Err(e) => {
                // The persistence reader already prefixes I/O and JSON errors.
                self.status = if e == "Not a Bubbleton rack" || e.starts_with("Could not load rack: ") {
                    e
                } else {
                    format!("Could not load rack: {e}")
                };
                return;
            }
        };
        let (sr, block) = self.rate_block();
        let Some(active) = self.chans.get(strip).map(|ch| ch.s.active) else {
            return;
        };
        let descs = std::slice::from_ref(&rack);
        let mut errors = Vec::new();
        // Its plugins are loaded on the loader thread, which then tells what is missing.
        let plugins = device::wants_plugin(descs, active);
        let live = device::load_builtins_active(descs, active, sr, block, &mut errors);
        record_builtin_failures(descs, &live, active, &mut self.missing_plugins, &mut Vec::new());
        if plugins {
            retry_plugins(descs, &mut self.missing_plugins);
            self.request_load(LoadWhy::Slots(SlotWhy::Rack(rack.name.clone(), errors)));
        } else {
            self.status = rack_status(&rack.name, &errors);
        }
        let Some(ch) = self.chans.get_mut(strip) else { return };
        let dev = ch.s.plugins.len();
        ch.s.plugins.push(rack);
        ch.live.extend(live);
        self.dev_ui.selection = Default::default();
        self.devsel = Some(DevLoc {
            strip,
            dev,
            chain: None,
        });
        self.touch_structure();
    }

    /// Handle a dropped file using the most recently attached window, if any.
    pub fn dropped_file(&mut self, path: &Path) {
        let ctx = self.core.ctx.clone().unwrap_or_default();
        super::frame::dropped_file(self, &ctx, path);
    }

    /// Exit: save the session (plugin states collected first), stop audio (MIDI inputs go
    /// with it), empty the engine, close editors, then drop every device, in strip order.
    ///
    /// On Linux, slow plugin calls are bounded. On macOS plugin calls run on the
    /// AppKit main thread, so waiting here for a worker to dispatch back would deadlock.
    ///
    /// Choice, differing from app-shell 2.11 step 3: the session is saved even while plugins
    /// are loading. Strips whose devices are not loaded yet keep the states read from the
    /// file (`sync_plugin_states` skips them), so nothing half-loaded is written, and the
    /// changes made meanwhile (faders, names, strips, preset name) are not lost.
    pub fn shutdown(&mut self) {
        // First, so that nothing that goes wrong below ends the program in the middle of it.
        self.end_autosave();
        // Their states are in the descriptions. They close while the rest is saved.
        self.core.standby = Standby::default();
        self.core.programs = programs::Programs::default();
        // What was read so far stands in for a plugin that does not answer below. Nothing more
        // of it is taken: the states read from here on are newer.
        #[cfg(target_os = "linux")]
        self.poll_states();
        #[cfg(target_os = "linux")]
        let reader = self.core.reading.take().map(|r| r.reader);
        #[cfg(target_os = "macos")]
        self.sync_plugin_states();
        #[cfg(target_os = "linux")]
        {
            // A strip whose devices are not loaded keeps the states it was loaded with.
            let chains: Vec<(&mut [PluginDesc], &[Live])> = self
                .chans
                .iter_mut()
                .filter(|c| c.live.len() == c.s.plugins.len())
                .map(|c| (c.s.plugins.as_mut_slice(), c.live.as_slice()))
                .collect();
            let late = device::sync_states_until(chains, EXIT_STATE_WAIT);
            if !late.is_empty() {
                crate::shell::STUCK.store(true, std::sync::atomic::Ordering::SeqCst);
                eprintln!(
                    "bubbleton: no state from {} within {} s; the session keeps their last saved state",
                    late.join(", "),
                    EXIT_STATE_WAIT.as_secs()
                );
            }
        }
        self.write_session();
        if let Some(e) = &self.core.save_error {
            // Once more, for a disk that was only busy or full for a moment. The file of the
            // last save that worked is still there if this fails too.
            eprintln!("bubbleton: {e}");
            std::thread::sleep(EXIT_SAVE_RETRY);
            self.write_session();
            if self.core.save_error.is_some() {
                eprintln!("bubbleton: the changes since the last save are lost");
            }
        }

        if let Some(b) = self.audio.take()
            && crate::util::run_bounded("audio stop", EXIT_AUDIO_WAIT, move || drop(b)).is_none()
        {
            crate::shell::STUCK.store(true, std::sync::atomic::Ordering::SeqCst);
            eprintln!(
                "bubbleton: the audio server did not close the client within {} s; not waiting",
                EXIT_AUDIO_WAIT.as_secs()
            );
        }
        #[cfg(target_os = "linux")]
        if let Some(w) = self.core.wait.take()
            && crate::util::run_bounded("audio wait", EXIT_AUDIO_WAIT, move || w.stop()).is_none()
        {
            crate::shell::STUCK.store(true, std::sync::atomic::Ordering::SeqCst);
            eprintln!(
                "bubbleton: the audio server did not answer within {} s; not waiting",
                EXIT_AUDIO_WAIT.as_secs()
            );
        }
        // The mapping thread lives on and holds the engine, and the engine holds every
        // device: an empty engine and empty live lists let the devices be released now
        // (plugins get their close calls) instead of never.
        let (sr, block) = self.rate_block();
        if !self.engine.try_rebuild(Vec::new(), sr, block, EXIT_ENGINE_WAIT) {
            crate::shell::STUCK.store(true, std::sync::atomic::Ordering::SeqCst);
            eprintln!(
                "bubbleton: the audio engine stayed busy for {} s; devices are not released",
                EXIT_ENGINE_WAIT.as_secs()
            );
            return;
        }
        let lives: Vec<Vec<Live>> = self.chans.iter_mut().map(|c| std::mem::take(&mut c.live)).collect();
        let history = std::mem::take(&mut self.core.history);
        let release = move || {
            drop(history);
            for l in &lives {
                device::close_editors(l);
            }
            drop(lives);
            // It may still hold a device.
            #[cfg(target_os = "linux")]
            let _ = reader.map(JoinHandle::join);
            #[cfg(target_os = "linux")]
            crate::plugin::isolated::wait_closed();
        };
        #[cfg(target_os = "macos")]
        release();
        #[cfg(target_os = "linux")]
        if crate::util::run_bounded("release devices", EXIT_DEVICE_WAIT, release).is_none() {
            crate::shell::STUCK.store(true, std::sync::atomic::Ordering::SeqCst);
            eprintln!(
                "bubbleton: plugins did not close within {} s; not waiting",
                EXIT_DEVICE_WAIT.as_secs()
            );
        }
    }

    // ---- private -------------------------------------------------------------------------

    /// Rate and largest block devices are prepared for: of the running audio, else of the settings (0 = 48000 / 128).
    pub(super) fn rate_block(&self) -> (f64, usize) {
        match &self.audio {
            Some(b) => (b.info().sr, b.max_block()),
            None => {
                let sr = if self.sess.audio.sr == 0 {
                    48000.0
                } else {
                    self.sess.audio.sr as f64
                };
                let block = if self.sess.audio.block == 0 {
                    128
                } else {
                    self.sess.audio.block
                };
                (sr, block)
            }
        }
    }

    /// One engine configuration per channel, in strip order.
    pub(super) fn build_cfgs(&self) -> Vec<StripCfg> {
        let cfg = |c| {
            let mut cfg = strip_cfg(c, self.audio.as_ref(), &self.missing_plugins);
            if !cfg.ready {
                hold_racks(&mut cfg, c, &self.engine, &self.missing_plugins);
            }
            cfg
        };
        self.chans.iter().map(cfg).collect()
    }

    /// Makes the backend's extra devices match what the strips name (only when it changed).
    fn reconcile_extra(&mut self) {
        let Some(b) = self.audio.as_mut() else { return };
        let strips: Vec<&Strip> = self.chans.iter().map(|c| &c.s).collect();
        // The device really in use (the backend falls back when the saved one is missing).
        let main_out = b.info().out_name.clone();
        let wanted = wanted_extra(&strips, &self.sess.audio.wasapi_in, &main_out);
        if self.core.extra.as_ref() != Some(&wanted) {
            #[cfg(target_os = "linux")]
            {
                let mut groups: Vec<_> = wanted
                    .iter()
                    .map(|(name, input)| (name.clone(), *input, vec![]))
                    .collect();
                for s in &strips {
                    for dir in [Dir::Play, Dir::Rec] {
                        if dir.active(s)
                            && let Some(serials) = self.core.programs.view.ports.get(&(s.win, dir))
                        {
                            groups.push((programs::node_name(s.win, dir), dir == Dir::Play, serials.clone()));
                        }
                    }
                }
                b.set_extra_ports(&groups);
            }
            #[cfg(not(target_os = "linux"))]
            b.set_extra(&wanted);
            self.core.extra = Some(wanted);
        }
    }

    /// Replaces the mixer with a preset and queues its plugins for loading.
    fn apply_preset(&mut self, name: &str, p: Preset) {
        self.checkpoint();
        // The entry the load records brings back other strips: they start fresh on Undo too.
        self.core.history.fresh_next = true;
        let mut strips = p.strips;
        model::repair(&mut strips);
        let mut new: Vec<Channel> = strips.into_iter().map(Channel::new).collect();
        self.core.history.identify(&mut new);
        // Before the editors close: a plugin that is busy with that answers late.
        let kept = spares::keep(&self.chans, &mut new);
        self.core.history.hand_over(&kept.devices);
        for c in &self.chans {
            device::close_editors(&c.live);
        }
        self.chans = new;
        self.core.spares = kept.single;
        self.sess.maps = p.maps;
        self.sel = vec![0];
        self.cur = 0;
        self.devsel = None;
        self.dev_ui = Default::default();
        self.rename = None;
        self.armed = None;
        // Choice: an open browser would target a strip of the old list.
        super::browser::close(self);
        // The Save Rack dialog names a rack of the old list, perhaps by a strip index and id
        // the preset reuses.
        self.dialog_ui.save_rack = None;
        self.sess.preset = name.to_string();
        self.request_load(LoadWhy::Preset(name.to_string()));
        self.empty_slots();
        self.touch_structure();
        // At once, and in one step: what goes on in the new mixer has no gap. The preset's
        // strips are new strips even with the id of a strip they replace: only those that go on
        // whole take over the levels to ramp from, and none held notes or loudness.
        self.install_mixer(Some(&kept.whole));
        // Not in the next frame: strips are silent until this load is done.
        self.poll_loader();
    }

    /// Gives every strip whose devices were never loaded a live list with empty slots.
    fn empty_slots(&mut self) {
        for c in self.chans.iter_mut().filter(|c| c.live.len() != c.s.plugins.len()) {
            let empty = |p: &PluginDesc| match &p.chains {
                Some(chains) => Live::Rack(chains.iter().map(|c| vec![None; c.plugins.len()]).collect()),
                None => Live::Unloaded,
            };
            c.live = c.s.plugins.iter().map(empty).collect();
        }
    }

    /// The empty slots that should hold a device, are not known to be missing, get none from
    /// [`Standby`] at the next flush and whose description passes `pick`, in strip and list order.
    fn restore_jobs(&self, pick: impl Fn(&PluginDesc) -> bool) -> Vec<Restored> {
        let mut jobs = Vec::new();
        let missing = &self.missing_plugins;
        let wanted =
            |p: &PluginDesc| !p.is_rack() && !missing.contains(&p.path) && !self.core.standby.holds(p) && pick(p);
        for (strip, ch) in self.chans.iter().enumerate() {
            let Some(live) = live_of(ch) else { continue };
            let strip_id = ch.s.id;
            for (dev, (desc, slot)) in ch.s.plugins.iter().zip(live).enumerate() {
                match slot {
                    Live::Unloaded if wanted(desc) && device::should_load(ch.s.active, desc.enabled, true, true) => {
                        jobs.push(Restored {
                            strip,
                            strip_id,
                            dev,
                            chain: None,
                            desc: desc.clone(),
                        })
                    }
                    Live::Rack(chains) => {
                        let Some(cs) = &desc.chains else { continue };
                        for (c, (chain, devs)) in cs.iter().zip(chains).enumerate() {
                            for (i, (p, d)) in chain.plugins.iter().zip(devs).enumerate() {
                                if d.is_none()
                                    && wanted(p)
                                    && device::should_load(ch.s.active, p.enabled, desc.enabled, chain.active)
                                {
                                    jobs.push(Restored {
                                        strip,
                                        strip_id,
                                        dev,
                                        chain: Some((c, i)),
                                        desc: p.clone(),
                                    });
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        jobs
    }

    /// After Undo or Redo put back devices that are not loaded: when a plugin is among them,
    /// they are loaded on the loader thread behind "LOADING PLUGINS...", as a preset's are,
    /// so a slow or hung plugin cannot hold the window. Built-ins alone load at once in the
    /// next engine flush. Returns whether a load was queued.
    pub(super) fn load_restored(&mut self, redo: bool) -> bool {
        let plugin = |p: &PluginDesc| !device::is_builtin(&p.path);
        if self.restore_jobs(plugin).is_empty() {
            return false;
        }
        self.request_load(LoadWhy::Slots(SlotWhy::Restore(redo)));
        true
    }

    /// Fills, on the loader thread, the plugin slots an edit has just left empty (Paste,
    /// Duplicate), forgetting earlier failures of those plugins.
    pub(super) fn load_added(&mut self, descs: &[PluginDesc]) {
        retry_plugins(descs, &mut self.missing_plugins);
        if !self.slots_queued() {
            self.request_load(LoadWhy::Slots(SlotWhy::Edit));
        }
    }

    /// Inserts devices once the loader thread has loaded them (see `ops::insert_devices`).
    pub(super) fn load_insert(&mut self, insert: super::ops::PendingInsert) {
        self.request_load(LoadWhy::Insert(insert));
    }

    /// True when a slot load is waiting or running: it fills every empty slot it finds.
    fn slots_queued(&self) -> bool {
        let slots = |w: &LoadWhy| matches!(w, LoadWhy::Slots(_));
        self.core.pending.iter().any(slots) || self.core.loader.as_ref().is_some_and(|l| slots(&l.why))
    }

    /// Queues a load. A session or preset load replaces every strip: it supersedes the loads
    /// before it, waiting or running.
    fn request_load(&mut self, why: LoadWhy) {
        if matches!(why, LoadWhy::Start | LoadWhy::Preset(_)) {
            self.core.pending.clear();
            self.core.epoch += 1;
            // Every plugin is tried again, and its strip waits for it.
            self.missing_plugins.clear();
        }
        self.core.pending.push_back(why);
        self.loading = true;
    }

    fn shape(&self) -> Vec<(u32, Vec<String>)> {
        self.chans
            .iter()
            .map(|c| (c.s.id, c.s.plugins.iter().map(|p| p.path.clone()).collect()))
            .collect()
    }

    /// Installs a finished load, or starts a pending one (not before the second tick, so the
    /// window paints "LOADING PLUGINS..." first).
    fn poll_loader(&mut self) {
        // Asked before the parts are taken: a loader that ended has sent all of them.
        let ended = self.core.loader.as_ref().is_some_and(|l| l.handle.is_finished());
        if ended || !AT_END {
            self.take_parts();
        }
        if ended && let Some(l) = self.core.loader.take() {
            let res = l.handle.join();
            // A stale load is dropped: a session or preset load replaced its strips.
            if l.epoch == self.core.epoch {
                self.missing_plugins.extend(l.missing);
                let mut failed = l.failed;
                failed.sort();
                let failed = failed.into_iter().flat_map(|(_, names)| names).collect();
                match (res, l.why) {
                    (Ok(devices), LoadWhy::Insert(insert)) => self.install_inserted(insert, devices, l.rate),
                    // Each slot's or inserted device's load is caught on its own; nothing to mark.
                    (_, why @ (LoadWhy::Slots(_) | LoadWhy::Preset(_) | LoadWhy::Insert(_))) => {
                        self.finish_load(failed, why)
                    }
                    (Ok(_), why) => {
                        // Strips edited meanwhile have none yet. They are loaded next, and those
                        // that already play keep their devices.
                        self.empty_slots();
                        self.finish_load(failed, why);
                    }
                    (Err(_), why) => self.give_up(why),
                }
            }
        }

        if self.core.loader.is_none()
            && self.core.ticks >= 2
            && let Some(why) = self.core.pending.pop_front()
        {
            self.spawn_loader(why);
        }
        self.loading = self.core.loader.is_some() || !self.core.pending.is_empty();
    }

    fn spawn_loader(&mut self, why: LoadWhy) {
        self.share_trust();
        // Before the plugins, so that a slow one holds up its own strip only.
        if AUDIO_FIRST && why == LoadWhy::Start && self.audio.is_none() {
            self.restart_audio();
        }
        let rate = self.rate_block();
        let shape = self.shape();
        let (send, parts) = crossbeam_channel::unbounded();
        let work: Box<dyn FnOnce() -> Vec<(PluginDesc, super::ops::Inserted)> + Send> = match &why {
            LoadWhy::Slots(_) | LoadWhy::Preset(_) => {
                self.empty_slots();
                let jobs = self.restore_jobs(|_| true);
                let mut spares = std::mem::take(&mut self.core.spares);
                if jobs.is_empty() {
                    self.finish_load(Vec::new(), why);
                    return;
                }
                // Those that ran in the mixer before only have to be prepared again.
                let (kept, new): (Vec<_>, Vec<_>) = (0..jobs.len())
                    .map(|i| (i, spares.remove(&jobs[i].desc.uid)))
                    .partition(|(_, dev)| dev.is_some());
                Box::new(move || {
                    let done = |index: usize, loaded: Result<DeviceRef, String>| {
                        let job = jobs[index].clone();
                        let e = loaded.as_ref().err();
                        let _ = send.send(Part {
                            index,
                            failed: e.map(|_| job.desc.name.clone()).into_iter().collect(),
                            errors: e.map(|e| format!("{}: {e}", job.desc.name)).into_iter().collect(),
                            missing: e.map(|_| job.desc.path.clone()).into_iter().collect(),
                            loaded: Loaded::Slot(job, loaded.map_or_else(Live::Missing, Live::Dev)),
                        });
                        // Not only in the next frame, up to 50 ms away: its strip may be silent.
                        crate::shell::wake();
                    };
                    let load = |jobs_of: &[usize]| {
                        let descs: Vec<&PluginDesc> = jobs_of.iter().map(|&i| &jobs[i].desc).collect();
                        let done = |k: usize, loaded| done(jobs_of[k], loaded);
                        crate::plugin::pool::load_each(&descs, rate.0, rate.1, &done);
                    };
                    let new: Vec<usize> = new.into_iter().map(|(i, _)| i).collect();
                    std::thread::scope(|s| {
                        let renew = || {
                            for (i, dev) in kept {
                                match dev.and_then(|d| spares::renew(&d, rate)) {
                                    Some(dev) => done(i, Ok(dev)),
                                    None => load(&[i]),
                                }
                            }
                        };
                        if new.is_empty() {
                            renew();
                        } else {
                            s.spawn(renew);
                            load(&new);
                        }
                    });
                    Vec::new()
                })
            }
            LoadWhy::Insert(insert) => {
                let insert = insert.clone();
                Box::new(move || {
                    let mut inserted = Vec::new();
                    for mut desc in insert.devices {
                        let loaded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            super::ops::load_inserted(&mut desc, insert.active, rate)
                        }))
                        .unwrap_or_else(|_| super::ops::Inserted::failed("Could not load"));
                        inserted.push((desc, loaded));
                    }
                    inserted
                })
            }
            LoadWhy::Start => {
                // Devices already live (a load started again after the strips changed) are
                // loaded from their current state, not from the one they were first loaded with.
                self.sync_plugin_states();
                self.missing_plugins.clear();
                let descs: Vec<_> = self.chans.iter().map(|c| (c.s.active, c.s.plugins.clone())).collect();
                Box::new(move || {
                    device::load_chains_active(&descs, rate.0, rate.1, &|index, live| {
                        let (active, plugins) = &descs[index];
                        let (mut missing, mut failed) = Default::default();
                        record_failures(plugins, &live, *active, &mut missing, &mut failed);
                        let _ = send.send(Part {
                            index,
                            loaded: Loaded::Strip(live),
                            failed,
                            errors: Vec::new(),
                            missing,
                        });
                    });
                    Vec::new()
                })
            }
        };
        let work = move || {
            let result = work();
            // Hidden in the tray, the loop would look only at its next 50 ms tick.
            crate::shell::wake();
            result
        };
        match std::thread::Builder::new().name("plugin loader".into()).spawn(work) {
            Ok(handle) => {
                self.core.loader = Some(Loader {
                    handle,
                    parts,
                    failed: Vec::new(),
                    missing: HashSet::new(),
                    why,
                    shape,
                    rate,
                    epoch: self.core.epoch,
                })
            }
            Err(e) => {
                eprintln!("bubbleton: cannot start the plugin loader: {e}");
                self.give_up(why);
            }
        }
    }

    /// The loader itself failed: every strip it left without devices has them marked as missing
    /// rather than tried again.
    fn give_up(&mut self, why: LoadWhy) {
        for c in self.chans.iter_mut().filter(|c| c.live.len() != c.s.plugins.len()) {
            self.missing_plugins.extend(c.s.plugins.iter().map(|p| p.path.clone()));
            let missing = |_: &PluginDesc| Live::Missing("Could not load".into());
            c.live = c.s.plugins.iter().map(missing).collect();
        }
        self.finish_load(Vec::new(), why);
    }

    /// Installs what the loader thread has loaded since the last call. The next engine flush lets
    /// the strips in that have all their devices.
    fn take_parts(&mut self) {
        let now = self.rate_block();
        let Some(mut l) = self.core.loader.take() else { return };
        for part in l.parts.try_iter() {
            if l.epoch != self.core.epoch {
                continue;
            }
            match part.loaded {
                Loaded::Strip(live) => {
                    let paths = |c: &Channel| c.s.plugins.iter().map(|p| p.path.clone()).collect::<Vec<_>>();
                    let Some((id, shape)) = l.shape.get(part.index) else {
                        continue;
                    };
                    // It may have moved.
                    let Some(c) = self.chans.iter_mut().find(|c| c.s.id == *id) else {
                        continue;
                    };
                    if paths(c) != *shape || live.len() != shape.len() {
                        continue;
                    }
                    if now != l.rate {
                        device::for_each(&live, &mut |d| d.imp.prepare(now.0, now.1));
                    }
                    // Instances replaced by a new load: their editor windows go with them.
                    device::close_editors(&c.live);
                    c.live = live;
                }
                Loaded::Slot(job, live) => {
                    if let Live::Dev(d) = &live {
                        self.missing_plugins.remove(&job.desc.path);
                        if now != l.rate {
                            d.imp.prepare(now.0, now.1);
                        }
                    }
                    self.fill_slot(job, live);
                }
            }
            l.missing.extend(part.missing);
            let failed = match l.why {
                // The rack wording names each device with its error.
                LoadWhy::Slots(SlotWhy::Rack(..)) => part.errors,
                _ => part.failed,
            };
            l.failed.push((part.index, failed));
            self.need_rebuild = true;
        }
        self.core.loader = Some(l);
    }

    /// Puts a loaded device into the slot `job` was made for, if that is still there and empty:
    /// edits made during the load may have moved or filled it.
    fn fill_slot(&mut self, job: Restored, live: Live) {
        let Some(ch) = self.chans.get_mut(job.strip).filter(|ch| ch.s.id == job.strip_id) else {
            return;
        };
        if ch.live.len() != ch.s.plugins.len() {
            return;
        }
        let (Some(desc), Some(slot)) = (ch.s.plugins.get(job.dev), ch.live.get_mut(job.dev)) else {
            return;
        };
        let same = |p: &PluginDesc| p.path == job.desc.path && p.uid == job.desc.uid;
        match (job.chain, slot) {
            (None, slot @ Live::Unloaded) if same(desc) => *slot = live,
            (Some((c, i)), Live::Rack(chains)) => {
                let path = desc.chains.as_ref().and_then(|cs| cs.get(c)?.plugins.get(i));
                if let Some(empty @ None) = chains.get_mut(c).and_then(|devs| devs.get_mut(i))
                    && path.is_some_and(same)
                    && let Live::Dev(d) = live
                {
                    *empty = Some(d);
                }
            }
            _ => {}
        }
    }

    fn install_inserted(
        &mut self,
        insert: super::ops::PendingInsert,
        mut devices: Vec<(PluginDesc, super::ops::Inserted)>,
        rate: (f64, usize),
    ) {
        let now = self.rate_block();
        if now != rate {
            for (_, loaded) in &mut devices {
                loaded.prepare(now);
            }
        }
        // The strip may have moved; one that is gone takes nothing.
        let strip = match self.chans.get(insert.target.strip) {
            Some(ch) if ch.s.id == insert.strip_id => Some(insert.target.strip),
            _ => self.chans.iter().position(|ch| ch.s.id == insert.strip_id),
        };
        if let Some(strip) = strip {
            let target = super::BrowserTarget { strip, ..insert.target };
            super::ops::insert_loaded(self, target, insert.gap, devices);
            super::ops::fix_refs(self);
        }
        self.finish_load(Vec::new(), LoadWhy::Insert(insert));
    }

    /// Status text and engine/audio start after a load.
    fn finish_load(&mut self, failed: Vec<String>, why: LoadWhy) {
        self.loading = self.core.loader.is_some() || !self.core.pending.is_empty();
        let notice = match &why {
            LoadWhy::Start | LoadWhy::Preset(_) => self.core.notice.clone(),
            _ => None,
        };
        // The loader followed the on/off states of when it started: devices switched on since
        // are loaded before the engine is built from the list.
        self.sync_unloaded_devices();
        let list = failed.join(", ");
        let all_loaded = failed.is_empty();
        match why {
            LoadWhy::Start => {
                // That there is no audio matters more.
                if !failed.is_empty() && !self.status.starts_with(AUDIO_ERROR) {
                    // Choice: the session has no name, so the Duplicate wording is used.
                    self.status = format!("Could not load: {list}");
                }
                if AUDIO_FIRST {
                    self.rebuild_engine();
                } else {
                    self.restart_audio();
                }
            }
            LoadWhy::Preset(name) => {
                self.status = if failed.is_empty() {
                    format!("Loaded preset '{name}'")
                } else {
                    format!("Loaded '{name}', could not load: {list}")
                };
                self.rebuild_engine();
            }
            LoadWhy::Slots(SlotWhy::Restore(redo)) => {
                self.status = match (failed.is_empty(), redo) {
                    (true, false) => "Undone (Ctrl+Y to redo)".into(),
                    (true, true) => "Redone".into(),
                    (false, false) => format!("Undone, could not load: {list}"),
                    (false, true) => format!("Redone, could not load: {list}"),
                };
                self.rebuild_engine();
            }
            LoadWhy::Slots(SlotWhy::Edit) => {
                if !failed.is_empty() {
                    self.status = format!("Could not load: {list}");
                }
                self.rebuild_engine();
            }
            LoadWhy::Slots(SlotWhy::Rack(name, mut errors)) => {
                errors.extend(failed);
                self.status = rack_status(&name, &errors);
                self.rebuild_engine();
            }
            // `ops::insert_loaded` told the outcome.
            LoadWhy::Insert(_) => self.rebuild_engine(),
        }
        if all_loaded && !self.status.starts_with(AUDIO_ERROR) {
            self.tell_waiting(true);
        }
        // Lost settings matter most, and the tiles show what did not load.
        if let Some(notice) = notice {
            self.status = notice;
        }
        self.checkpoint();
    }

    fn poll_scan(&mut self) {
        if !self.core.scan.as_ref().is_some_and(|h| h.is_finished()) {
            return;
        }
        let Some(h) = self.core.scan.take() else { return };
        self.scanning = false;
        // A panicked scan changes nothing (plugins-vst2-scan 2.9).
        if let Ok(list) = h.join() {
            // The first scan after a lost session must not hide the news of it.
            if self.core.notice.as_ref() != Some(&self.status) {
                self.status = list.status();
            }
            self.sess.plugins = list.entries;
            self.dirty = true;
        }
    }

    /// Target text for status lines ("(deleted)" when the strip is gone).
    fn target_name(&self, t: Target) -> String {
        let Some(c) = self.chans.iter().find(|c| c.s.id == t.strip()) else {
            return "(deleted)".to_string();
        };
        let dev = match t {
            Target::DevOn(_, i) => c.s.plugins.get(i as usize).map_or("", |p| p.name.as_str()),
            _ => "",
        };
        midi::target_text(t, &c.s.name, "", dev)
    }

    /// Names, once, a device whose invalid audio the engine had to remove.
    fn invalid_audio_tick(&mut self) {
        let found = self
            .chans
            .iter()
            .find_map(|c| device::newly_invalid(&c.live).map(|dev| (dev, &c.s.name)));
        if let Some((dev, strip)) = found {
            self.status = format!(
                "{dev} on {strip} put out invalid audio, which was removed. If it stays silent, switch it off and on."
            );
        }
    }

    /// MIDI messages for the UI: learning in Map Mode, else mappings applied to the model.
    fn midi_tick(&mut self) {
        self.midi.map_mode.store(self.map_mode, Ordering::Relaxed);
        let msgs = self.midi.take_ui();
        if msgs.is_empty() {
            return;
        }
        self.last_midi = Some(Instant::now());
        for [status, d1, d2] in msgs {
            if !midi::is_learnable(status, d2) {
                continue;
            }
            if self.map_mode {
                self.learn(status, d1);
            } else {
                self.apply_maps(status, d1, d2);
            }
        }
    }

    fn learn(&mut self, status: u8, d1: u8) {
        let msg = [status, d1];
        let Some(t) = self.armed else {
            self.status = midi::received_text(msg);
            return;
        };
        // A control has at most one message; other controls on the same message stay.
        self.sess.maps.retain(|m| m.target != t);
        self.sess.maps.push(Map {
            msg,
            target: t,
            min: 0.0,
            max: 1.0,
        });
        self.status = midi::mapped_text(msg, &self.target_name(t));
        self.dirty = true;
    }

    fn apply_maps(&mut self, status: u8, d1: u8, d2: u8) {
        let found: Vec<Map> = self
            .sess
            .maps
            .iter()
            .filter(|m| midi::matches(m, status, d1))
            .copied()
            .collect();
        let mut any = false;
        for m in &found {
            let Some(c) = self.chans.iter_mut().find(|c| c.s.id == m.target.strip()) else {
                continue;
            };
            match midi::apply_to_strip(&mut c.s, m, status, d2) {
                midi::Applied::Nothing => {}
                midi::Applied::Strip => any = true,
                midi::Applied::Device(i) => {
                    // A rack's enable reaches the engine through the sync.
                    if let (Some(Live::Dev(d)), Some(p)) = (c.live.get(i), c.s.plugins.get(i)) {
                        d.set_on(p.enabled);
                    }
                    any = true;
                }
            }
        }
        if any {
            self.core.history.midi_change = Some(Instant::now());
            self.touch();
        }
    }
}

#[cfg(not(test))]
fn default_session_path() -> std::path::PathBuf {
    crate::paths::session_file()
}

/// The autosave is due after two seconds, in a slow test too. Outside of [`isolated_home`] it
/// must not reach the session of whoever runs the tests.
#[cfg(test)]
fn default_session_path() -> std::path::PathBuf {
    if std::env::var_os("BUBBLETON_UI_TEST_HOME").is_some() {
        return crate::paths::session_file();
    }
    std::env::temp_dir().join(format!("bubbleton-unit-tests-{}.json", std::process::id()))
}

/// Run a file-writing test in a child so HOME and the global theme stay private to that test.
#[cfg(test)]
pub(super) fn isolated_home() -> Option<std::path::PathBuf> {
    if let Some(dir) = std::env::var_os("BUBBLETON_UI_TEST_HOME") {
        return Some(dir.into());
    }
    let thread = std::thread::current();
    let test = thread.name().unwrap();
    let dir = std::env::temp_dir().join(format!("bubbleton-{test}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test])
        .env("BUBBLETON_UI_TEST_HOME", &dir)
        .env("HOME", &dir)
        .env("XDG_CONFIG_HOME", dir.join("config"))
        .env("XDG_CACHE_HOME", dir.join("cache"))
        .status()
        .unwrap();
    let _ = std::fs::remove_dir_all(dir);
    assert!(status.success());
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Kind;

    #[test]
    fn only_a_new_install_gets_night() {
        if isolated_home().is_none() {
            return;
        }
        let theme = super::super::style::theme;
        // An older session that never picked a theme keeps the look it had.
        let mut sess = Session::default();
        assert!(!start_theme(&mut sess, true));
        assert_eq!((theme(), sess.theme.as_str()), (Theme::CLASSIC_DARK, ""));
        assert!(!crate::paths::theme_file().exists());
        // A new install gets Night, and still has it at the next start.
        assert!(start_theme(&mut sess, false));
        assert_eq!((theme(), sess.theme.as_str()), (Theme::NIGHT, "Night"));
        super::super::style::set_theme(Theme::DEFAULT);
        assert!(!start_theme(&mut sess, true));
        assert_eq!(theme(), Theme::NIGHT);
        // A saved theme always wins.
        persist::save_theme(&Theme::WARM_DARK).unwrap();
        assert!(!start_theme(&mut Session::default(), false));
        assert_eq!(theme(), Theme::WARM_DARK);
    }

    #[test]
    fn reopening_midi_cleans_the_ticked_names() {
        let mut app = App::blank(Session {
            midi_in: vec!["Pad\0junk".into(), "Keys".into(), "Pad".into()],
            ..Session::default()
        });
        app.reopen_midi();
        assert_eq!(app.sess.midi_in, ["Pad", "Keys"]);
        assert!(app.dirty);
        app.dirty = false;
        app.reopen_midi();
        assert!(!app.dirty);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn another_buffer_size_is_told_unless_none_was_chosen() {
        assert_eq!(
            buffer_note(128, 512).unwrap(),
            "Another program set the buffer to 512 samples. Your 128 samples return when it lets go."
        );
        assert_eq!(buffer_note(128, 128), None);
        assert_eq!(buffer_note(0, 512), None);
    }

    fn default_app() -> App {
        App::blank(Session::default())
    }

    #[test]
    fn save_rule() {
        let s = Duration::from_secs;
        assert!(!save_due(true, false, s(2) - Duration::from_nanos(1)));
        assert!(save_due(true, false, s(2)));
        assert!(save_due(true, false, s(2) + Duration::from_nanos(1)));
        assert!(!save_due(false, false, s(100)));
        assert!(!save_due(false, true, s(5)));
        assert!(save_due(false, true, Duration::from_millis(5001)));
        assert!(save_due(true, true, Duration::from_millis(2001)));
    }

    #[test]
    fn cfgs_default_session() {
        let app = default_app();
        let cfgs = app.build_cfgs();
        assert_eq!(cfgs.len(), 5);
        let kinds: Vec<Kind> = cfgs.iter().map(|c| c.kind).collect();
        assert_eq!(
            kinds,
            vec![Kind::Track, Kind::Track, Kind::Return, Kind::Return, Kind::Master]
        );
        assert_eq!(cfgs.iter().map(|c| c.id).collect::<Vec<_>>(), vec![1, 2, 3, 4, 5]);
        assert_eq!(cfgs[0].sends, vec![-70.0, -70.0]);
        assert!(cfgs[2].sends.is_empty());
        assert_eq!(cfgs[1].input, Input::Stereo(1));
        assert_eq!(cfgs[4].out, Out::Ext(Input::Stereo(0)));
        assert!(
            cfgs.iter()
                .all(|c| c.slots.is_empty() && c.in_ports == Ports::default())
        );
        assert!(std::sync::Arc::ptr_eq(&cfgs[0].meter, &app.chans[0].meter));
    }

    #[test]
    fn cfgs_reference_session() {
        let mut sess = Session::default();
        let mut midi = model::Strip::new(Kind::Track, "Synth", 2, 2);
        midi.id = 9;
        midi.midi = Some(0);
        midi.plugins
            .push(PluginDesc::builtin(model::BUILTIN_LIMITER, "Limiter"));
        sess.strips.insert(0, midi);
        let app = App::blank(sess.clone());
        let cfgs = app.build_cfgs();
        assert_eq!(cfgs.len(), app.chans.len());
        for (c, s) in cfgs.iter().zip(&app.chans) {
            assert_eq!(c.id, s.s.id);
            assert_eq!(c.kind, s.s.kind);
            assert_eq!(c.sends, s.s.sends);
            assert_eq!(c.slots.len(), s.s.plugins.len());
            // Nothing is loaded in a blank app: every slot is empty.
            assert!(c.slots.iter().all(|x| matches!(x, Slot::Empty)));
            assert_eq!(c.midi, if s.s.is_midi() { s.s.midi } else { None });
        }
        // The engine accepts the list, and a sync of the same list matches it.
        app.engine.rebuild(app.build_cfgs(), 48000.0, 128);
        assert!(app.engine.sync(&app.build_cfgs()));
    }

    #[test]
    fn cfg_slot_shapes_with_live_devices() {
        let mut app = default_app();
        let lim = PluginDesc::builtin(model::BUILTIN_LIMITER, "Limiter");
        let mut rack = PluginDesc::rack();
        if let Some(ch) = rack.chains.as_mut() {
            let mut off = PluginDesc::builtin(model::BUILTIN_UTILITY, "Utility");
            off.enabled = false;
            ch[0].plugins = vec![lim.clone(), off];
            ch[0].vol = -6.0;
            ch.push(model::ChainDesc::new("Chain 2"));
        }
        let missing = PluginDesc::builtin("builtin:nope", "Nope");
        app.chans[0].s.plugins = vec![lim.clone(), rack.clone(), missing.clone()];
        let mut errs = Vec::new();
        app.chans[0].live = device::load_chain(&app.chans[0].s.plugins, 48000.0, 128, &mut errs);
        let mut failed = Vec::new();
        record_failures(
            &app.chans[0].s.plugins,
            &app.chans[0].live,
            true,
            &mut app.missing_plugins,
            &mut failed,
        );
        assert_eq!(failed, vec!["Nope".to_string()]);
        let cfgs = app.build_cfgs();
        let s = &cfgs[0].slots;
        assert_eq!(s.len(), 3);
        assert!(matches!(s[0], Slot::Dev(_)));
        match &s[1] {
            Slot::Rack { enabled, chains } => {
                assert!(*enabled);
                assert_eq!(chains.len(), 2);
                assert_eq!(chains[0].devs.len(), 2);
                assert_eq!(chains[0].vol, -6.0);
                assert!(!chains[0].devs[1].is_on());
                assert!(chains[1].devs.is_empty());
            }
            _ => panic!("rack expected"),
        }
        assert!(matches!(s[2], Slot::Empty));
        // Device::enabled follows the description on every build.
        app.chans[0].s.plugins[0].enabled = false;
        let _ = app.build_cfgs();
        let Live::Dev(d) = &app.chans[0].live[0] else { panic!() };
        assert!(!d.is_on());
    }

    #[test]
    fn extra_devices() {
        let mut a = Strip::new(Kind::Track, "A", 0, 0);
        a.in_dev = "Mic".into();
        let mut b = Strip::new(Kind::Track, "B", 0, 0);
        b.in_dev = "Mic".into();
        b.out = Out::Ext(Input::Stereo(0));
        b.out_dev = "Phones".into();
        let mut c = Strip::new(Kind::Track, "C", 0, 0);
        c.in_dev = "Off".into();
        c.input = Input::None;
        let mut d = Strip::new(Kind::Track, "D", 0, 0);
        d.in_dev = "Keys".into();
        d.midi = Some(0);
        let mut e = Strip::new(Kind::Return, "E", 0, 0);
        e.out_dev = "Unused".into();
        let w = wanted_extra(&[&a, &b, &c, &d, &e], "", "");
        assert_eq!(w, vec![("Mic".to_string(), true), ("Phones".to_string(), false)]);
        assert!(wanted_extra(&[&a], "Mic", "").is_empty());

        // Only tracks read an input (audio-devices 2.7); any kind may output to a device.
        let mut f = Strip::new(Kind::Group, "F", 0, 0);
        f.input = Input::Mono(0);
        f.in_dev = "GroupIn".into();
        let mut g = Strip::new(Kind::Return, "G", 0, 0);
        g.input = Input::Stereo(0);
        g.in_dev = "ReturnIn".into();
        g.out = Out::Ext(Input::Stereo(1));
        g.out_dev = "ReturnOut".into();
        assert_eq!(wanted_extra(&[&f, &g], "", ""), vec![("ReturnOut".to_string(), false)]);

        // The main output is the device really opened (`Info::out_name`): when the saved one is
        // missing and the backend fell back, a strip naming the fallback uses the main ports,
        // and a strip naming the missing one asks for an extra group (which will not open).
        let mut h = Strip::new(Kind::Track, "H", 0, 0);
        h.out = Out::Ext(Input::Stereo(0));
        h.out_dev = "Fallback Sink".into();
        let mut i = h.clone();
        i.out_dev = "Saved Sink".into();
        assert_eq!(
            wanted_extra(&[&h, &i], "", "Fallback Sink"),
            vec![("Saved Sink".to_string(), false)]
        );
    }

    #[test]
    fn live_not_parallel_to_descs_is_not_used() {
        let mut app = default_app();
        let mut lim = PluginDesc::builtin(model::BUILTIN_LIMITER, "Limiter");
        lim.state = "abcd".into();
        app.chans[0].s.plugins = vec![lim.clone(), lim.clone()];
        let mut errs = Vec::new();
        app.chans[0].live = device::load_chain(&app.chans[0].s.plugins[..1], 48000.0, 128, &mut errs);
        let cfgs = app.build_cfgs();
        assert_eq!(cfgs[0].slots.len(), 2);
        assert!(cfgs[0].slots.iter().all(|s| matches!(s, Slot::Empty)));
        app.sync_plugin_states();
        assert!(app.chans[0].s.plugins.iter().all(|p| p.state == "abcd"));
        // Parallel again: used, and the state is the device's own.
        app.chans[0].s.plugins.truncate(1);
        assert!(matches!(app.build_cfgs()[0].slots[0], Slot::Dev(_)));
        app.sync_plugin_states();
        assert_ne!(app.chans[0].s.plugins[0].state, "abcd");
    }

    #[test]
    fn missing_plugins_keep_their_state_when_saved() {
        let mut app = default_app();
        let win = PluginDesc {
            uid: 0,
            path: r"C:\Program Files\Common Files\VST3\Pro-Q 3.vst3".into(),
            cid: "72C4DB717A4D459AB97E51745D84B39D".into(),
            name: "Pro-Q 3".into(),
            enabled: true,
            state: "0a0b".into(),
            chains: None,
            sidechain: None,
            folded: false,
        };
        let mut rack = PluginDesc::rack();
        if let Some(c) = rack.chains.as_mut() {
            c[0].plugins.push(win.clone());
        }
        app.chans[0].s.plugins = vec![win.clone(), rack.clone()];
        let mut errs = Vec::new();
        app.chans[0].live = device::load_chain(&app.chans[0].s.plugins, 48000.0, 128, &mut errs);
        assert!(matches!(app.chans[0].live[0], Live::Missing(_)));
        let mut failed = Vec::new();
        record_failures(
            &app.chans[0].s.plugins,
            &app.chans[0].live,
            true,
            &mut app.missing_plugins,
            &mut failed,
        );
        assert_eq!(failed, vec!["Pro-Q 3".to_string(), "Pro-Q 3".to_string()]);
        app.sync_plugin_states();
        assert_eq!(app.chans[0].s.plugins, vec![win, rack]);
        let cfgs = app.build_cfgs();
        assert!(matches!(cfgs[0].slots[0], Slot::Empty));
        match &cfgs[0].slots[1] {
            Slot::Rack { chains, .. } => assert!(chains[0].devs.is_empty()),
            _ => panic!("rack expected"),
        }
    }

    /// Runs the engine on two blocks of constant input 0.5 on channels 1/2 and returns the peak
    /// of the last block on output 1 (default session: track 1 reads 1/2, master writes 1/2).
    fn engine_out(app: &App) -> f32 {
        let one = vec![0.5f32; 64];
        let mut o1 = vec![0.0f32; 64];
        let mut o2 = vec![0.0f32; 64];
        for _ in 0..3 {
            let mut outs: Vec<&mut [f32]> = vec![&mut o1, &mut o2];
            app.engine
                .engine
                .lock()
                .process(&[one.as_slice(), one.as_slice()], &mut outs, 64, &[]);
        }
        o1.iter().fold(0.0f32, |m, x| m.max(x.abs()))
    }

    /// Ticks until `done` or about 2 s, as the window would.
    fn tick_until(app: &mut App, done: impl Fn(&App) -> bool) {
        for _ in 0..400 {
            app.tick();
            if done(app) {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("condition not reached");
    }

    /// MIDI from the audio side through the real mapping thread and `App::tick`: the engine
    /// and the model follow the same rules, and Map Mode learns instead of applying.
    #[test]
    fn midi_through_thread_engine_and_tick() {
        let mut app = default_app();
        // No session save while this test ticks (the save path is the user's).
        app.last_save = Instant::now() + Duration::from_secs(3600);
        // Engine strips that are fed by channels 1/2 only: track 2 reads 3/4, which do not exist.
        let ports = Ports { off: 0, n: 2 };
        app.chans[0].s.sends = vec![-70.0, -70.0];
        app.sess.maps = vec![Map {
            msg: [0xB0, 7],
            target: Target::Active(1),
            min: 0.0,
            max: 1.0,
        }];
        midi::spawn(app.midi.clone(), app.engine.clone());
        let mut cfgs = app.build_cfgs();
        for c in &mut cfgs {
            c.in_ports = ports;
            c.out_ports = ports;
        }
        app.engine.rebuild(cfgs, 48000.0, 64);
        // `tick` syncs with Ports::default() (no audio); give the engine its ports back after.
        let reports = |app: &App| {
            let mut cfgs = app.build_cfgs();
            for c in &mut cfgs {
                c.in_ports = ports;
                c.out_ports = ports;
            }
            assert!(app.engine.sync(&cfgs));
        };
        app.tick();
        reports(&app);
        assert!(engine_out(&app) > 0.4);

        // Mapped CC: kept from MIDI tracks; value 0 leaves a toggle alone; value > 0 toggles.
        assert!(!app.midi.from_audio([0xB0, 7, 0]));
        tick_until(&mut app, |a| a.last_midi.is_some());
        assert!(app.chans[0].s.active);
        assert!(app.midi.from_audio([0xB0, 8, 5]));
        app.midi.from_audio([0xB0, 7, 100]);
        tick_until(&mut app, |a| !a.chans[0].s.active);
        assert!(app.unsaved());
        reports(&app);
        assert_eq!(engine_out(&app), 0.0);
        app.midi.from_audio([0x90, 60, 0]);
        app.midi.from_audio([0xB0, 7, 1]);
        tick_until(&mut app, |a| a.chans[0].s.active);
        reports(&app);
        assert!(engine_out(&app) > 0.4);

        // Map Mode: the thread applies nothing, the UI learns; the armed control stays armed.
        app.map_mode = true;
        app.armed = Some(Target::Vol(1));
        app.tick();
        app.midi.from_audio([0xB0, 7, 100]);
        app.midi.from_audio([0xB1, 20, 0]);
        tick_until(&mut app, |a| a.sess.maps.len() == 2 && a.status.contains("CC 20"));
        assert!(app.chans[0].s.active, "no mapping applied in Map Mode");
        assert_eq!(
            app.sess.maps[1],
            Map {
                msg: [0xB1, 20],
                target: Target::Vol(1),
                min: 0.0,
                max: 1.0
            }
        );
        assert_eq!(app.status, "Mapped CC 20 ch2 to 1 Audio Volume");
        assert_eq!(app.armed, Some(Target::Vol(1)));
        // The shared copy follows the session list.
        assert_eq!(*app.midi.maps.read(), app.sess.maps);

        // Normal mode again: CC 20 ch2 at 0 silences the fader, in the engine and the model.
        app.map_mode = false;
        app.tick();
        app.midi.from_audio([0xB1, 20, 0]);
        tick_until(&mut app, |a| a.chans[0].s.vol == -70.0);
        reports(&app);
        assert_eq!(engine_out(&app), 0.0);

        // A program change is learned too, program 0 included. The same program on another
        // channel does nothing and still reaches the MIDI tracks.
        app.map_mode = true;
        app.tick();
        assert!(app.midi.from_audio([0xC1, 0, 0]));
        tick_until(&mut app, |a| a.status == "Mapped Program 0 ch2 to 1 Audio Volume");
        app.map_mode = false;
        app.tick();
        assert!(app.midi.from_audio([0xC0, 0, 0]));
        assert!(!app.midi.from_audio([0xC1, 0, 0]));
        tick_until(&mut app, |a| a.chans[0].s.vol == 0.0);
        reports(&app);
        assert!(engine_out(&app) > 0.4);

        // The strip is deleted: its maps are pruned by the next rebuild, later messages do nothing.
        app.chans.remove(0);
        app.touch_structure();
        app.tick();
        assert!(app.sess.maps.is_empty());
        assert!(app.midi.maps.read().is_empty());
        app.last_midi = None;
        (app.dirty, app.core.unsaved) = (false, false);
        let before = app.chans[0].s.clone();
        app.midi.from_audio([0xC1, 0, 0]);
        tick_until(&mut app, |a| a.last_midi.is_some());
        assert_eq!(app.chans[0].s, before);
        assert!(!app.unsaved());
    }

    #[test]
    fn a_test_app_never_saves_into_the_real_session() {
        let ours = default_app().session_path();
        if std::env::var_os("BUBBLETON_UI_TEST_HOME").is_some() {
            // The child of `isolated_home` has a home folder of its own.
            assert_eq!(ours, crate::paths::session_file());
            return;
        }
        assert_ne!(ours, crate::paths::session_file());
        isolated_home();
    }

    /// A blank app that saves into a fresh temp folder, never into the user's config.
    fn temp_app(tag: &str) -> (App, std::path::PathBuf) {
        let d = std::env::temp_dir().join(format!("bubbleton-app-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let mut app = default_app();
        app.core.session_path = Some(d.join("session.json"));
        app.last_save = Instant::now() + Duration::from_secs(3600);
        (app, d)
    }

    fn loaded_limiter(app: &mut App, strip: usize) -> DeviceRef {
        app.chans[strip].s.plugins = vec![PluginDesc::builtin(model::BUILTIN_LIMITER, "Limiter")];
        let mut errs = Vec::new();
        app.chans[strip].live = device::load_chain(&app.chans[strip].s.plugins, 48000.0, 128, &mut errs);
        let Live::Dev(d) = &app.chans[strip].live[0] else {
            panic!("limiter")
        };
        d.clone()
    }

    #[test]
    fn disabled_plugin_or_strip_round_trips_state_and_releases_the_engine_reference() {
        let mut app = default_app();
        let mut live = loaded_limiter(&mut app, 0);
        app.rebuild_engine();
        for (off, gain) in [(true, 6.5), (false, 13.0)] {
            live.imp.params()[0].set(gain);
            let state = model::hex_encode(&live.imp.state());
            let weak = std::sync::Arc::downgrade(&live);
            drop(live);
            app.chans[0].s.plugins[0].enabled = !off;
            app.chans[0].s.active = off;
            app.tick();
            // The first tick tells the engine, which could still have played the strip.
            app.tick();
            assert!(matches!(app.chans[0].live[0], Live::Unloaded));
            assert_eq!(app.chans[0].s.plugins[0].state, state);
            assert!(weak.upgrade().is_none());
            app.chans[0].s.plugins[0].enabled = true;
            app.chans[0].s.active = true;
            app.tick();
            let Live::Dev(dev) = &app.chans[0].live[0] else {
                panic!()
            };
            assert_eq!(dev.imp.params()[0].get(), gain);
            live = dev.clone();
        }
    }

    #[test]
    fn rack_and_chain_activation_control_live_slots() {
        let mut app = default_app();
        let mut rack = PluginDesc::rack();
        rack.chains.as_mut().unwrap()[0]
            .plugins
            .push(PluginDesc::builtin(model::BUILTIN_LIMITER, "Limiter"));
        let ch = &mut app.chans[0];
        ch.s.plugins.push(rack);
        ch.live = device::load_chain(&ch.s.plugins, 48000.0, 128, &mut Vec::new());
        for (rack_on, chain_on) in [(true, false), (false, true)] {
            let Live::Rack(live) = &app.chans[0].live[0] else {
                panic!()
            };
            let dev = live[0][0].as_ref().unwrap();
            dev.imp.params()[0].set(8.0);
            let state = model::hex_encode(&dev.imp.state());
            let rack = &mut app.chans[0].s.plugins[0];
            rack.enabled = rack_on;
            rack.chains.as_mut().unwrap()[0].active = chain_on;
            app.tick();
            assert!(matches!(&app.chans[0].live[0], Live::Rack(live) if live[0][0].is_none()));
            let rack = &mut app.chans[0].s.plugins[0];
            let chain = &mut rack.chains.as_mut().unwrap()[0];
            assert_eq!(chain.plugins[0].state, state);
            rack.enabled = true;
            chain.active = true;
            app.tick();
            let Live::Rack(live) = &app.chans[0].live[0] else {
                panic!()
            };
            assert_eq!(live[0][0].as_ref().unwrap().imp.params()[0].get(), 8.0);
        }
    }

    #[derive(Default)]
    struct Editor {
        open: std::sync::atomic::AtomicBool,
        sidechain: std::sync::atomic::AtomicBool,
    }

    impl device::Processor for Editor {
        fn prepare(&self, _: f64, _: usize) {}
        fn process(&self, _: &mut [f32], _: &mut [f32]) {}
        fn state(&self) -> Vec<u8> {
            Vec::new()
        }
        fn set_state(&self, _: &[u8]) {}
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn editor_open(&self) -> bool {
            self.open.load(Ordering::Relaxed)
        }
        fn set_sidechain_active(&self, active: bool) {
            self.sidechain.store(active, Ordering::Relaxed);
        }
    }

    #[test]
    fn editor_delays_unload_and_deleted_sources_deactivate_buses() {
        let mut app = default_app();
        let id = app.chans[1].s.id;
        let mut desc = PluginDesc::builtin(model::BUILTIN_UTILITY, "Editor");
        desc.sidechain = Some(id);
        desc.state = "abcd".into();
        let mut dev = device::load(&desc, 48000.0, 128).unwrap();
        std::sync::Arc::get_mut(&mut dev).unwrap().imp = Box::<Editor>::default();
        let editor = dev.imp.as_any().downcast_ref::<Editor>().unwrap();
        editor.open.store(true, Ordering::Relaxed);
        desc.enabled = false;
        let mut rack = PluginDesc::rack();
        let mut input = desc.clone();
        input.sidechain = Some(0);
        rack.chains.as_mut().unwrap()[0].plugins = vec![desc.clone(), input];
        app.chans[0].s.plugins = vec![desc, rack];
        app.chans[0].live = vec![Live::Dev(dev.clone()), Live::Rack(vec![vec![None, None]])];
        app.tick();
        assert!(editor.sidechain.load(Ordering::Relaxed));
        assert!(matches!(app.chans[0].live[0], Live::Dev(_)));
        app.chans.remove(1);
        app.sync_sidechains();
        assert!(app.need_rebuild && app.dirty);
        assert!(!editor.sidechain.load(Ordering::Relaxed));
        assert_eq!(app.chans[0].s.plugins[0].sidechain, None);
        let chain = &app.chans[0].s.plugins[1].chains.as_ref().unwrap()[0];
        assert_eq!(chain.plugins[0].sidechain, None);
        assert_eq!(chain.plugins[1].sidechain, Some(0));
        editor.open.store(false, Ordering::Relaxed);
        app.tick();
        assert!(matches!(app.chans[0].live[0], Live::Unloaded));
        assert_eq!(app.chans[0].s.plugins[0].state, "abcd");
    }

    #[test]
    fn loader_finishes_without_a_window_and_does_not_retry_missing_plugins() {
        let mut app = default_app();
        let mut off = PluginDesc::builtin("builtin:off", "Off");
        off.enabled = false;
        let mut rack = PluginDesc::rack();
        rack.chains.as_mut().unwrap()[0].plugins = vec![off.clone(), PluginDesc::builtin("builtin:inner", "Inner")];
        app.chans[0].s.plugins = vec![
            off,
            rack,
            PluginDesc::builtin("builtin:outer", "Outer"),
            PluginDesc::builtin(model::BUILTIN_LIMITER, "On"),
        ];
        app.chans[1].s.active = false;
        app.chans[1]
            .s
            .plugins
            .push(PluginDesc::builtin("builtin:inactive", "Inactive"));
        app.request_load(LoadWhy::Preset("Hidden".into()));
        tick_until(&mut app, |a| !a.loading);
        assert!(app.core.ctx.is_none());
        assert_eq!(app.status, "Loaded 'Hidden', could not load: Inner, Outer");
        assert_eq!(
            app.missing_plugins,
            HashSet::from(["builtin:inner".into(), "builtin:outer".into()])
        );
        assert!(matches!(app.chans[0].live[0], Live::Unloaded));
        assert!(matches!(app.chans[0].live[2], Live::Missing(_)));
        assert!(matches!(app.chans[0].live[3], Live::Dev(_)));
        assert!(matches!(app.chans[1].live[0], Live::Unloaded));
        app.chans[0].s.plugins[0].enabled = true;
        app.tick();
        assert_eq!(app.status, "Could not load: Off");
        assert!(app.missing_plugins.contains("builtin:off"));
        app.status.clear();
        app.tick();
        assert!(app.status.is_empty());
    }

    #[test]
    fn load_rack_selects_and_reports_only_active_missing_devices() {
        let (mut app, dir) = temp_app("rack");
        let path = dir.join("Voice.bubbletonrack");
        let mut desc = PluginDesc::builtin(model::BUILTIN_LIMITER, "Limiter");
        let write = |d: &PluginDesc| std::fs::write(&path, serde_json::to_vec(d).unwrap()).unwrap();
        app.load_rack(0, &path);
        assert!(app.status.starts_with("Could not load rack: "));
        assert_eq!(app.status.matches("Could not load rack: ").count(), 1);
        write(&desc);
        app.load_rack(0, &path);
        assert_eq!(app.status, "Not a Bubbleton rack");
        assert!(app.chans[0].s.plugins.is_empty());
        let mut rack = PluginDesc::rack();
        desc.sidechain = Some(2);
        let mut disabled = PluginDesc::builtin("builtin:off", "Off");
        disabled.enabled = false;
        rack.chains.as_mut().unwrap()[0].plugins = vec![desc, disabled];
        write(&rack);
        app.load_rack(100, &path);
        assert_eq!(app.status, "Not a Bubbleton rack");
        super::super::ops::exec(&mut app, super::super::Cmd::LoadRack(0, path.clone()));
        assert_eq!(app.status, "Loaded rack 'Voice'");
        assert_eq!(
            app.devsel,
            Some(DevLoc {
                strip: 0,
                dev: 0,
                chain: None
            })
        );
        assert!(app.need_rebuild && app.dirty);
        let Live::Rack(live) = &app.chans[0].live[0] else {
            panic!()
        };
        assert!(live[0][0].is_some() && live[0][1].is_none());
        assert!(app.missing_plugins.is_empty());
        assert_eq!(
            app.chans[0].s.plugins[0].chains.as_ref().unwrap()[0].plugins[0].sidechain,
            None
        );
        rack.chains.as_mut().unwrap()[0].plugins[1].enabled = true;
        write(&rack);
        app.load_rack(0, &path);
        assert_eq!(
            app.status,
            "Loaded rack 'Voice'. Not installed on this PC: Off: Could not load builtin:off"
        );
        assert!(app.missing_plugins.contains("builtin:off"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn startup_filters_release_notes_only_for_existing_sessions() {
        for (exists, seen) in [(false, ""), (true, "0.1.0"), (true, "999.0"), (true, "invalid")] {
            let mut app = default_app();
            app.sess.seen_version = seen.into();
            app.init_whats_new(exists);
            let expected = if exists {
                super::super::dialogs::entries_since(seen)
            } else {
                Vec::new()
            };
            assert_eq!(app.dialog_ui.whats_new_items, expected);
            assert_eq!(app.whats_new, !expected.is_empty());
            assert_eq!(app.sess.seen_version, model::VERSION);
        }
    }

    /// After `shutdown` nothing but the test holds a device, although the
    /// mapping thread still holds the engine.
    #[test]
    fn shutdown_releases_every_device() {
        let (mut app, dir) = temp_app("shutdown");
        let d = loaded_limiter(&mut app, 0);
        midi::spawn(app.midi.clone(), app.engine.clone());
        app.rebuild_engine();
        assert!(std::sync::Arc::strong_count(&d) > 2);
        app.shutdown();
        assert_eq!(std::sync::Arc::strong_count(&d), 1);
        let (s, _) = persist::load_session_from(&dir.join("session.json"));
        assert_eq!(s.strips[0].plugins[0].state, model::hex_encode(&d.imp.state()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A plugin that never answers its state call (stands for one stuck on the plugin thread).
    #[cfg(target_os = "linux")]
    struct Stuck;
    #[cfg(target_os = "linux")]
    impl device::Processor for Stuck {
        fn prepare(&self, _: f64, _: usize) {}
        fn process(&self, _: &mut [f32], _: &mut [f32]) {}
        fn state(&self) -> Vec<u8> {
            std::thread::sleep(Duration::from_secs(60));
            vec![1]
        }
        fn set_state(&self, _: &[u8]) {}
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// Quit with a plugin that never answers: shutdown still ends (within the state limit
    /// plus a little), the session is written with every other state, and the stuck plugin
    /// keeps the state it had in the file.
    #[test]
    #[cfg(target_os = "linux")]
    fn shutdown_with_a_stuck_plugin_saves_and_ends() {
        let (mut app, dir) = temp_app("stuck");
        let d = loaded_limiter(&mut app, 0);
        let mut p = PluginDesc::builtin(model::BUILTIN_UTILITY, "Stuck");
        p.state = "0a0b".into();
        app.chans[1].s.plugins = vec![p];
        app.chans[1].live = vec![Live::Dev(std::sync::Arc::new(device::Device {
            path: String::new(),
            cid: String::new(),
            name: "Stuck".into(),
            kind: device::DevKind::Vst3,
            enabled: std::sync::atomic::AtomicBool::new(true),
            busy_ns: Default::default(),
            invalid: Default::default(),
            imp: Box::new(Stuck),
        }))];
        app.chans[2].s.vol = -7.0;
        app.rebuild_engine();
        let t0 = Instant::now();
        app.shutdown();
        let took = t0.elapsed();
        assert!(
            took >= EXIT_STATE_WAIT && took < EXIT_STATE_WAIT + Duration::from_secs(2),
            "{took:?}"
        );
        let (s, _) = persist::load_session_from(&dir.join("session.json"));
        assert_eq!(s.strips[0].plugins[0].state, model::hex_encode(&d.imp.state()));
        assert_eq!(s.strips[1].plugins[0].state, "0a0b");
        assert_eq!(s.strips[2].vol, -7.0);
        assert!(app.chans.iter().all(|c| c.live.is_empty()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An autosave (not forced, no plugin edit) still writes the current
    /// state of built-in devices.
    #[test]
    fn autosave_writes_builtin_states() {
        let (mut app, dir) = temp_app("builtin");
        let d = loaded_limiter(&mut app, 0);
        assert!(!d.imp.state().is_empty());
        assert_eq!(app.chans[0].s.plugins[0].state, "");
        app.save_session(false);
        assert_eq!(app.chans[0].s.plugins[0].state, model::hex_encode(&d.imp.state()));
        let (s, _) = persist::load_session_from(&dir.join("session.json"));
        assert_eq!(s.strips[0].plugins[0].state, model::hex_encode(&d.imp.state()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Lets the autosave end, and the tick see it.
    fn finish_autosave(app: &mut App) {
        assert!(app.core.autosave.is_some(), "no autosave was started");
        while !app.core.autosave.as_ref().unwrap().writer.is_finished() {
            std::thread::sleep(Duration::from_millis(1));
        }
        app.poll_autosave();
        assert!(app.core.autosave.is_none());
    }

    /// An autosave of the mixer as it is now, on a disk that answers once `write` gets a word.
    fn held_autosave(app: &mut App) -> std::sync::mpsc::Sender<()> {
        let (write, wait) = std::sync::mpsc::channel();
        let (path, mut sess) = (app.session_path(), app.sess.clone());
        sess.strips = app.chans.iter().map(|c| c.s.clone()).collect();
        let writer = std::thread::spawn(move || {
            wait.recv().expect("the disk answers");
            persist::save_session_to(&path, &sess)
        });
        app.core.autosave = Some(Autosave {
            writer,
            started: Instant::now(),
            slow: false,
        });
        write
    }

    fn ago(s: u64) -> Instant {
        Instant::now().checked_sub(Duration::from_secs(s)).unwrap()
    }

    /// The window goes on while the disk holds an autosave. Here the disk is a pipe: opening
    /// its writing end waits for a reader.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_tick_does_not_wait_for_the_disk() {
        use std::os::unix::ffi::OsStrExt;
        use std::sync::{Arc, atomic::AtomicBool};
        let (mut app, dir) = temp_app("held-disk");
        let tmp = dir.join("session.tmp");
        let name = std::ffi::CString::new(tmp.as_os_str().as_bytes()).unwrap();
        // SAFETY: `name` is a NUL-terminated path that outlives the call.
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
        // The disk answers when told, or after a while, so that a tick that waits for it ends.
        let answered = Arc::new(AtomicBool::new(false));
        let (answer, wait) = std::sync::mpsc::channel::<()>();
        let disk = std::thread::spawn({
            let answered = answered.clone();
            move || {
                let _ = wait.recv_timeout(Duration::from_secs(10));
                answered.store(true, Ordering::SeqCst);
                std::fs::read(tmp).map(|b| b.len())
            }
        });
        app.touch();
        app.last_save = ago(3);
        app.tick();
        for i in 0..20 {
            app.chans[0].s.vol = -(i as f32);
            app.touch();
            app.last_save = ago(3);
            app.tick();
        }
        assert!(!answered.load(Ordering::SeqCst), "a tick waited for the disk");
        assert!(app.core.autosave.is_some() && app.unsaved());
        assert!(!dir.join("session.json").exists());
        answer.send(()).unwrap();
        // A pipe cannot be flushed to a disk, so this save fails, and the next one works.
        finish_autosave(&mut app);
        assert!(disk.join().unwrap().unwrap() > 0);
        assert!(app.status.starts_with("Could not save the session"), "{}", app.status);
        app.last_save = ago(11);
        app.tick();
        finish_autosave(&mut app);
        assert!(!app.unsaved() && app.status.is_empty());
        let (s, _) = persist::load_session_from(&dir.join("session.json"));
        assert_eq!(s.strips[0].vol, -19.0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// While an autosave is written no other starts, and quitting waits for it: the file ends
    /// with the newest session, never with that of the autosave.
    #[test]
    fn quitting_during_an_autosave_leaves_the_newest_session() {
        let (mut app, dir) = temp_app("quit-autosave");
        app.chans[0].s.name = "Old".into();
        let write = held_autosave(&mut app);
        let first = app.core.autosave.as_ref().unwrap().writer.thread().id();
        app.chans[0].s.name = "New".into();
        app.touch();
        app.last_save = ago(3);
        app.tick();
        assert_eq!(app.core.autosave.as_ref().unwrap().writer.thread().id(), first);
        let file = dir.join("session.json");
        let disk = std::thread::spawn({
            let file = file.clone();
            move || {
                std::thread::sleep(Duration::from_millis(100));
                let early = file.exists();
                write.send(()).unwrap();
                early
            }
        });
        app.shutdown();
        assert!(!disk.join().unwrap(), "written while the autosave held the file");
        assert!(app.core.autosave.is_none() && !app.unsaved());
        assert_eq!(persist::load_session_from(&file).0.strips[0].name, "New");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Edits made while an autosave is written are not in it: they wait for the next one.
    #[test]
    fn an_edit_during_an_autosave_is_saved_next() {
        let (mut app, dir) = temp_app("edit-autosave");
        let saved = || persist::load_session_from(&dir.join("session.json")).0;
        app.chans[0].s.name = "Old".into();
        app.touch();
        app.last_save = ago(3);
        app.tick();
        assert!(!app.unsaved());
        app.chans[0].s.name = "New".into();
        app.touch();
        finish_autosave(&mut app);
        assert_eq!(saved().strips[0].name, "Old");
        assert!(app.unsaved());
        app.last_save = ago(3);
        app.tick();
        finish_autosave(&mut app);
        assert_eq!(saved().strips[0].name, "New");
        assert!(!app.unsaved());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A writer that dies costs nothing: the tick that finds it saves by itself.
    #[test]
    fn a_dead_writer_is_replaced_by_the_tick() {
        let (mut app, dir) = temp_app("dead-writer");
        app.chans[0].s.name = "Kept".into();
        app.core.autosave = Some(Autosave {
            writer: std::thread::spawn(|| panic!("writer panic (expected by this test)")),
            started: Instant::now(),
            slow: false,
        });
        finish_autosave(&mut app);
        let (s, _) = persist::load_session_from(&dir.join("session.json"));
        assert_eq!(s.strips[0].name, "Kept");
        assert_eq!(app.status, "");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_slow_save_is_told_until_it_ends() {
        let (mut app, dir) = temp_app("slow-save");
        let write = held_autosave(&mut app);
        app.tick();
        assert_eq!(app.status, "");
        assert!(app.save_waits(), "the window rests during a save");
        app.core.autosave.as_mut().unwrap().started = ago(11);
        app.tick();
        assert!(!app.save_waits(), "a hung disk keeps the window drawing");
        assert_eq!(app.status, "The session is not saved yet: the disk is taking long.");
        // Once, and not over what the status says meanwhile.
        app.status = "Other".into();
        app.tick();
        assert_eq!(app.status, "Other");
        app.status = app.core.save_error.clone().unwrap();
        write.send(()).unwrap();
        finish_autosave(&mut app);
        assert_eq!(app.status, "");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A device whose state is a number the test sets.
    struct Counted(std::sync::Arc<std::sync::atomic::AtomicU64>);
    impl device::Processor for Counted {
        fn prepare(&self, _: f64, _: usize) {}
        fn process(&self, _: &mut [f32], _: &mut [f32]) {}
        fn state(&self) -> Vec<u8> {
            self.0.load(Ordering::SeqCst).to_be_bytes().to_vec()
        }
        fn set_state(&self, _: &[u8]) {}
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// Puts a [`Counted`] device of this kind alone on a strip.
    fn counted(app: &mut App, strip: usize, kind: device::DevKind) -> std::sync::Arc<std::sync::atomic::AtomicU64> {
        let n = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        app.chans[strip].s.plugins = vec![PluginDesc::builtin("test:counted", "Counted")];
        app.chans[strip].live = vec![Live::Dev(std::sync::Arc::new(device::Device {
            path: String::new(),
            cid: String::new(),
            name: "Counted".into(),
            kind,
            enabled: std::sync::atomic::AtomicBool::new(true),
            busy_ns: Default::default(),
            invalid: Default::default(),
            imp: Box::new(Counted(n.clone())),
        }))];
        n
    }

    /// Lets time pass until every edit is on the disk.
    fn settle(app: &mut App) {
        for _ in 0..2000 {
            late_tick(app);
            app.end_autosave();
            if !app.reading_states() && !app.unsaved() && !plugin_edited() {
                return;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("never saved: {}", app.status);
    }

    /// A plugin as [`crate::plugin::isolated`] shows it to the mixer: a hung one gives its last
    /// known state, and still has its edit to tell. While `held`, its answer is on the way.
    #[cfg(target_os = "linux")]
    #[derive(Default)]
    struct Remote {
        value: std::sync::atomic::AtomicU64,
        known: std::sync::atomic::AtomicU64,
        edited: std::sync::atomic::AtomicBool,
        hung: std::sync::atomic::AtomicBool,
        held: std::sync::atomic::AtomicBool,
        reads: std::sync::atomic::AtomicU32,
        /// Held during a read.
        busy: parking_lot::Mutex<()>,
        slow_us: u64,
    }

    #[cfg(target_os = "linux")]
    impl Remote {
        fn edit(&self, n: u64) {
            self.value.store(n, Ordering::SeqCst);
            self.edited.store(true, Ordering::SeqCst);
            if !self.hung.load(Ordering::SeqCst) {
                mark_plugin_edited();
            }
        }
        fn answers_again(&self) {
            self.hung.store(false, Ordering::SeqCst);
            if self.edited.load(Ordering::SeqCst) {
                mark_plugin_edited();
            }
        }
        /// What a full read gives.
        fn full(&self) -> String {
            let from = if self.hung.load(Ordering::SeqCst) {
                &self.known
            } else {
                &self.value
            };
            model::hex_encode(&from.load(Ordering::SeqCst).to_be_bytes())
        }
    }

    #[cfg(target_os = "linux")]
    struct RemoteRef(std::sync::Arc<Remote>);
    #[cfg(target_os = "linux")]
    impl device::Processor for RemoteRef {
        fn prepare(&self, _: f64, _: usize) {}
        fn process(&self, _: &mut [f32], _: &mut [f32]) {}
        fn state(&self) -> Vec<u8> {
            let r = &self.0;
            let _busy = r.busy.lock();
            if !r.hung.load(Ordering::SeqCst) {
                r.edited.store(false, Ordering::SeqCst);
                let value = r.value.load(Ordering::SeqCst);
                // Counted once the value is taken: a test may change it from then on.
                r.reads.fetch_add(1, Ordering::SeqCst);
                if r.slow_us > 0 {
                    std::thread::sleep(Duration::from_micros(r.slow_us));
                }
                r.known.store(value, Ordering::SeqCst);
                let end = Instant::now() + Duration::from_secs(20);
                while r.held.load(Ordering::SeqCst) && Instant::now() < end {
                    std::thread::sleep(Duration::from_millis(1));
                }
                return value.to_be_bytes().to_vec();
            }
            r.reads.fetch_add(1, Ordering::SeqCst);
            r.known.load(Ordering::SeqCst).to_be_bytes().to_vec()
        }
        fn edited(&self) -> bool {
            self.0.edited.load(Ordering::SeqCst) && !self.0.hung.load(Ordering::SeqCst)
        }
        fn set_state(&self, _: &[u8]) {}
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// Puts a [`Remote`] plugin alone on a strip.
    #[cfg(target_os = "linux")]
    fn remote(app: &mut App, strip: usize, slow_us: u64) -> std::sync::Arc<Remote> {
        counted(app, strip, device::DevKind::Clap);
        let r = std::sync::Arc::new(Remote {
            slow_us,
            ..Default::default()
        });
        let Live::Dev(dev) = &mut app.chans[strip].live[0] else {
            unreachable!()
        };
        std::sync::Arc::get_mut(dev).unwrap().imp = Box::new(RemoteRef(r.clone()));
        r
    }

    /// A tick with every wait of the autosave over.
    fn late_tick(app: &mut App) {
        app.last_save = ago(11);
        #[cfg(target_os = "linux")]
        {
            app.core.last_read = Some(ago(3));
        }
        app.tick();
    }

    #[cfg(target_os = "linux")]
    fn finish_reading(app: &mut App) {
        let r = app.core.reading.as_ref().expect("no reading was started");
        while !r.reader.is_finished() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// While a plugin takes its time to answer, ticks go on, other edits are saved without it,
    /// at once if the plugin has none of its own to tell, what is edited meanwhile is saved next,
    /// and a device removed meanwhile is no trouble.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_tick_does_not_wait_for_a_plugin() {
        if isolated_home().is_none() {
            return;
        }
        let (mut app, dir) = temp_app("held-plugin");
        let saved = |strip: usize| {
            let s = persist::load_session_from(&dir.join("session.json")).0;
            s.strips[strip].plugins[0].state.clone()
        };
        let plugins: Vec<_> = (0..3).map(|i| remote(&mut app, i, 0)).collect();
        app.touch();
        settle(&mut app);
        let reads = |i: usize| plugins[i].reads.load(Ordering::SeqCst);
        let before = [reads(0), reads(1), reads(2)];
        plugins[1].held.store(true, Ordering::SeqCst);
        plugins[1].edit(1);
        late_tick(&mut app);
        while reads(1) == before[1] {
            std::thread::yield_now();
        }
        // Read already, so this belongs to the next reading.
        plugins[1].edit(2);
        app.chans[0].s.name = "Mixer".into();
        app.touch();
        late_tick(&mut app);
        assert!(app.core.autosave.is_none(), "a save waits a moment for the plugin");
        app.core.reading.as_mut().unwrap().started = ago(2);
        late_tick(&mut app);
        finish_autosave(&mut app);
        let s = persist::load_session_from(&dir.join("session.json")).0;
        assert_eq!(s.strips[0].name, "Mixer");
        assert!(plugins[1].held.load(Ordering::SeqCst) && app.core.reading.is_some());

        plugins[1].held.store(false, Ordering::SeqCst);
        finish_reading(&mut app);
        app.poll_states();
        assert_eq!(app.chans[1].s.plugins[0].state, "0000000000000001");
        assert!(app.unsaved() && plugin_edited());
        settle(&mut app);
        assert_eq!(saved(1), "0000000000000002");

        // Another one holds up the reading: the edited plugin was asked before it.
        plugins[0].held.store(true, Ordering::SeqCst);
        plugins[1].edit(3);
        late_tick(&mut app);
        while app.core.reading.as_ref().is_some_and(|r| r.edited > 0) {
            std::thread::sleep(Duration::from_millis(1));
            late_tick(&mut app);
        }
        app.end_autosave();
        assert_eq!(saved(1), "0000000000000003");
        assert!(plugins[0].held.load(Ordering::SeqCst) && app.core.reading.is_some());
        plugins[0].held.store(false, Ordering::SeqCst);
        settle(&mut app);
        let before = [reads(0), reads(1), reads(2)];

        // Removed while it is read.
        plugins[2].held.store(true, Ordering::SeqCst);
        plugins[2].edit(4);
        late_tick(&mut app);
        while reads(2) == before[2] {
            std::thread::yield_now();
        }
        app.chans[2].s.plugins.clear();
        app.chans[2].live.clear();
        app.touch_structure();
        plugins[2].held.store(false, Ordering::SeqCst);
        settle(&mut app);
        let s = persist::load_session_from(&dir.join("session.json")).0;
        assert!(s.strips[2].plugins.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A state read on the UI thread is not replaced by an older one still on its way.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_newer_state_is_not_replaced_by_the_one_on_its_way() {
        if isolated_home().is_none() {
            return;
        }
        for shut in [false, true] {
            let (mut app, dir) = temp_app("newer-state");
            let plugin = remote(&mut app, 0, 0);
            plugin.edit(1);
            late_tick(&mut app);
            finish_reading(&mut app);
            // Without a word from the plugin.
            plugin.value.store(2, Ordering::SeqCst);
            if shut {
                app.shutdown();
            } else {
                app.sync_states_of(0, 0..1);
                app.poll_states();
                assert_eq!(app.chans[0].s.plugins[0].state, plugin.full());
                assert!(app.unsaved());
                settle(&mut app);
            }
            let s = persist::load_session_from(&dir.join("session.json")).0;
            assert_eq!(s.strips[0].plugins[0].state, plugin.full());
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Undo brings back the state a plugin had when it was deleted, also when that can only be
    /// read after the one an autosave has asked for.
    #[cfg(target_os = "linux")]
    #[test]
    fn undo_waits_for_a_plugin_that_an_autosave_is_reading() {
        if isolated_home().is_none() {
            return;
        }
        let (mut app, dir) = temp_app("undo-reading");
        let plugin = remote(&mut app, 0, 750_000);
        app.checkpoint();
        plugin.edit(1);
        late_tick(&mut app);
        while plugin.reads.load(Ordering::SeqCst) == 0 {
            std::thread::yield_now();
        }
        plugin.edit(2);
        app.chans[0].s.plugins.clear();
        app.chans[0].live.clear();
        app.touch_structure();
        app.checkpoint();
        app.undo_redo(false);
        assert_eq!(app.chans[0].s.plugins[0].state, plugin.full());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Settings changed without a word are saved with the next edit of any plugin, or with any
    /// save after five minutes.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_plugin_that_tells_of_no_edit_is_saved_now_and_then() {
        if isolated_home().is_none() {
            return;
        }
        let (mut app, dir) = temp_app("silent");
        let saved = || {
            persist::load_session_from(&dir.join("session.json")).0.strips[0].plugins[0]
                .state
                .clone()
        };
        let plugin = remote(&mut app, 0, 0);
        mark_plugin_edited();
        settle(&mut app);
        plugin.value.store(7, Ordering::SeqCst);
        app.touch();
        settle(&mut app);
        assert_eq!(saved(), "0000000000000000");
        app.core.last_read = Some(ago(301));
        app.last_save = ago(11);
        app.tick();
        assert!(app.core.reading.is_none(), "nothing is due");
        app.touch();
        app.tick();
        assert!(app.core.reading.is_some());
        settle(&mut app);
        assert_eq!(saved(), plugin.full());
        plugin.value.store(9, Ordering::SeqCst);
        remote(&mut app, 1, 0).edit(1);
        settle(&mut app);
        assert_eq!(saved(), plugin.full());
        // The last state of a plugin that is unloaded, too.
        plugin.value.store(8, Ordering::SeqCst);
        app.chans[0].s.plugins[0].enabled = false;
        settle(&mut app);
        assert!(matches!(app.chans[0].live[0], Live::Unloaded));
        assert_eq!(saved(), plugin.full());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Any order of edits, told or not, hung plugins, copies, removals, undos and ticks: copies and
    /// undo hold what a full read gives at that moment, and so does the file in the end.
    #[cfg(target_os = "linux")]
    #[test]
    fn plugin_states_are_those_of_a_full_read() {
        if isolated_home().is_none() {
            return;
        }
        let one = std::env::var("SAVE_TEST_SEED").ok().and_then(|s| s.parse().ok());
        let rounds = std::env::var("SAVE_TEST_ROUNDS").map_or(60, |s| s.parse().unwrap());
        for seed in one.map_or(0..rounds, |s: u32| s..s + 1) {
            clear_plugin_edited();
            let (mut app, dir) = temp_app("full-read");
            let mut rng = seed.wrapping_mul(0x9e37_79b9) ^ 0x5bd1_e995;
            let mut below = move |n: u32| {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                (rng >> 16) % n
            };
            // `None` once removed.
            let mut plugins: Vec<_> = (0..4)
                .map(|i| Some(remote(&mut app, i, [0, 300, 2000][below(3) as usize])))
                .collect();
            app.sync_plugin_states();
            let mut silent = false;
            for n in 1..=below(80) as u64 {
                let i = below(4) as usize;
                let Some(p) = plugins[i].clone() else { continue };
                match below(16) {
                    0..=3 if p.hung.load(Ordering::SeqCst) => p.answers_again(),
                    0..=3 => p.edit(n),
                    4 if !p.hung.load(Ordering::SeqCst) => {
                        p.value.store(n, Ordering::SeqCst);
                        silent = true;
                    }
                    5 => {
                        let _between_reads = p.busy.lock();
                        p.hung.store(true, Ordering::SeqCst);
                    }
                    6 => {
                        app.sync_states_of(i, 0..1);
                        assert_eq!(app.chans[i].s.plugins[0].state, p.full(), "seed {seed}: copy");
                    }
                    7 => {
                        app.sync_plugin_states();
                        for (c, p) in app.chans.iter().zip(&plugins) {
                            if let Some(p) = p {
                                assert_eq!(c.s.plugins[0].state, p.full(), "seed {seed}: preset");
                            }
                        }
                        silent &= plugins.iter().flatten().any(|p| p.hung.load(Ordering::SeqCst));
                    }
                    8 => {
                        app.checkpoint();
                        let had = p.full();
                        app.chans[i].s.plugins.clear();
                        app.chans[i].live.clear();
                        app.touch_structure();
                        app.checkpoint();
                        app.undo_redo(false);
                        assert_eq!(app.chans[i].s.plugins[0].state, had, "seed {seed}: undo");
                        tick_until(&mut app, |a| !a.loading);
                        // It cannot be loaded again, and keeps its state from here on.
                        plugins[i] = None;
                    }
                    9 => {
                        app.touch();
                    }
                    10 => std::thread::sleep(Duration::from_micros(below(3000).into())),
                    _ => late_tick(&mut app),
                }
            }
            for p in plugins.iter().flatten().filter(|_| below(2) == 0) {
                p.answers_again();
            }
            let want: Vec<_> = plugins.iter().map(|p| p.as_ref().map(|p| p.full())).collect();
            if below(2) == 0 {
                if silent {
                    mark_plugin_edited();
                }
                app.touch();
                settle(&mut app);
            } else {
                app.shutdown();
            }
            let s = persist::load_session_from(&dir.join("session.json")).0;
            for (i, want) in want.iter().enumerate() {
                let state = &s.strips[i].plugins[0].state;
                match want {
                    Some(want) => assert_eq!(state, want, "seed {seed}: strip {i}"),
                    None => assert_eq!(state, &app.chans[i].s.plugins[0].state, "seed {seed}"),
                }
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Any order of edits, ticks, bad disks, panics and quits. The file always parses, never goes
    /// back to an older setting, and holds every edit once the mixer has settled or has been
    /// quit. The mixer's own settings in it are those of one moment; a plugin's state is read
    /// beside the UI thread and may be older. In a process of its own, since the edit marks
    /// belong to all plugins.
    #[test]
    fn no_order_of_events_loses_the_session() {
        use persist::fault::{self, Fault};
        if isolated_home().is_none() {
            return;
        }
        // SAVE_TEST_SEED=n runs that one alone.
        let one = std::env::var("SAVE_TEST_SEED").ok().and_then(|s| s.parse().ok());
        let rounds = std::env::var("SAVE_TEST_ROUNDS").map_or(60, |s| s.parse().unwrap());
        for seed in one.map_or(0..rounds, |s: u32| s..s + 1) {
            clear_plugin_edited();
            let (mut app, dir) = temp_app("any-order");
            let path = dir.join("session.json");
            let builtin = counted(&mut app, 0, device::DevKind::Limiter);
            let plugin = counted(&mut app, 1, device::DevKind::Vst3);
            let mut rng = seed.wrapping_mul(0x9e37_79b9) ^ 0x5bd1_e995;
            let mut below = move |n: u32| {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                (rng >> 16) % n
            };
            // Every state the mixer has had: strip name, built-in, plugin.
            let mut had = vec![[0u64; 3]];
            app.chans[0].s.name = "0".into();
            let edit = |app: &mut App, had: &mut Vec<[u64; 3]>, what: u32| {
                let (mut now, n) = (*had.last().unwrap(), had.len() as u64);
                now[what as usize] = n;
                match what {
                    0 => app.chans[0].s.name = n.to_string(),
                    1 => builtin.store(n, Ordering::SeqCst),
                    _ => plugin.store(n, Ordering::SeqCst),
                }
                // A plugin's edit comes with a mark of its own alone.
                if what == 2 {
                    mark_plugin_edited();
                } else {
                    app.touch();
                }
                had.push(now);
            };
            let mut seen = [0; 2];
            let mut look = |had: &[[u64; 3]]| {
                let bytes = match std::fs::read(&path) {
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound && seen == [0; 2] => return [0; 2],
                    read => read.unwrap(),
                };
                let s: Session = serde_json::from_slice(&bytes).expect("the file parses");
                let state = |i: usize| {
                    let hex = &s.strips[i].plugins[0].state;
                    if hex.is_empty() {
                        0
                    } else {
                        u64::from_str_radix(hex, 16).unwrap()
                    }
                };
                let holds = [s.strips[0].name.parse().unwrap(), state(0), state(1)];
                let own = had.iter().rposition(|h| h[..2] == holds[..2]);
                let plugin = had.iter().rposition(|h| h[2] == holds[2]);
                let at = own.zip(plugin).map(|(a, b)| [a, b]);
                let at = at.unwrap_or_else(|| panic!("seed {seed}: {holds:?} never was"));
                assert!(
                    at[0] >= seen[0] && at[1] >= seen[1],
                    "seed {seed}: went back from {seen:?} to {at:?}"
                );
                seen = at;
                at
            };
            for _ in 0..below(60) {
                match below(12) {
                    0..=3 => edit(&mut app, &mut had, below(3)),
                    4..=8 => {
                        late_tick(&mut app);
                        app.last_save = ago([0, 3, 6, 11][below(4) as usize]);
                        app.tick();
                    }
                    9 => std::thread::sleep(Duration::from_micros(below(3000).into())),
                    10 => fault::arm(
                        &path,
                        match below(3) {
                            0 => Fault::Slow(Duration::from_micros(below(4000).into())),
                            1 => Fault::Full,
                            _ => Fault::Die,
                        },
                    ),
                    _ => app.save_session(below(2) == 0),
                }
                look(&had);
            }
            match below(8) {
                // The window goes on until all is saved.
                0..=2 => {
                    fault::clear(&path);
                    settle(&mut app);
                    assert_eq!(app.status, "", "seed {seed}");
                }
                // The disk fails for good: the last session stays.
                3 => {
                    for _ in 0..4 {
                        fault::arm(&path, Fault::Full);
                    }
                    app.shutdown();
                    look(&had);
                    fault::clear(&path);
                    let _ = std::fs::remove_dir_all(&dir);
                    continue;
                }
                end => {
                    fault::clear(&path);
                    if end < 6 {
                        // A frame panics, perhaps with an autosave on its way.
                        let frame = std::panic::AssertUnwindSafe(|| {
                            app.last_save = ago(3);
                            app.tick();
                            edit(&mut app, &mut had, below(3));
                            panic!("frame panic (expected by this test)");
                        });
                        assert!(std::panic::catch_unwind(frame).is_err());
                    }
                    if below(4) == 0 {
                        // One failure is made up for by the second try.
                        fault::arm(&path, Fault::Full);
                    }
                    app.shutdown();
                }
            }
            assert_eq!(look(&had), [had.len() - 1; 2], "seed {seed}: an edit is missing");
            assert!(!dir.join("session.tmp").exists());
            fault::clear(&path);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Quitting ends the autosave before anything else, so that a plugin that brings the
    /// program down while its state is read does not take that save with it.
    #[test]
    fn quitting_ends_the_autosave_before_it_asks_the_plugins() {
        struct Asked(std::path::PathBuf, std::sync::mpsc::Sender<bool>);
        impl device::Processor for Asked {
            fn prepare(&self, _: f64, _: usize) {}
            fn process(&self, _: &mut [f32], _: &mut [f32]) {}
            fn state(&self) -> Vec<u8> {
                let _ = self.1.send(self.0.exists());
                vec![1]
            }
            fn set_state(&self, _: &[u8]) {}
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }
        let (mut app, dir) = temp_app("quit-order");
        let (tx, asked) = std::sync::mpsc::channel();
        counted(&mut app, 0, device::DevKind::Vst3);
        let Live::Dev(dev) = &mut app.chans[0].live[0] else {
            unreachable!()
        };
        std::sync::Arc::get_mut(dev).unwrap().imp = Box::new(Asked(dir.join("session.json"), tx));
        let write = held_autosave(&mut app);
        let disk = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            write.send(()).unwrap();
        });
        app.shutdown();
        disk.join().unwrap();
        assert!(asked.recv().unwrap(), "asked while the autosave was not on the disk");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A save that fails loses nothing: the changes stay marked, the status tells, and a later
    /// try writes them. In a process of its own, since the edit marks belong to all plugins.
    #[test]
    fn a_failed_save_is_told_and_tried_again() {
        if isolated_home().is_none() {
            return;
        }
        let (mut app, dir) = temp_app("save-fails");
        let edited = &crate::plugin::vst2::PLUGIN_EDITED;
        // The temp file cannot be created over a folder.
        let block = dir.join("session.tmp");
        std::fs::create_dir(&block).unwrap();
        app.chans[0].s.name = "Kept".into();
        app.touch();
        edited.store(true, Ordering::Relaxed);
        app.last_save = ago(3);
        app.tick();
        finish_autosave(&mut app);
        let told = "Could not save the session, will try again: ";
        assert!(app.status.starts_with(told), "{}", app.status);
        assert!(app.unsaved());

        // Not again before its time, whatever else the status says meanwhile.
        app.status = "Other".into();
        app.last_save = ago(9);
        app.tick();
        assert!(app.core.autosave.is_none());
        assert_eq!(app.status, "Other");
        app.last_save = ago(11);
        app.tick();
        finish_autosave(&mut app);
        assert!(app.status.starts_with(told) && app.unsaved());
        assert!(!app.save_waits(), "a broken disk keeps the window drawing");

        std::fs::remove_dir(&block).unwrap();
        app.last_save = ago(11);
        app.tick();
        finish_autosave(&mut app);
        assert_eq!(app.status, "");
        assert!(!app.unsaved() && !plugin_edited());
        let saved = || persist::load_session_from(&dir.join("session.json")).0;
        assert_eq!(saved().strips[0].name, "Kept");

        // At exit it is tried twice, and the last good file stays.
        std::fs::create_dir(&block).unwrap();
        app.chans[0].s.name = "Late".into();
        app.shutdown();
        assert_eq!(saved().strips[0].name, "Kept");
        std::fs::remove_dir(&block).unwrap();
        app.shutdown();
        assert_eq!(saved().strips[0].name, "Late");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn what_a_load_lost_is_told_after_it() {
        let (mut app, dir) = temp_app("notice");
        app.core.notice = Some("Lost".into());
        app.chans[0].s.plugins = vec![PluginDesc::builtin("builtin:gone", "Gone")];
        app.finish_load(vec!["Gone".into()], LoadWhy::Preset("P".into()));
        assert_eq!(app.status, "Lost");
        app.finish_load(vec!["Gone".into()], LoadWhy::Slots(SlotWhy::Edit));
        assert_eq!(app.status, "Could not load: Gone");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Quitting while plugins load saves the changes made meanwhile, and the
    /// devices not loaded yet keep the states from the file.
    #[test]
    fn shutdown_while_loading_saves_and_keeps_unloaded_states() {
        let (mut app, dir) = temp_app("quit-loading");
        let mut p = PluginDesc::builtin(model::BUILTIN_LIMITER, "Limiter");
        p.state = "0a0b0c".into();
        app.chans[0].s.plugins = vec![p];
        app.request_load(LoadWhy::Start);
        assert!(app.loading);
        app.chans[1].s.vol = -5.0;
        app.chans[1].s.name = "Renamed".into();
        app.shutdown();
        let (s, _) = persist::load_session_from(&dir.join("session.json"));
        assert_eq!(s.strips[0].plugins[0].state, "0a0b0c");
        assert_eq!((s.strips[1].vol, s.strips[1].name.as_str()), (-5.0, "Renamed"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A load started again (strips changed during a load) uses the
    /// current state of devices that are already live.
    #[test]
    fn reload_uses_current_states_of_live_devices() {
        let (mut app, dir) = temp_app("reload");
        let d = loaded_limiter(&mut app, 0);
        assert_eq!(app.chans[0].s.plugins[0].state, "");
        app.core.ticks = 2;
        app.request_load(LoadWhy::Start);
        app.poll_loader();
        assert!(app.core.loader.is_some());
        assert_eq!(app.chans[0].s.plugins[0].state, model::hex_encode(&d.imp.state()));
        // Let the loader finish so its thread does not outlive the test's folder.
        for _ in 0..400 {
            if app.core.loader.as_ref().is_some_and(|l| l.handle.is_finished()) {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Against a server (`tools/private-pipewire.sh`, run with `--ignored`): the saved
    /// output device is missing, so the backend falls back; strips naming the fallback use the
    /// main ports, strips naming another device get an extra group, and a device that appears
    /// later reaches its strip through `devices_changed` and `tick`.
    #[test]
    #[ignore]
    #[cfg(target_os = "linux")]
    fn server_fallback_output_and_late_device() {
        let playback = crate::audio::devices(false);
        assert!(playback.len() >= 2, "two playback devices expected: {playback:?}");
        let (mut app, dir) = temp_app("server");
        app.sess.audio.wasapi_out = "Missing Sink".into();
        app.chans[1].s.input = Input::Stereo(0);
        app.chans[1].s.in_dev = "Late Source".into();
        app.restart_audio();
        let info = app.audio.as_ref().expect("audio runs").info().clone();
        assert_ne!(info.out_name, "Missing Sink");
        assert!(playback.iter().any(|d| d.name == info.out_name));
        let other = playback
            .iter()
            .find(|d| d.name != info.out_name)
            .map(|d| d.name.clone())
            .unwrap_or_default();
        app.chans[0].s.out = Out::Ext(Input::Stereo(0));
        app.chans[0].s.out_dev = info.out_name.clone();
        app.chans[2].s.out = Out::Ext(Input::Stereo(0));
        app.chans[2].s.out_dev = other.clone();
        app.chans[3].s.out = Out::Ext(Input::Stereo(0));
        app.chans[3].s.out_dev = "Missing Sink".into();
        app.touch_structure();
        app.tick();
        let cfgs = app.build_cfgs();
        assert_eq!(cfgs[0].out_ports, Ports { off: 0, n: info.out_ch });
        assert_eq!(cfgs[2].out_ports, Ports { off: info.out_ch, n: 2 });
        assert_eq!(cfgs[3].out_ports, Ports { off: 0, n: 0 });
        assert_eq!(cfgs[1].in_ports, Ports { off: 0, n: 0 });

        let (late, _) = jack::Client::new("Late Source", jack::ClientOptions::NO_START_SERVER).expect("client");
        let _a = late.register_port("out_1", jack::AudioOut::default()).expect("port");
        let _b = late.register_port("out_2", jack::AudioOut::default()).expect("port");
        let active = late.activate_async((), ()).expect("activate");
        tick_until(&mut app, |a| a.build_cfgs()[1].in_ports.n == 2);
        // The engine got the new ports too: a sync with the same list matches.
        assert!(app.engine.sync(&app.build_cfgs()));
        app.shutdown();
        drop(active);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Against a private server, with `PW_DIR` as for `tests/audio_server.rs`: what a hidden
    /// mixer, which looks once a second by itself, has to be woken for. A device appears, the
    /// server goes, the server is back with the devices that played. No tick finds anything
    /// before its wake.
    #[test]
    #[ignore]
    #[cfg(target_os = "linux")]
    fn server_events_wake_a_hidden_mixer() {
        fn wait(what: &str, mut on: impl FnMut() -> bool) {
            let t0 = Instant::now();
            while !on() {
                assert!(t0.elapsed() < Duration::from_secs(20), "{what}");
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let woken = |what: &str| wait(what, crate::shell::take_wake);
        let dir = std::env::var("PW_DIR").expect("PW_DIR = the private-pipewire.sh folder");
        let remote = std::env::var("PIPEWIRE_REMOTE").unwrap_or_default();
        assert!(
            remote.starts_with('/') && !remote.starts_with("/run/user/"),
            "{remote:?}"
        );
        let server = |cmd: &str| {
            let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tools/private-pipewire.sh");
            let done = std::process::Command::new(script).args([cmd, &dir]).output();
            assert!(done.is_ok_and(|o| o.status.success()), "{cmd}");
        };
        let (mut app, temp) = temp_app("woken");
        app.sess.audio.wasapi_out = "Test Sink 2".into();
        app.chans[1].s.input = Input::Stereo(0);
        app.chans[1].s.in_dev = "Late Source".into();
        app.restart_audio();
        assert_eq!(app.audio.as_ref().expect("audio runs").info().out_name, "Test Sink 2");
        app.tick();

        crate::shell::take_wake();
        let (late, _) = jack::Client::new("Late Source", jack::ClientOptions::NO_START_SERVER).expect("client");
        let _a = late.register_port("out_1", jack::AudioOut::default()).expect("port");
        let active = late.activate_async((), ()).expect("activate");
        wait("the late device", || {
            woken("the late device");
            app.tick();
            app.build_cfgs()[1].in_ports.n == 1
        });
        drop(active);

        for _ in 0..2 {
            crate::shell::take_wake();
            server("stop");
            wait("the loss", || {
                woken("the loss");
                app.tick();
                app.audio.is_none()
            });
            assert!(app.status.starts_with("Audio device error: "), "{:?}", app.status);
            app.tick();
            assert!(app.audio.is_none());
            server("start");
            // One wake is enough: the wait ends only when audio can start.
            woken("the return");
            assert!(app.core.wait.as_ref().is_some_and(|w| w.ready()));
            app.tick();
            assert_eq!(
                app.audio.as_ref().expect("audio is back").info().out_name,
                "Test Sink 2"
            );
            assert_eq!(app.status, "");
        }
        app.shutdown();
        let _ = std::fs::remove_dir_all(&temp);
    }

    #[test]
    fn rebuild_prunes_maps() {
        let mut app = default_app();
        app.sess.maps = vec![
            Map {
                msg: [0xB0, 1],
                target: Target::Vol(2),
                min: 0.0,
                max: 1.0,
            },
            Map {
                msg: [0xB0, 2],
                target: Target::Vol(9),
                min: 0.0,
                max: 1.0,
            },
            Map {
                msg: [0xB0, 3],
                target: Target::Send(1, 7),
                min: 0.0,
                max: 1.0,
            },
        ];
        app.rebuild_engine();
        let t: Vec<Target> = app.sess.maps.iter().map(|m| m.target).collect();
        assert_eq!(t, vec![Target::Vol(2), Target::Send(1, 7)]);
        assert!(app.dirty);
        app.chans.remove(1);
        app.touch_structure();
        app.flush_engine();
        assert_eq!(app.sess.maps.len(), 1);
        assert!(!app.need_rebuild && !app.need_sync);
    }

    #[test]
    fn a_plugin_latency_change_is_synced() {
        use crate::plugin::clap::LATENCY_CHANGED;
        let mut app = default_app();
        app.flush_engine();
        LATENCY_CHANGED.store(true, Ordering::Relaxed);
        app.flush_engine();
        assert!(!LATENCY_CHANGED.load(Ordering::Relaxed));
    }

    #[test]
    fn midi_learn_and_apply() {
        let mut app = default_app();
        app.map_mode = true;
        app.midi.ui_queue.lock().push([0xB0, 7, 64]);
        app.midi_tick();
        assert_eq!(
            app.status,
            "Received CC 7 ch1. Click a control first, then press it again."
        );
        assert!(app.sess.maps.is_empty());
        assert!(app.last_midi.is_some());

        app.chans[0].s.name = "Mic".into();
        app.armed = Some(Target::Vol(1));
        // Note off and velocity 0 are not learnable.
        app.midi
            .ui_queue
            .lock()
            .extend([[0x80, 60, 0], [0x90, 60, 0], [0xB0, 7, 64], [0xB0, 8, 1]]);
        app.midi_tick();
        assert_eq!(app.status, "Mapped CC 8 ch1 to Mic Volume");
        assert_eq!(
            app.sess.maps,
            vec![Map {
                msg: [0xB0, 8],
                target: Target::Vol(1),
                min: 0.0,
                max: 1.0
            }]
        );
        // Another control may share the message.
        app.armed = Some(Target::Active(2));
        app.midi.ui_queue.lock().push([0xB0, 8, 1]);
        app.midi_tick();
        assert_eq!(app.sess.maps.len(), 2);
        assert_eq!(app.status, "Mapped CC 8 ch1 to 2 Audio Track Activator");

        // Normal mode: CC 8 = 127 drives the fader to +6 dB and toggles track 2 off.
        app.map_mode = false;
        app.dirty = false;
        app.midi.ui_queue.lock().push([0xB0, 8, 127]);
        app.midi_tick();
        assert!((app.chans[0].s.vol - 6.0).abs() < 1e-4);
        assert!(!app.chans[1].s.active);
        assert!(app.dirty && app.need_sync);
        // CC value 0 leaves the toggle alone.
        app.midi.ui_queue.lock().push([0xB0, 8, 0]);
        app.midi_tick();
        assert!(!app.chans[1].s.active);
        assert_eq!(app.chans[0].s.vol, -70.0);
        // Map Mode flag is mirrored for the mapping thread.
        assert!(!app.midi.map_mode.load(Ordering::Relaxed));
    }

    #[test]
    fn invalid_audio_is_told_once_per_device() {
        let mut app = default_app();
        app.chans[0].s.name = "Mic".into();
        app.chans[0].s.plugins = vec![
            PluginDesc::builtin(model::BUILTIN_LIMITER, "Limiter"),
            PluginDesc::builtin(model::BUILTIN_UTILITY, "Utility"),
        ];
        app.chans[0].live = device::load_chain(&app.chans[0].s.plugins, 48000.0, 128, &mut Vec::new());
        let block = |app: &App, i: usize| {
            let Live::Dev(d) = &app.chans[0].live[i] else { panic!() };
            d.invalid.blocks.fetch_add(1, Ordering::Relaxed);
        };
        app.status = "before".into();
        app.invalid_audio_tick();
        assert_eq!(app.status, "before");
        block(&app, 1);
        app.invalid_audio_tick();
        assert!(
            app.status.starts_with("Utility on Mic put out invalid audio"),
            "{}",
            app.status
        );
        app.status.clear();
        block(&app, 1);
        app.invalid_audio_tick();
        assert_eq!(app.status, "");
        block(&app, 0);
        app.invalid_audio_tick();
        assert!(app.status.starts_with("Limiter on Mic"), "{}", app.status);
    }

    #[test]
    fn midi_device_toggle_reaches_live_device() {
        let mut app = default_app();
        app.chans[0].s.plugins = vec![PluginDesc::builtin(model::BUILTIN_LIMITER, "Limiter")];
        let mut errs = Vec::new();
        app.chans[0].live = device::load_chain(&app.chans[0].s.plugins, 48000.0, 128, &mut errs);
        app.sess.maps = vec![Map {
            msg: [0x90, 60],
            target: Target::DevOn(1, 0),
            min: 0.0,
            max: 1.0,
        }];
        app.midi.ui_queue.lock().push([0x90, 60, 100]);
        app.midi_tick();
        assert!(!app.chans[0].s.plugins[0].enabled);
        let Live::Dev(d) = &app.chans[0].live[0] else { panic!() };
        assert!(!d.is_on());
    }

    #[test]
    fn dropped_and_preset_files_in_temp_home() {
        let Some(dir) = isolated_home() else { return };
        assert!(crate::paths::presets_dir().starts_with(&dir));

        let mut app = default_app();
        app.chans[0].s.name = "Voice".into();
        app.chans[0].s.vol = -3.0;
        app.sess.maps = vec![Map {
            msg: [0xB0, 1],
            target: Target::Pan(1),
            min: 0.0,
            max: 1.0,
        }];
        app.save_preset("Live Set");
        assert_eq!(app.status, "Saved preset 'Live Set'");
        assert_eq!(app.sess.preset, "Live Set");
        assert!(crate::paths::presets_dir().join("Live Set.json").is_file());

        app.chans[0].s.name = "Changed".into();
        app.sess.maps.clear();
        app.sel = vec![3, 1];
        app.cur = 3;
        app.armed = Some(Target::Vol(1));
        app.sess.preset.clear();
        app.chans[0].s.plugins.push(PluginDesc::rack());
        super::super::dialogs::open_save_rack(&mut app, 0, 0, "Rack".into());
        let json = |app: &App| {
            let mut session = app.sess.clone();
            session.strips = app.chans.iter().map(|ch| ch.s.clone()).collect();
            serde_json::to_value(session).unwrap()
        };
        let before = json(&app);
        app.load_preset("Live Set");
        assert_eq!(app.chans[0].s.name, "Voice");
        assert_eq!(app.chans[0].s.vol, -3.0);
        assert_eq!(app.sess.maps.len(), 1);
        assert_eq!(app.sel, vec![0]);
        assert_eq!(app.cur, 0);
        assert_eq!(app.armed, None);
        assert_eq!(app.sess.preset, "Live Set");
        assert!(app.dialog_ui.save_rack.is_none());
        assert!(app.loading);
        // The loader waits for the second tick; the default session has no plugins.
        app.last_save = Instant::now();
        app.poll_loader();
        assert!(app.loading);
        app.core.ticks = 2;
        for _ in 0..200 {
            app.poll_loader();
            if !app.loading {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(!app.loading);
        assert_eq!(app.status, "Loaded preset 'Live Set'");

        let after = json(&app);
        app.undo_redo(false);
        assert_eq!(json(&app), before);
        app.undo_redo(true);
        assert_eq!(json(&app), after);

        app.load_preset("Nope");
        assert!(app.status.starts_with("Could not load preset: "));

        // Dropped files.
        let bad = dir.join("bad.json");
        std::fs::write(&bad, b"not json").unwrap();
        app.dropped_file(&bad);
        assert_eq!(app.status, "Not a valid theme file");
        // Even preset-shaped JSON is imported as a theme. Only the preset menu loads presets.
        let good = dir.join("Dropped.json");
        std::fs::copy(crate::paths::presets_dir().join("Live Set.json"), &good).unwrap();
        app.dropped_file(&good);
        assert_eq!(app.sess.theme, "Dropped");
        assert_eq!(app.sess.preset, "Live Set");
        assert!(!app.loading);

        // Session save fills the strips only for writing.
        app.dirty = true;
        app.save_session(false);
        assert!(!app.unsaved() && app.sess.strips.is_empty());
        let (s, existed) = persist::load_session_from(&crate::paths::session_file());
        assert!(existed);
        assert_eq!(s.strips[0].name, "Voice");
        assert_eq!(s.maps.len(), 1);
    }

    /// Rebuilds the engine as the UI does, but with ports 1/2 for every strip (there is no audio
    /// backend to give them any), and plays until a strip that comes in is there. Returns the peak
    /// of all that time and of its last block, for a constant input of 0.5.
    fn play(app: &App) -> (f32, f32) {
        let mut cfgs = app.build_cfgs();
        for c in &mut cfgs {
            c.in_ports = Ports { off: 0, n: 2 };
            c.out_ports = Ports { off: 0, n: 2 };
        }
        app.engine.rebuild(cfgs, 48000.0, 64);
        let mut all = 0.0f32;
        for _ in 0..20 {
            all = all.max(engine_peak(app));
        }
        (all, engine_out(app))
    }

    /// The highest output of three blocks.
    fn engine_peak(app: &App) -> f32 {
        let one = vec![0.5f32; 192];
        let (mut o1, mut o2) = (vec![0.0f32; 192], vec![0.0f32; 192]);
        let mut outs: Vec<&mut [f32]> = vec![&mut o1, &mut o2];
        let mut e = app.engine.engine.lock();
        e.process(&[one.as_slice(), one.as_slice()], &mut outs, 192, &[]);
        o1.iter().chain(&o2).fold(0.0f32, |m, x| m.max(x.abs()))
    }

    /// Two tracks of the default session that play inputs 1/2, with these plugins.
    fn two_tracks(plugins: [Vec<PluginDesc>; 2]) -> Preset {
        let mut strips = Session::default().strips;
        for (s, p) in strips.iter_mut().zip(plugins) {
            (s.input, s.plugins, s.active) = (Input::Stereo(0), p, true);
        }
        Preset {
            strips,
            maps: Vec::new(),
        }
    }

    fn slow_plugin(key: &str) -> PluginDesc {
        PluginDesc::builtin(&crate::device::slow::path(key), key)
    }

    /// While the plugins of a preset load, each strip is silent until it has its own, never dry,
    /// and does not wait for another strip's. One whose plugin fails then plays without it.
    // On macOS all strips come in together, when the whole load ends (AT_END).
    #[cfg(target_os = "linux")]
    #[test]
    fn a_strip_is_silent_until_its_own_plugins_are_loaded() {
        use crate::device::slow;
        let mut app = default_app();
        let quick = slow::hold("hold-quick");
        let late = slow::hold("hold-late-fail");
        let limiter = PluginDesc::builtin(model::BUILTIN_LIMITER, "Limiter");
        app.apply_preset(
            "P",
            two_tracks([
                vec![limiter, slow_plugin("hold-quick")],
                vec![slow_plugin("hold-late-fail")],
            ]),
        );
        tick_until(&mut app, |_| {
            slow::started("hold-quick") && slow::started("hold-late-fail")
        });
        assert_eq!(play(&app), (0.0, 0.0), "the raw input was let through");
        drop(quick);
        tick_until(&mut app, |a| a.chans[0].live.iter().all(|l| matches!(l, Live::Dev(_))));
        assert!(app.loading && matches!(app.chans[1].live[..], [Live::Unloaded]));
        let one = play(&app).1;
        assert!((0.3..0.6).contains(&one), "one strip alone: {one}");
        drop(late);
        tick_until(&mut app, |a| !a.loading);
        let two = play(&app).1;
        assert!(two > 1.8 * one, "a failed plugin is passed by: {two} after {one}");
        assert!(app.status.contains("hold-late-fail"), "{}", app.status);
    }

    /// Strips moved, deleted or edited while the session loads: those that already play keep the
    /// devices they have, and the others still get theirs.
    // On macOS all strips come in together, when the whole load ends (AT_END).
    #[cfg(target_os = "linux")]
    #[test]
    fn an_edit_during_the_load_does_not_load_a_playing_strip_again() {
        use crate::device::slow;
        let mut app = default_app();
        let hold = slow::hold("edit-late");
        let strips = two_tracks([vec![slow_plugin("edit-first")], vec![slow_plugin("edit-late")]]).strips;
        app.chans = strips.into_iter().map(Channel::new).collect();
        app.request_load(LoadWhy::Start);
        tick_until(&mut app, |a| a.chans[0].live.len() == 1);
        let device = |c: &Channel| match &c.live[..] {
            [Live::Dev(d)] => d.clone(),
            _ => panic!("not loaded"),
        };
        let first = device(&app.chans[0]);
        assert!(play(&app).1 > 0.3);
        app.chans.swap(0, 1);
        app.chans.remove(2);
        app.touch_structure();
        app.tick();
        drop(hold);
        tick_until(&mut app, |a| !a.loading);
        assert!(std::sync::Arc::ptr_eq(&first, &device(&app.chans[1])), "loaded again");
        assert_eq!(device(&app.chans[0]).path, slow::path("edit-late"));
        assert!(app.build_cfgs().iter().all(|c| c.ready));
        assert!(play(&app).1 > 0.6);
    }

    /// The Main waits for its own plugins too, and holds back everything that goes through it.
    #[test]
    fn a_loading_main_holds_back_the_mix() {
        use crate::device::slow;
        let mut app = default_app();
        let hold = slow::hold("hold-main");
        let mut preset = two_tracks([vec![], vec![]]);
        preset.strips.last_mut().unwrap().plugins = vec![slow_plugin("hold-main")];
        app.apply_preset("P", preset);
        tick_until(&mut app, |_| slow::started("hold-main"));
        assert_eq!(play(&app), (0.0, 0.0));
        drop(hold);
        tick_until(&mut app, |a| !a.loading);
        assert!(play(&app).1 > 0.5);
    }

    /// The same plugin failing on one strip does not let another strip in that still loads it.
    // On macOS all strips come in together, when the whole load ends (AT_END).
    #[cfg(target_os = "linux")]
    #[test]
    fn a_failure_elsewhere_does_not_end_the_wait() {
        let mut app = default_app();
        let p = slow_plugin("wait-shared");
        app.chans[1].s.plugins = vec![p.clone()];
        app.chans[1].live = vec![Live::Unloaded];
        app.chans[0].s.plugins = vec![p.clone()];
        app.chans[0].live = vec![Live::Unloaded];
        let (tx, parts) = crossbeam_channel::unbounded();
        let jobs = app.restore_jobs(|_| true);
        app.core.loader = Some(Loader {
            handle: std::thread::spawn(|| {
                std::thread::park();
                Vec::new()
            }),
            parts,
            failed: Vec::new(),
            missing: HashSet::new(),
            why: LoadWhy::Slots(SlotWhy::Edit),
            shape: app.shape(),
            rate: app.rate_block(),
            epoch: app.core.epoch,
        });
        tx.send(Part {
            index: 0,
            loaded: Loaded::Slot(jobs[0].clone(), Live::Missing("no".into())),
            failed: vec![p.name.clone()],
            errors: Vec::new(),
            missing: [p.path.clone()].into(),
        })
        .unwrap();
        app.poll_loader();
        let ready: Vec<bool> = app.build_cfgs().iter().map(|c| c.ready).collect();
        assert_eq!(ready[..2], [true, false]);
        app.core.loader.as_ref().unwrap().handle.thread().unpark();
        tick_until(&mut app, |a| a.core.loader.is_none());
        assert!(app.missing_plugins.contains(&p.path));
    }

    /// A strip brought back by Undo, and one switched on, wait for their plugins as well. A strip
    /// that already plays goes on while a plugin is added to it.
    #[test]
    fn undo_and_switching_on_never_play_a_strip_dry() {
        use crate::device::slow;
        let mut app = default_app();
        app.apply_preset("P", two_tracks([vec![slow_plugin("dry-a")], vec![]]));
        app.chans[1].s.active = false;
        tick_until(&mut app, |a| !a.loading);
        assert!(play(&app).1 > 0.3);

        // Off, then on again, too late for `Standby`: the plugin was unloaded meanwhile.
        app.chans[0].s.active = false;
        app.touch();
        app.tick();
        play(&app);
        app.tick();
        assert!(matches!(app.chans[0].live[0], Live::Unloaded));
        app.core.standby = Standby::default();
        play(&app);
        let hold = slow::hold("dry-a");
        app.chans[0].s.active = true;
        app.touch();
        app.tick();
        assert!(app.loading);
        assert_eq!(play(&app), (0.0, 0.0), "switched on");
        drop(hold);
        tick_until(&mut app, |a| !a.loading);
        assert!(play(&app).1 > 0.3);

        // Deleted and brought back.
        app.checkpoint();
        let ch = app.chans.remove(0);
        drop(ch);
        app.touch_structure();
        app.tick();
        app.checkpoint();
        play(&app);
        let hold = slow::hold("dry-a");
        // Only the state of a device still in the pool would spare the load.
        app.core.history.forget_devices();
        app.undo_redo(false);
        assert!(app.loading);
        assert_eq!(play(&app), (0.0, 0.0), "brought back");
        drop(hold);
        tick_until(&mut app, |a| !a.loading);
        assert!(play(&app).1 > 0.3);

        // A plugin more on a strip that plays.
        let hold = slow::hold("dry-b");
        app.chans[0].s.plugins.push(slow_plugin("dry-b"));
        app.chans[0].live.push(Live::Unloaded);
        app.touch_structure();
        app.tick();
        assert!(app.loading);
        assert!(play(&app).1 > 0.3, "a playing strip dropped out");
        drop(hold);
        tick_until(&mut app, |a| !a.loading);
    }

    /// On a strip that plays, a rack chain that is switched on is silent until it has its plugins,
    /// and a rack stays bypassed until then. A chain that plays goes on while a plugin is added.
    #[test]
    fn switching_a_rack_chain_on_never_plays_the_raw_input() {
        use crate::device::slow;
        let mut app = default_app();
        let mut rack = PluginDesc::rack();
        let chains = rack.chains.as_mut().unwrap();
        let mut second = chains[0].clone();
        (second.active, second.plugins) = (false, vec![slow_plugin("chain-a")]);
        // As loud as the raw input of one chain.
        chains.push(second);
        app.apply_preset("P", two_tracks([vec![rack], vec![]]));
        app.chans[1].s.active = false;
        app.touch();
        tick_until(&mut app, |a| !a.loading);
        let dry = play(&app).1;
        assert!(dry > 0.1);
        let set = |app: &mut App, what: &str| {
            let rack = &mut app.chans[0].s.plugins[0];
            match what {
                "rack off" => rack.enabled = false,
                "rack on" => rack.enabled = true,
                _ => rack.chains.as_mut().unwrap()[1].active = what == "chain on",
            }
            app.touch();
            app.tick();
        };
        for (off, on) in [("chain off", "chain on"), ("rack off", "rack on")] {
            set(&mut app, off);
            play(&app);
            app.tick();
            play(&app);
            // Too late for it: the plugin has to be loaded.
            app.core.standby = Standby::default();
            let hold = slow::hold("chain-a");
            set(&mut app, on);
            assert!(app.loading, "{on}");
            let (peak, end) = play(&app);
            assert!(
                (peak - dry).abs() < 0.01 && (end - dry).abs() < 0.01,
                "{on}: {peak} {end} {dry}"
            );
            drop(hold);
            tick_until(&mut app, |a| !a.loading);
            assert!(play(&app).1 > dry * 1.5, "{on}");
        }

        let hold = slow::hold("chain-b");
        app.chans[0].s.plugins[0].chains.as_mut().unwrap()[1]
            .plugins
            .push(slow_plugin("chain-b"));
        let Live::Rack(live) = &mut app.chans[0].live[0] else {
            panic!()
        };
        live[1].push(None);
        app.touch_structure();
        app.tick();
        assert!(app.loading);
        assert!(play(&app).1 > dry * 1.5, "a playing chain dropped out");
        drop(hold);
        tick_until(&mut app, |a| !a.loading);
    }

    /// A strip or a rack chain that is switched off fades out through its devices. They are unloaded
    /// after that, or the raw input would be heard in the fade.
    #[test]
    fn switching_off_never_plays_the_raw_input() {
        let quiet = || {
            let mut p = PluginDesc::builtin(model::BUILTIN_UTILITY, "Utility");
            let settings = [-40.0f32, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            p.state = model::hex_encode(&settings.map(f32::to_le_bytes).concat());
            p
        };
        let mut rack = PluginDesc::rack();
        rack.chains.as_mut().unwrap()[0].plugins = vec![quiet()];
        let mut app = default_app();
        app.apply_preset("P", two_tracks([vec![quiet()], vec![rack]]));
        tick_until(&mut app, |a| !a.loading);
        // Not `play`: its rebuilds are not what the app does.
        let mut cfgs = app.build_cfgs();
        for c in &mut cfgs {
            c.in_ports = Ports { off: 0, n: 2 };
            c.out_ports = Ports { off: 0, n: 2 };
        }
        app.engine.rebuild(cfgs, 48000.0, 64);
        // Its gain takes a moment to get there.
        for _ in 0..200 {
            engine_peak(&app);
        }
        let before = engine_peak(&app) * 1.01;
        assert!((0.002..0.02).contains(&before), "{before}");
        let gone = |a: &App| {
            let chain = |l: &Live| matches!(l, Live::Rack(r) if r[0][0].is_none());
            (matches!(a.chans[0].live[0], Live::Unloaded), chain(&a.chans[1].live[0]))
        };
        let off: [fn(&mut App); 2] = [
            |a| a.chans[0].s.active = false,
            |a| a.chans[1].s.plugins[0].chains.as_mut().unwrap()[0].active = false,
        ];
        for (i, off) in off.into_iter().enumerate() {
            off(&mut app);
            app.touch();
            for _ in 0..3 {
                app.sync_unloaded_devices();
                // As `flush_engine`, with ports.
                let mut cfgs = app.build_cfgs();
                for c in &mut cfgs {
                    c.in_ports = Ports { off: 0, n: 2 };
                    c.out_ports = Ports { off: 0, n: 2 };
                }
                if !app.engine.sync(&cfgs) {
                    app.engine.rebuild(cfgs, 48000.0, 64);
                }
                let peak = engine_peak(&app);
                assert!(peak <= before, "raw input at {peak}");
            }
            assert_eq!(gone(&app), (true, i == 1));
        }
        assert_eq!(engine_peak(&app), 0.0);
    }

    /// No audio block comes, as when the server hangs or a strip rests: what is switched off is
    /// unloaded all the same, once, and is not heard when the blocks come again.
    #[test]
    fn a_fade_out_without_blocks_ends() {
        let mut rack = PluginDesc::rack();
        rack.chains.as_mut().unwrap()[0].plugins = vec![PluginDesc::builtin(model::BUILTIN_UTILITY, "Utility")];
        let mut app = default_app();
        app.apply_preset(
            "P",
            two_tracks([rack.chains.as_ref().unwrap()[0].plugins.clone(), vec![rack]]),
        );
        tick_until(&mut app, |a| !a.loading);
        for _ in 0..200 {
            play(&app);
        }
        app.chans[0].s.active = false;
        app.chans[1].s.plugins[0].chains.as_mut().unwrap()[0].active = false;
        app.touch();
        app.tick();
        assert!(app.core.fading.is_some());
        tick_until(&mut app, |a| {
            matches!(a.chans[0].live[0], Live::Unloaded)
                && matches!(&a.chans[1].live[0], Live::Rack(r) if r[0][0].is_none())
        });
        app.tick();
        assert!(app.core.fading.is_none() && !app.need_sync);
        assert_eq!(play(&app), (0.0, 0.0));
    }

    /// A strip plays without a plugin so slow that the load went on without it, and says so until
    /// the plugin is there or switched off.
    #[test]
    fn a_strip_plays_without_a_plugin_that_loads_on() {
        struct Starting(std::sync::Arc<std::sync::atomic::AtomicBool>);
        impl crate::device::Processor for Starting {
            fn prepare(&self, _: f64, _: usize) {}
            fn process(&self, _: &mut [f32], _: &mut [f32]) {}
            fn state(&self) -> Vec<u8> {
                Vec::new()
            }
            fn set_state(&self, _: &[u8]) {}
            fn starting(&self) -> bool {
                self.0.load(Ordering::Relaxed)
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }
        let starting = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let mut app = default_app();
        app.chans[0].s.plugins = vec![PluginDesc::builtin("/slow.clap", "Slow")];
        app.chans[0].live = vec![Live::Dev(std::sync::Arc::new(device::Device {
            path: "/slow.clap".into(),
            cid: String::new(),
            name: "Slow".into(),
            kind: device::DevKind::Clap,
            enabled: true.into(),
            busy_ns: Default::default(),
            invalid: Default::default(),
            imp: Box::new(Starting(starting.clone())),
        }))];
        app.finish_load(Vec::new(), LoadWhy::Slots(SlotWhy::Edit));
        assert_eq!(
            app.status,
            format!("{} plays without Slow until it is loaded", app.chans[0].s.name)
        );
        assert!(silent_for(&app.chans[0], &app.missing_plugins).is_none());
        assert!(play(&app).1 > 0.3);
        // An audio server that went and came back meanwhile must not leave that unexplained.
        let told = std::mem::replace(&mut app.status, format!("{AUDIO_ERROR}gone"));
        app.clear_audio_error();
        assert_eq!(app.status, told);
        app.chans[0].s.plugins[0].enabled = false;
        assert!(plays_without(&app.chans[0]).is_none(), "switched off by the user");
        app.chans[0].s.plugins[0].enabled = true;
        starting.store(false, Ordering::Relaxed);
        app.tell_waiting(false);
        assert_eq!(app.status, "");
        assert!(play(&app).1 > 0.3);
    }

    /// Quitting in the middle of a load: the devices that are there save their
    /// state, the others the one from the file.
    // On macOS all strips come in together, when the whole load ends (AT_END).
    #[cfg(target_os = "linux")]
    #[test]
    fn shutdown_with_some_strips_loaded_keeps_every_state() {
        use crate::device::slow;
        let (mut app, dir) = temp_app("quit-half-loaded");
        let mut limiter = PluginDesc::builtin(model::BUILTIN_LIMITER, "Limiter");
        limiter.state = "0a0b0c".into();
        let mut waits = slow_plugin("half");
        waits.state = "0d0e0f".into();
        let hold = slow::hold("half");
        app.apply_preset("P", two_tracks([vec![limiter.clone()], vec![limiter, waits]]));
        tick_until(&mut app, |a| matches!(a.chans[0].live[0], Live::Dev(_)));
        assert!(app.loading && matches!(app.chans[1].live[1], Live::Unloaded));
        let Live::Dev(d) = &app.chans[0].live[0] else { panic!() };
        let current = model::hex_encode(&d.imp.state());
        app.shutdown();
        drop(hold);
        let (s, _) = persist::load_session_from(&dir.join("session.json"));
        assert_eq!(s.strips[0].plugins[0].state, current);
        // Loaded or not by now.
        assert!([&current, "0a0b0c"].contains(&s.strips[1].plugins[0].state.as_str()));
        assert_eq!(s.strips[1].plugins[1].state, "0d0e0f");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// As when the audio server goes away. The wait for it is held back, so that it never looks
    /// for a real one.
    #[cfg(target_os = "linux")]
    fn lose_server(app: &mut App) {
        app.core.retried = Some(Instant::now() + Duration::from_secs(3600));
        app.stop_audio();
        app.audio_failed(crate::audio::NO_SERVER.into());
        assert!(app.core.wait.is_some());
    }

    /// The server goes away while plugins load: the load goes on, a strip still never plays
    /// without its plugins, and the wait for the server goes on.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_server_lost_during_a_load_leaves_the_load_alone() {
        use crate::device::slow;
        let mut app = default_app();
        let hold = slow::hold("lost-late");
        app.apply_preset(
            "P",
            two_tracks([vec![slow_plugin("lost-quick")], vec![slow_plugin("lost-late")]]),
        );
        tick_until(&mut app, |a| slow::started("lost-late") && a.chans[0].live.len() == 1);
        let one = play(&app).1;
        lose_server(&mut app);
        app.tick();
        assert!(app.loading && app.core.wait.is_some());
        assert!((play(&app).1 - one).abs() < 1e-3, "only the loaded strip plays");
        drop(hold);
        tick_until(&mut app, |a| !a.loading);
        assert!(app.core.wait.is_some(), "the load ended the wait for the server");
        assert!(play(&app).1 > 1.8 * one);
    }

    /// Quitting while plugins load, an autosave is being written and the server is away.
    #[cfg(target_os = "linux")]
    #[test]
    fn quitting_in_the_middle_of_everything_keeps_the_newest_session() {
        use crate::device::slow;
        let (mut app, dir) = temp_app("quit-all");
        let mut late = slow_plugin("quit-all");
        late.state = "0d0e0f".into();
        let hold = slow::hold("quit-all");
        app.apply_preset("P", two_tracks([vec![], vec![late]]));
        tick_until(&mut app, |_| slow::started("quit-all"));
        app.chans[0].s.name = "Old".into();
        let write = held_autosave(&mut app);
        lose_server(&mut app);
        app.chans[0].s.name = "New".into();
        app.touch();
        app.tick();
        assert!(app.loading && app.core.autosave.is_some() && app.core.wait.is_some());
        write.send(()).unwrap();
        app.shutdown();
        drop(hold);
        assert!(app.core.autosave.is_none() && app.core.wait.is_none() && !app.unsaved());
        let (s, _) = persist::load_session_from(&dir.join("session.json"));
        assert_eq!(s.strips[0].name, "New");
        assert_eq!(s.strips[1].plugins[0].state, "0d0e0f");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reactivated_strip_is_not_synced_without_its_devices() {
        let mut app = default_app();
        let _dev = loaded_limiter(&mut app, 0);
        app.rebuild_engine();
        app.chans[0].s.active = false;
        app.touch();
        app.flush_engine();
        app.tick();
        assert!(matches!(app.chans[0].live[0], Live::Unloaded));
        app.chans[0].s.active = true;
        app.touch();
        app.flush_engine();
        assert!(
            matches!(app.chans[0].live[0], Live::Dev(_)),
            "engine synced: strip on, limiter not loaded"
        );
    }

    #[test]
    fn devices_switched_on_during_a_load_are_loaded_before_the_engine_build() {
        let mut app = default_app();
        app.chans[0].s.plugins = vec![PluginDesc::builtin(model::BUILTIN_LIMITER, "Limiter")];
        // As the loader leaves a strip that was off when it started.
        app.chans[0].live = vec![Live::Unloaded];
        app.loading = true;
        app.finish_load(Vec::new(), LoadWhy::Preset("P".into()));
        assert!(matches!(app.chans[0].live[0], Live::Dev(_)));
    }

    /// A preset's strips are other strips than the ones they replace, even where their ids
    /// are the same: none inherits the engine state (here a fader ramp) of the strip it
    /// replaces.
    #[test]
    fn preset_strips_start_fresh_in_the_engine() {
        // The engine strips as `rebuild_engine` builds them, fed by channels 1/2 and writing
        // to 1/2 (there is no audio backend to give them ports).
        let install = |app: &App| {
            let mut cfgs = app.build_cfgs();
            for c in &mut cfgs {
                c.in_ports = Ports { off: 0, n: 2 };
                c.out_ports = Ports { off: 0, n: 2 };
            }
            app.engine.rebuild(cfgs, 48000.0, 64);
        };
        let mut app = default_app();
        app.chans[0].s.sends = vec![model::DB_OFF; 2];
        install(&app);
        // Track 1 at 0 dB: its gain has reached it.
        assert!(engine_out(&app) > 0.4);
        let mut strips: Vec<Strip> = app.chans.iter().map(|c| c.s.clone()).collect();
        strips[0].vol = model::DB_OFF;
        strips[0].name = "Quiet".into();
        // Another input, or it would play on.
        strips[0].input = Input::Mono(0);
        app.apply_preset(
            "P",
            Preset {
                strips,
                maps: Vec::new(),
            },
        );
        install(&app);
        assert_eq!(app.chans[0].s.name, "Quiet");
        // The first block: a strip that carried the old one's gain would fade out from 0 dB.
        let one = vec![0.5f32; 64];
        let mut o1 = vec![0.0f32; 64];
        let mut o2 = vec![0.0f32; 64];
        let mut outs: Vec<&mut [f32]> = vec![&mut o1, &mut o2];
        app.engine
            .engine
            .lock()
            .process(&[one.as_slice(), one.as_slice()], &mut outs, 64, &[]);
        let peak = o1.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert!(peak < 1e-3, "peak {peak}");
    }

    /// Undoing a preset load brings back strips that share their ids with the preset's: they
    /// must not inherit the preset strips' engine state either. Here a silent strip comes
    /// back in place of a loud preset strip: one that carried the preset strip's gain would
    /// fade out from full level instead of staying silent.
    #[test]
    fn strips_brought_back_across_a_preset_start_fresh_in_the_engine() {
        let install = |app: &App| {
            let mut cfgs = app.build_cfgs();
            for c in &mut cfgs {
                c.in_ports = Ports { off: 0, n: 2 };
                c.out_ports = Ports { off: 0, n: 2 };
            }
            app.engine.rebuild(cfgs, 48000.0, 64);
        };
        let first_block = |app: &App| {
            let one = vec![0.5f32; 64];
            let mut o1 = vec![0.0f32; 64];
            let mut o2 = vec![0.0f32; 64];
            let mut outs: Vec<&mut [f32]> = vec![&mut o1, &mut o2];
            app.engine
                .engine
                .lock()
                .process(&[one.as_slice(), one.as_slice()], &mut outs, 64, &[]);
            o1.iter().fold(0.0f32, |m, x| m.max(x.abs()))
        };
        let mut app = default_app();
        app.chans[0].s.sends = vec![model::DB_OFF; 2];
        app.chans[0].s.vol = model::DB_OFF;
        install(&app);
        assert!(engine_out(&app) < 1e-3);
        let mut strips: Vec<Strip> = app.chans.iter().map(|c| c.s.clone()).collect();
        strips[0].vol = 0.0;
        app.apply_preset(
            "P",
            Preset {
                strips,
                maps: Vec::new(),
            },
        );
        tick_until(&mut app, |a| !a.loading);
        install(&app);
        assert!(engine_out(&app) > 0.4, "the preset's strip is loud");
        for _ in 0..2 {
            app.undo_redo(false);
            assert_eq!(app.chans[0].s.vol, model::DB_OFF);
            install(&app);
            let peak = first_block(&app);
            assert!(peak < 1e-3, "peak {peak}");
            app.undo_redo(true);
            assert_eq!(app.chans[0].s.vol, 0.0);
            install(&app);
            assert!(engine_out(&app) > 0.4, "the preset's strip is loud again");
        }
    }

    /// A preset's and the session's plugins load on the loader thread: applying either returns
    /// at once, with the overlay up, and a slot load queued before a preset is dropped.
    #[test]
    fn preset_and_session_plugins_load_off_the_ui_thread() {
        use crate::device::slow;
        for (key, start) in [("preset", false), ("session", true)] {
            let hold = slow::hold(key);
            let mut app = default_app();
            let mut strip = app.chans[0].s.clone();
            strip.plugins = vec![PluginDesc::builtin(&slow::path(key), key)];
            let t = Instant::now();
            if start {
                app.chans[0].s = strip;
                app.request_load(LoadWhy::Start);
            } else {
                app.request_load(LoadWhy::Slots(SlotWhy::Edit));
                app.apply_preset(
                    "Slow",
                    Preset {
                        strips: vec![strip],
                        maps: Vec::new(),
                    },
                );
                assert_eq!(app.core.pending, [LoadWhy::Preset("Slow".into())]);
            }
            app.core.ticks = 2;
            app.poll_loader();
            assert!(t.elapsed() < Duration::from_secs(1), "{key}: waited {:?}", t.elapsed());
            assert!(app.loading && app.core.loader.is_some());
            for _ in 0..200 {
                if slow::started(key) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(slow::started(key), "{key}");
            drop(hold);
            if start {
                // Not installed: the end of a start-up load starts audio, which a test must
                // never do. The loader thread is left to finish.
                for _ in 0..400 {
                    if app.core.loader.as_ref().is_some_and(|l| l.handle.is_finished()) {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                continue;
            }
            tick_until(&mut app, |a| !a.loading);
            assert!(matches!(&app.chans[0].live[0], Live::Dev(d) if d.name == key), "{key}");
        }
    }

    /// Plugins of several strips load at the same time, for a preset and for empty slots alike,
    /// and each ends up in its own slot whatever the order they finish in.
    #[test]
    fn plugins_load_side_by_side_into_their_own_slots() {
        use crate::device::slow;
        for (slots, names) in [
            (false, ["side-a", "side-b-fail", "side-c"]),
            (true, ["slot-a", "slot-b-fail", "slot-c"]),
        ] {
            let mut holds: Vec<_> = names.map(slow::hold).into();
            let mut app = default_app();
            let desc = |i: usize| PluginDesc::builtin(&slow::path(names[i]), names[i]);
            let mut off = desc(0);
            off.enabled = false;
            let mut rack = PluginDesc::rack();
            rack.chains.as_mut().unwrap()[0].plugins = vec![off, desc(1), desc(2)];
            let mut strips: Vec<Strip> = app.chans[..2].iter().map(|c| c.s.clone()).collect();
            strips[0].plugins = vec![desc(0)];
            strips[1].plugins = vec![rack];
            if slots {
                for (c, s) in app.chans.iter_mut().zip(strips) {
                    c.s = s;
                }
                app.chans[0].live = vec![Live::Unloaded];
                app.chans[1].live = vec![Live::Rack(vec![vec![None, None, None]])];
                app.request_load(LoadWhy::Slots(SlotWhy::Edit));
            } else {
                let maps = Vec::new();
                app.apply_preset("Side", Preset { strips, maps });
            }
            // None can finish before all have started.
            tick_until(&mut app, |_| names.iter().all(|n| slow::started(n)));
            assert!(app.loading);
            // The last one first.
            while holds.pop().is_some() {
                std::thread::sleep(Duration::from_millis(30));
            }
            tick_until(&mut app, |a| !a.loading);
            assert!(matches!(&app.chans[0].live[0], Live::Dev(d) if d.name == names[0]));
            let Live::Rack(chains) = &app.chans[1].live[0] else {
                panic!()
            };
            let loaded = |i: usize| chains[0][i].as_ref().map(|d| d.name.as_str());
            assert_eq!([loaded(0), loaded(1), loaded(2)], [None, None, Some(names[2])]);
            assert!(app.missing_plugins.contains(&slow::path(names[1])));
            assert!(app.status.contains(names[1]), "{}", app.status);
        }
    }

    thread_local! {
        /// What [`no_ports`] gives: a test has no backend.
        pub(super) static PORTS: std::cell::Cell<Ports> = const { std::cell::Cell::new(Ports { off: 0, n: 0 }) };
    }

    fn echo(key: &str, state: u8) -> PluginDesc {
        let mut p = PluginDesc::builtin(&crate::device::slow::path(&format!("echo-{key}")), key);
        p.state = model::hex_encode(&[state]);
        p
    }

    fn track(id: u32, plugins: Vec<PluginDesc>) -> Strip {
        let mut s = Strip::new(model::Kind::Track, &format!("T{id}"), 0, 0);
        s.id = id;
        s.input = Input::Stereo(0);
        s.plugins = plugins;
        s
    }

    fn preset(mut strips: Vec<Strip>) -> Preset {
        if strips.last().is_none_or(|s| s.kind != model::Kind::Master) {
            let mut master = Strip::new(model::Kind::Master, "Main", 0, 0);
            master.id = 99;
            strips.push(master);
        }
        Preset {
            strips,
            maps: Vec::new(),
        }
    }

    fn switch(app: &mut App, p: Preset) {
        app.core.ticks = 2;
        app.apply_preset("P", p);
        tick_until(app, |a| !a.loading);
    }

    /// Every live device of the mixer with its description, in strip and list order.
    fn devices(app: &mut App) -> Vec<(PluginDesc, DeviceRef)> {
        let mut v = Vec::new();
        for c in &mut app.chans {
            assert_eq!(c.live.len(), c.s.plugins.len());
            v.extend(
                device::pairs(&mut c.s.plugins, &c.live)
                    .into_iter()
                    .map(|(p, d)| (p.clone(), d.clone())),
            );
        }
        v
    }

    fn kept(before: &[(PluginDesc, DeviceRef)], after: &[(PluginDesc, DeviceRef)]) -> Vec<bool> {
        let same = |d: &DeviceRef| before.iter().any(|(_, b)| std::sync::Arc::ptr_eq(b, d));
        after.iter().map(|(_, d)| same(d)).collect()
    }

    fn as_echo(d: &DeviceRef) -> &crate::device::echo::Echo {
        d.imp.as_any().downcast_ref().unwrap()
    }

    /// A plugin goes on in the preset only with the same state, on a strip that plays the same.
    #[test]
    fn a_preset_goes_on_with_equal_plugins_only() {
        let mut app = default_app();
        let first = vec![echo("a", 50), echo("a", 50), echo("a", 60), echo("b", 50)];
        switch(&mut app, preset(vec![track(1, first)]));
        let before = devices(&mut app);
        // Another id and place, one copy more, another state, a rack around it.
        let mut rack = PluginDesc::rack();
        rack.chains.as_mut().unwrap()[0].plugins = vec![echo("b", 50)];
        let next = vec![
            echo("a", 60),
            echo("a", 50),
            echo("a", 50),
            echo("a", 50),
            echo("b", 51),
            rack,
        ];
        switch(&mut app, preset(vec![track(7, next)]));
        let after = devices(&mut app);
        assert_eq!(kept(&before, &after), [true, true, true, false, false, true]);
        for (i, (p, d)) in after.iter().enumerate() {
            assert_eq!(model::hex_encode(&d.imp.state()), p.state);
            assert!(
                !after[..i].iter().any(|(_, o)| std::sync::Arc::ptr_eq(o, d)),
                "one device twice"
            );
        }

        // The settings it runs with count, not those it was loaded with.
        after[0].1.imp.set_state(&[70]);
        switch(&mut app, preset(vec![track(1, vec![echo("a", 60), echo("a", 70)])]));
        let last = devices(&mut app);
        assert_eq!(kept(&after, &last), [false, true]);

        // What it may still sound of does not move to a strip that plays something else.
        let same = vec![echo("a", 60), echo("a", 70)];
        let change: [fn(&mut Strip); 5] = [
            |s| s.input = Input::Mono(0),
            |s| s.in_dev = "Other".into(),
            |s| s.midi = Some(0),
            |s| s.kind = model::Kind::Return,
            |s| s.active = false,
        ];
        for (i, change) in change.into_iter().enumerate() {
            let before = devices(&mut app);
            let mut s = track(1, same.clone());
            change(&mut s);
            switch(&mut app, preset(vec![s]));
            assert!(!kept(&before, &devices(&mut app)).contains(&true), "change {i}");
            switch(&mut app, preset(vec![track(1, same.clone())]));
        }
        // A MIDI track's plugins may hold notes: they are always new.
        let mut midi = track(1, same);
        midi.midi = Some(0);
        switch(&mut app, preset(vec![midi.clone()]));
        let before = devices(&mut app);
        switch(&mut app, preset(vec![midi]));
        assert_eq!(kept(&before, &devices(&mut app)), [false, false]);
    }

    /// What must be the same for a strip to play on, and what still goes on if it is not.
    #[test]
    fn a_strip_is_whole_only_if_nothing_of_its_sound_changed() {
        let mut app = default_app();
        let mut rack = PluginDesc::rack();
        rack.chains.as_mut().unwrap()[0].plugins = vec![echo("r", 50)];
        let plugins = vec![echo("a", 50), echo("b", 50), rack, echo("c", 50)];
        let mut other = track(2, vec![echo("a", 50)]);
        other.input = Input::Mono(1);
        switch(&mut app, preset(vec![track(1, plugins), other]));
        let saved: Vec<Strip> = app.chans.iter().map(|c| c.s.clone()).collect();
        let keep = |edit: &dyn Fn(&mut Vec<Strip>)| {
            let mut strips = saved.clone();
            edit(&mut strips);
            let mut new: Vec<Channel> = strips.into_iter().map(Channel::new).collect();
            super::super::history::History::default().identify(&mut new);
            let kept = spares::keep(&app.chans, &mut new);
            (kept.whole, kept.single.len())
        };
        assert_eq!(keep(&|_| ()), (vec![(1, 1), (2, 2), (99, 99)], 0));
        fn chain(s: &mut [Strip]) -> &mut model::ChainDesc {
            &mut s[0].plugins[2].chains.as_mut().unwrap()[0]
        }
        // Levels, names and colours are not part of it.
        let looks = |s: &mut Vec<Strip>| {
            (s[0].name, s[0].color, s[0].vol) = ("N".into(), 5, -9.0);
            (chain(s).vol, chain(s).pan) = (-3.0, 0.5);
        };
        assert_eq!(keep(&looks), (vec![(1, 1), (2, 2), (99, 99)], 0));
        // It follows its source, not its id.
        let crossed = |s: &mut Vec<Strip>| {
            (s[0].id, s[1].id) = (2, 1);
            s.swap(0, 1);
        };
        assert_eq!(keep(&crossed), (vec![(1, 2), (2, 1), (99, 99)], 0));
        type Edit<'a> = (&'a dyn Fn(&mut Vec<Strip>), usize);
        let edits: [Edit; 9] = [
            (&|s| s[0].plugins[1].state = "33".into(), 3),
            (&|s| s[0].plugins[1].enabled = false, 3),
            (&|s| s[0].plugins[1].sidechain = Some(2), 4),
            (&|s| s[0].plugins.swap(0, 1), 4),
            (&|s| s[0].plugins[0].name = "Other".into(), 3),
            (&|s| drop(s[0].plugins.pop()), 3),
            (&|s| chain(s).active = false, 3),
            (&|s| chain(s).plugins[0].state = "33".into(), 3),
            // The input of nobody: nothing goes on.
            (&|s| s[0].input = Input::Mono(0), 0),
        ];
        for (i, (edit, single)) in edits.into_iter().enumerate() {
            assert_eq!(keep(edit), (vec![(2, 2), (99, 99)], single), "edit {i}");
        }
        // Inputs exchanged: each track has a plugin for the other.
        let exchanged = |s: &mut Vec<Strip>| (s[0].input, s[1].input) = (s[1].input, s[0].input);
        assert_eq!(keep(&exchanged), (vec![(99, 99)], 2));
        let one_b = |s: &mut Vec<Strip>| {
            exchanged(s);
            (s[0].plugins, s[1].plugins) = (vec![echo("b", 50)], vec![echo("b", 50), echo("x", 50)]);
            // Only the second track may have it, and it does without.
            s[1].plugins[0].enabled = false;
        };
        assert_eq!(keep(&one_b), (vec![(99, 99)], 0));
        // The input of the other track, which has one plugin of these.
        let both = |s: &mut Vec<Strip>| {
            s[0].input = Input::Mono(1);
            s.remove(1);
        };
        assert_eq!(keep(&both), (vec![(99, 99)], 1));
    }

    /// A plugin that goes on in a strip that is not whole sounds of nothing from before.
    #[test]
    fn a_plugin_that_changes_its_place_starts_clean() {
        PORTS.set(Ports { off: 0, n: 2 });
        let mut app = default_app();
        switch(&mut app, preset(vec![track(1, vec![echo("a", 50)])]));
        listen(&app, 0, 60);
        let before = devices(&mut app);
        let sounds = |d: &DeviceRef| as_echo(d).past.lock().iter().any(|x| *x != 0.0);
        assert!(sounds(&before[0].1));
        switch(&mut app, preset(vec![track(1, vec![echo("a", 50), echo("b", 50)])]));
        let after = devices(&mut app);
        assert_eq!(kept(&before, &after), [true, false]);
        assert!(!sounds(&after[0].1));
    }

    /// A plugin in trouble never goes on, and one that hangs holds up nothing but its own wait.
    /// On macOS plugins run on the window's own thread: one that hangs there has stopped the
    /// window already, so that part is for Linux.
    #[test]
    fn a_preset_loads_plugins_in_trouble_again() {
        let hangs = cfg!(target_os = "linux");
        let mut app = default_app();
        let strips = || preset(vec![track(1, ["a", "b", "c", "d"].map(|k| echo(k, 50)).into())]);
        switch(&mut app, strips());
        let before = devices(&mut app);
        as_echo(&before[0].1).hangs.store(hangs, Ordering::Relaxed);
        as_echo(&before[1].1).crashed.store(true, Ordering::Relaxed);
        before[2].1.invalid.blocks.store(1, Ordering::Relaxed);
        switch(&mut app, strips());
        assert_eq!(
            as_echo(&before[0].1).hangs.load(Ordering::Relaxed),
            hangs,
            "waited for the hung one"
        );
        // Without the hang the first is as sound as the last.
        assert_eq!(kept(&before, &devices(&mut app)), [!hangs, false, false, true]);
    }

    /// The output of the next `blocks` blocks of the engine as the app left it.
    fn listen(app: &App, from: usize, blocks: usize) -> Vec<f32> {
        let mut engine = app.engine.engine.lock();
        let mut all = Vec::new();
        for k in from..from + blocks {
            let wave = |f: f32| -> Vec<f32> { (0..64).map(|i| ((k * 64 + i) as f32 * f).sin() * 0.3).collect() };
            let (a, b) = (wave(0.05), wave(0.11));
            let (mut l, mut r) = (vec![0.0f32; 64], vec![0.0f32; 64]);
            engine.process(&[&a, &b], &mut [&mut l, &mut r], 64, &[]);
            all.extend(l);
            all.extend(r);
        }
        all
    }

    /// A strip whose plugins all go on plays on without a gap, whatever the other strips wait
    /// for. One that keeps only some of them is silent until it has the others too.
    #[test]
    fn a_preset_strip_with_all_its_plugins_plays_on() {
        PORTS.set(Ports { off: 0, n: 2 });
        let chain = || vec![echo("on", 50), PluginDesc::builtin(model::BUILTIN_LIMITER, "Limiter")];
        let mut app = default_app();
        switch(
            &mut app,
            preset(vec![track(1, chain()), track(2, vec![echo("part", 50)])]),
        );
        let saved: Vec<Strip> = {
            app.sync_plugin_states();
            app.chans.iter().map(|c| c.s.clone()).collect()
        };
        listen(&app, 0, 60);
        // What it sounds like without a switch, with the second track off.
        let mut twin = default_app();
        let mut alone = saved.clone();
        alone[1].active = false;
        switch(&mut twin, preset(alone));
        listen(&twin, 0, 60);

        let hold = crate::device::slow::hold("echo-new");
        let mut next = saved;
        next[0].name = "Other name".into();
        next[1].plugins.push(echo("new", 50));
        app.apply_preset("P", preset(next));
        assert!(app.loading);
        assert_eq!(listen(&app, 60, 5), listen(&twin, 60, 5), "the first track has a gap");
        for k in 0..5 {
            app.tick();
            assert_eq!(listen(&app, 65 + k, 1), listen(&twin, 65 + k, 1), "the second is heard");
        }
        assert!(app.loading);
        drop(hold);
        tick_until(&mut app, |a| !a.loading);
        assert_ne!(listen(&app, 70, 20), listen(&twin, 70, 20));
    }

    /// Undo after a switch brings back the settings the old preset had, also of a plugin that
    /// went on and was changed since; and a switch while another one loads ends as asked.
    #[test]
    fn undo_and_a_second_switch_around_kept_plugins() {
        let mut app = default_app();
        app.begin_edits();
        switch(&mut app, preset(vec![track(1, vec![echo("u", 50)])]));
        let first = devices(&mut app);
        switch(&mut app, preset(vec![track(1, vec![echo("u", 50), echo("v", 50)])]));
        let second = devices(&mut app);
        assert_eq!(kept(&first, &second), [true, false]);
        second[0].1.imp.set_state(&[80]);
        app.undo_redo(false);
        tick_until(&mut app, |a| !a.loading);
        let undone = devices(&mut app);
        assert_eq!(undone.len(), 1);
        assert_eq!(undone[0].1.imp.state(), [50]);
        app.undo_redo(true);
        tick_until(&mut app, |a| !a.loading);
        let states: Vec<_> = devices(&mut app).iter().map(|(_, d)| d.imp.state()).collect();
        assert_eq!(states, [[80], [50]]);

        let hold = crate::device::slow::hold("echo-w");
        app.apply_preset("Q", preset(vec![track(1, vec![echo("v", 50), echo("w", 50)])]));
        app.tick();
        assert!(app.loading);
        app.apply_preset("R", preset(vec![track(1, vec![echo("v", 50), echo("u", 80)])]));
        drop(hold);
        tick_until(&mut app, |a| !a.loading);
        assert_eq!(app.sess.preset, "R");
        let states: Vec<_> = devices(&mut app)
            .iter()
            .map(|(p, d)| (p.name.clone(), d.imp.state()))
            .collect();
        assert_eq!(states, [("v".to_string(), vec![50]), ("u".to_string(), vec![80])]);
        app.undo_redo(false);
        tick_until(&mut app, |a| !a.loading);
        let states: Vec<_> = devices(&mut app).iter().map(|(_, d)| d.imp.state()).collect();
        assert_eq!(states, [[80], [50]]);
    }

    /// A plugin that goes on finds its slot even if strips move while an earlier load still runs.
    #[test]
    fn a_kept_plugin_finds_its_slot_after_a_move() {
        let mut app = default_app();
        switch(&mut app, preset(vec![track(1, vec![echo("m", 50)])]));
        let before = devices(&mut app);
        let hold = crate::device::slow::hold("echo-hold");
        app.apply_preset("P", preset(vec![track(1, vec![]), track(2, vec![echo("hold", 50)])]));
        app.chans[0].s.plugins = vec![before[0].0.clone()];
        app.chans[0].live = vec![Live::Dev(before[0].1.clone())];
        let next = vec![
            track(1, vec![echo("m", 50), echo("x", 50)]),
            track(2, vec![echo("n", 50)]),
        ];
        app.apply_preset("Q", preset(next));
        app.chans.swap(0, 1);
        drop(hold);
        tick_until(&mut app, |a| !a.loading);
        let after = devices(&mut app);
        assert!(after.iter().all(|(p, d)| p.path == d.path));
        assert_eq!(kept(&before, &after), [false, true, false]);
    }

    /// Random mixers one after the other: each is the same, to the sample, as when all its
    /// devices are loaded again.
    #[test]
    fn random_presets_are_the_same_as_after_a_full_load() {
        // It takes long enough for an autosave.
        if isolated_home().is_none() {
            return;
        }
        let mut rng = 1u32;
        let mut pick = move |n: u32| {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (rng >> 16) % n
        };
        let mut random = || {
            let returns = pick(3) as usize;
            let mut strips = Vec::new();
            let device = |pick: &mut dyn FnMut(u32) -> u32| {
                let mut p = if pick(4) == 0 {
                    PluginDesc::builtin(model::BUILTIN_LIMITER, "Limiter")
                } else {
                    echo(["a", "b"][pick(2) as usize], [30, 40][pick(2) as usize])
                };
                p.enabled = pick(5) != 0;
                p.sidechain = (pick(5) == 0).then(|| pick(4));
                p
            };
            let tracks = 1 + pick(4) as usize;
            for i in 0..tracks + returns + 1 {
                let kind = match i {
                    0 if tracks > 1 && pick(2) == 0 => model::Kind::Group,
                    _ if i < tracks => model::Kind::Track,
                    _ if i < tracks + returns => model::Kind::Return,
                    _ => model::Kind::Master,
                };
                let mut s = Strip::new(kind, &format!("S{i}"), i, returns);
                s.id = 1 + i as u32;
                s.input = [Input::Stereo(0), Input::Stereo(0), Input::Mono(1), Input::None][pick(4) as usize];
                s.vol = -(pick(12) as f32);
                s.pan = pick(3) as f32 / 2.0 - 0.5;
                s.active = kind == model::Kind::Master || pick(6) != 0;
                s.solo = pick(8) == 0;
                s.pre = pick(2) == 0;
                s.sends.iter_mut().for_each(|v| *v = -(pick(70) as f32));
                if i > 0
                    && kind == model::Kind::Track
                    && strips.first().is_some_and(|g: &Strip| g.kind == model::Kind::Group)
                {
                    s.parent = pick(2);
                }
                s.plugins = (0..pick(4)).map(|_| device(&mut pick)).collect();
                if pick(3) == 0 {
                    let mut rack = PluginDesc::rack();
                    let chains = rack.chains.as_mut().unwrap();
                    chains[0].plugins = (0..pick(3)).map(|_| device(&mut pick)).collect();
                    chains.push(chains[0].clone());
                    chains[1].active = pick(3) != 0;
                    chains[1].vol = -(pick(9) as f32);
                    rack.enabled = pick(4) != 0;
                    s.plugins.push(rack);
                }
                strips.push(s);
            }
            let maps = vec![Map {
                msg: [0xB0, 1],
                target: Target::Vol(1 + pick(6)),
                min: 0.0,
                max: 1.0,
            }];
            Preset { strips, maps }
        };
        PORTS.set(Ports { off: 0, n: 2 });
        // The mixer from its start, as if nothing had played in it before.
        let sound = |app: &mut App, blocks: usize| {
            for (_, d) in devices(app) {
                d.imp.prepare(48000.0, 64);
            }
            app.engine.replace(app.build_cfgs(), &[], 48000.0, 64);
            listen(app, 0, blocks)
        };
        let shape = |app: &mut App| {
            app.sync_plugin_states();
            let live = |l: &Live| match l {
                Live::Dev(d) => format!("{}{}", d.name, d.is_on()),
                Live::Rack(c) => format!(
                    "{:?}",
                    c.iter()
                        .map(|c| c.iter().map(Option::is_some).collect::<Vec<_>>())
                        .collect::<Vec<_>>()
                ),
                Live::Unloaded => "off".into(),
                Live::Missing(e) => e.clone(),
            };
            let live: Vec<Vec<String>> = app.chans.iter().map(|c| c.live.iter().map(live).collect()).collect();
            let mut session = app.sess.clone();
            session.strips = app.chans.iter().map(|c| c.s.clone()).collect();
            (serde_json::to_value(session).unwrap(), live)
        };
        let mut app = default_app();
        let mut went_on = 0;
        for round in 0..200 {
            let p = random();
            let before = devices_or_none(&mut app);
            switch(&mut app, p.clone());
            went_on += kept(&before, &devices(&mut app)).iter().filter(|k| **k).count();
            let mut full = default_app();
            switch(&mut full, p.clone());
            assert_eq!(shape(&mut app), shape(&mut full), "round {round}");
            assert_eq!(app.status, full.status);
            let (a, b) = (sound(&mut app, 20), sound(&mut full, 20));
            assert!(a == b, "round {round} sounds different");
            // The same preset once more, while it plays: nobody can hear that.
            let again = Preset {
                strips: app.chans.iter().map(|c| c.s.clone()).collect(),
                maps: p.maps,
            };
            app.apply_preset("P", again);
            assert!(!app.loading, "round {round}");
            assert!(listen(&app, 20, 20) == listen(&full, 20, 20), "round {round} has a gap");
        }
        assert!(went_on > 60, "only {went_on} plugins went on");
    }

    /// [`devices`], none for the default session, whose lists are not loaded.
    fn devices_or_none(app: &mut App) -> Vec<(PluginDesc, DeviceRef)> {
        let loaded = app.chans.iter().all(|c| c.live.len() == c.s.plugins.len());
        if loaded { devices(app) } else { Vec::new() }
    }
}
