//! Separate test binary so the counting allocator only affects these checks.
use bubbleton::{
    builtin,
    device::{DevKind, Device, DeviceRef, Processor},
    engine::{EngineHandle, Meter, Ports, Slot, StripCfg},
    model::{BUILTIN_CLEAR, Input, Kind, Out, PluginDesc},
};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    any::Any,
    cell::Cell,
    sync::{Arc, atomic::AtomicBool},
};

thread_local! {
    static COUNT: Cell<Option<usize>> = const { Cell::new(None) };
}

fn count() {
    let _ = COUNT.try_with(|v| {
        if let Some(n) = v.get() {
            v.set(Some(n + 1));
        }
    });
}

struct Counter;

// SAFETY: all requests are forwarded unmodified to the system allocator.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        count();
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static COUNTER: Counter = Counter;

#[test]
fn process_never_allocates_or_frees() {
    for &sr in &[44_100.0_f64, 48_000.0, 96_000.0] {
        for &block in &[64usize, 128, 256, 512] {
            for &amount in &[0.0_f32, 50.0, 100.0] {
                let (_, dev) = builtin::create(BUILTIN_CLEAR).unwrap();
                dev.prepare(sr, block);
                dev.params()[0].set(amount);
                let mut l = vec![0.0_f32; block];
                let mut r = vec![0.0_f32; block];
                for iter in 0..24u32 {
                    for i in 0..block {
                        let mut seed = iter
                            .wrapping_mul(1_664_525)
                            .wrapping_add((i as u32).wrapping_mul(1_013_904_223))
                            .wrapping_add(1);
                        seed ^= seed >> 13;
                        seed = seed.wrapping_mul(0x5bd1_e995);
                        let x = ((seed >> 8) & 0xffff) as f32 / 32_768.0 - 1.0;
                        l[i] = 0.15 * x;
                        r[i] = -0.12 * x;
                    }
                    COUNT.set(Some(0));
                    dev.process(&mut l, &mut r);
                    let used = COUNT.replace(None);
                    assert_eq!(used, Some(0), "sr {sr}, block {block}, amount {amount}, iter {iter}");
                }
            }
        }
    }
}

/// Exposes a resolved sidechain key on both outputs.
struct Monitor;

impl Processor for Monitor {
    fn prepare(&self, _: f64, _: usize) {}
    fn process(&self, l: &mut [f32], r: &mut [f32]) {
        l.fill(0.0);
        r.fill(0.0);
    }
    fn process_with_sidechain(&self, l: &mut [f32], r: &mut [f32], sc: Option<(&[f32], &[f32])>) {
        if let Some((sl, sr)) = sc {
            l.copy_from_slice(sl);
            r.copy_from_slice(sr);
        } else {
            l.fill(0.0);
            r.fill(0.0);
        }
    }
    fn has_sidechain(&self) -> bool {
        true
    }
    fn state(&self) -> Vec<u8> {
        Vec::new()
    }
    fn set_state(&self, _: &[u8]) {}
    fn as_any(&self) -> &dyn Any {
        self
    }
}

fn monitor() -> DeviceRef {
    Arc::new(Device {
        path: String::new(),
        cid: String::new(),
        name: String::new(),
        kind: DevKind::Utility,
        enabled: AtomicBool::new(true),
        busy_ns: Default::default(),
        invalid: Default::default(),
        imp: Box::new(Monitor),
    })
}

fn cfg(id: u32, kind: Kind) -> StripCfg {
    StripCfg {
        id,
        kind,
        parent: 0,
        input: if kind == Kind::Track {
            Input::Stereo(0)
        } else {
            Input::None
        },
        in_ports: Ports { off: 0, n: 2 },
        out: if kind == Kind::Master {
            Out::Ext(Input::Stereo(0))
        } else {
            Out::Master
        },
        out_ports: Ports { off: 0, n: 2 },
        vol: 0.0,
        pan: 0.0,
        sends: Vec::new(),
        active: true,
        solo: false,
        pre: false,
        midi: None,
        slots: Vec::new(),
        ready: true,
        meter: Arc::new(Meter::default()),
    }
}

/// Runs an impulse through an engine and returns its stereo output.
fn impulse_output(handle: &EngineHandle, frames: usize) -> (Vec<f32>, Vec<f32>) {
    let zeros = vec![0.0_f32; 256];
    let mut out_l = vec![0.0_f32; frames];
    let mut out_r = vec![0.0_f32; frames];
    {
        let mut engine = handle.engine.lock();
        let ins = [zeros.as_slice(), zeros.as_slice()];
        let mut outs = [out_l.as_mut_slice(), out_r.as_mut_slice()];
        engine.process(&ins, &mut outs, zeros.len(), &[]);
    }
    let mut input_l = vec![0.0_f32; frames];
    let mut input_r = vec![0.0_f32; frames];
    input_l[3] = 0.25;
    input_r[3] = -0.25;
    let mut out_l = vec![0.0_f32; frames];
    let mut out_r = vec![0.0_f32; frames];
    {
        let mut engine = handle.engine.lock();
        let ins = [input_l.as_slice(), input_r.as_slice()];
        let mut outs = [out_l.as_mut_slice(), out_r.as_mut_slice()];
        engine.process(&ins, &mut outs, frames, &[]);
    }
    (out_l, out_r)
}

#[test]
fn clear_through_engine_aligns_dry_parallel_key_with_clear_output() {
    const SR: f64 = 48_000.0;
    const MAX_BLOCK: usize = 128;
    const FRAMES: usize = 1024;
    const AT: usize = 3 + 480;
    let clear = bubbleton::device::load(&PluginDesc::builtin(BUILTIN_CLEAR, "RL-Clear"), SR, MAX_BLOCK).unwrap();
    assert_eq!(clear.imp.latency_samples(), 480);
    clear.imp.params()[0].set(0.0);

    // The track with RL-Clear itself produces the dry impulse delayed by its latency.
    let mut clear_track = cfg(1, Kind::Track);
    clear_track.slots = vec![Slot::Dev(clear.clone())];
    let mut dry_source = cfg(2, Kind::Track);
    dry_source.out = Out::SendsOnly;
    let handle = EngineHandle::new();
    handle.rebuild(vec![clear_track, dry_source, cfg(3, Kind::Master)], SR, MAX_BLOCK);
    let (out_l, out_r) = impulse_output(&handle, FRAMES);
    assert_eq!(out_l[AT], 0.25);
    assert_eq!(out_r[AT], -0.25);
    assert!(out_l.iter().enumerate().all(|(i, &v)| i == AT || v == 0.0));
    assert!(out_r.iter().enumerate().all(|(i, &v)| i == AT || v == 0.0));

    // A device after RL-Clear listening to a dry parallel track gets its key delayed by the
    // same latency, so the dry track stays aligned with the delayed output.
    let mut clear_track = cfg(1, Kind::Track);
    clear_track.slots = vec![
        Slot::Dev(clear),
        Slot::Sidechain {
            dev: Some(monitor()),
            source: 2,
        },
    ];
    let mut dry_source = cfg(2, Kind::Track);
    dry_source.out = Out::SendsOnly;
    let handle = EngineHandle::new();
    handle.rebuild(vec![clear_track, dry_source, cfg(3, Kind::Master)], SR, MAX_BLOCK);
    let (out_l, out_r) = impulse_output(&handle, FRAMES);
    assert_eq!(out_l[AT], 0.25);
    assert_eq!(out_r[AT], -0.25);
    assert!(out_l.iter().enumerate().all(|(i, &v)| i == AT || v == 0.0));
    assert!(out_r.iter().enumerate().all(|(i, &v)| i == AT || v == 0.0));
}
