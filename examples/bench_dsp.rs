//! Offline deterministic DSP block benchmark (48 kHz, 256 frames, zero PipeWire).
//! Prints one TSV line per built-in device for `tools/bench-dsp.sh` interleaved ABBA comparisons.
use bubbleton::builtin;
use bubbleton::model::{
    BUILTIN_2A, BUILTIN_8, BUILTIN_CLEAR, BUILTIN_EQ, BUILTIN_GATE, BUILTIN_LIMITER, BUILTIN_UTILITY, BUILTIN_VOICE,
};
use std::hint::black_box;
use std::time::Instant;

const SR: f64 = 48_000.0;
const BLOCK: usize = 256;
const PERIOD_US: f64 = (BLOCK as f64 / SR) * 1_000_000.0;

const DEVICES: &[(&str, &str)] = &[
    ("RL-EQ", BUILTIN_EQ),
    ("RL-Clear", BUILTIN_CLEAR),
    ("RL-8", BUILTIN_8),
    ("RL-2A", BUILTIN_2A),
    ("Voice Cleaner", BUILTIN_VOICE),
    ("Adaptive Gate", BUILTIN_GATE),
    ("Limiter", BUILTIN_LIMITER),
    ("Utility", BUILTIN_UTILITY),
];

fn make_signal(len: usize) -> (Vec<f32>, Vec<f32>) {
    let mut l = Vec::with_capacity(len);
    let mut r = Vec::with_capacity(len);
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    for i in 0..len {
        let t = i as f64 / SR;
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let noise = ((rng >> 40) as f32 / ((1u32 << 24) as f32) - 0.5) * 0.04;
        let voice = (2.0 * std::f64::consts::PI * 140.0 * t).sin() as f32 * 0.25
            + (2.0 * std::f64::consts::PI * 420.0 * t).sin() as f32 * 0.12
            + (2.0 * std::f64::consts::PI * 2400.0 * t).sin() as f32 * 0.05;
        let env = 0.5 + 0.5 * (2.0 * std::f64::consts::PI * 3.0 * t).sin() as f32;
        l.push(voice * env + noise);
        r.push(voice * env * 0.96 - noise);
    }
    (l, r)
}

fn bench_device(label: &str, path: &str, blocks: usize, runs: usize, src_l: &[f32], src_r: &[f32]) {
    let (_, dev) = builtin::create(path).expect("known built-in device");
    dev.prepare(SR, BLOCK);
    let mut l = vec![0.0f32; BLOCK];
    let mut r = vec![0.0f32; BLOCK];

    // Warm up caches and internal buffers.
    for b in 0..128 {
        let off = (b * BLOCK) % (src_l.len() - BLOCK);
        l.copy_from_slice(&src_l[off..off + BLOCK]);
        r.copy_from_slice(&src_r[off..off + BLOCK]);
        dev.process(&mut l, &mut r);
    }

    let mut run_us = Vec::with_capacity(runs);
    let mut block_p99s = Vec::with_capacity(runs);
    let mut checksum = 0.0f64;

    for _ in 0..runs {
        let mut block_ns = Vec::with_capacity(blocks);
        let t_run = Instant::now();
        for b in 0..blocks {
            let off = (b * BLOCK) % (src_l.len() - BLOCK);
            l.copy_from_slice(&src_l[off..off + BLOCK]);
            r.copy_from_slice(&src_r[off..off + BLOCK]);
            let t0 = Instant::now();
            dev.process(black_box(&mut l), black_box(&mut r));
            block_ns.push(t0.elapsed().as_nanos() as u64);
            checksum += f64::from(l[0]) + f64::from(r[BLOCK - 1]);
        }
        let elapsed_us = t_run.elapsed().as_secs_f64() * 1_000_000.0 / blocks as f64;
        run_us.push(elapsed_us);
        block_ns.sort_unstable();
        let idx = ((block_ns.len() * 99) / 100).min(block_ns.len().saturating_sub(1));
        block_p99s.push(block_ns[idx] as f64 / 1000.0);
    }

    run_us.sort_by(f64::total_cmp);
    block_p99s.sort_by(f64::total_cmp);
    let mid = run_us.len() / 2;
    let median_us = run_us[mid];
    let p99_us = block_p99s[mid];
    let spread_pct = if median_us > 0.0 {
        ((run_us[run_us.len() - 1] - run_us[0]) / median_us) * 100.0
    } else {
        0.0
    };
    let budget_pct = (median_us / PERIOD_US) * 100.0;
    println!(
        "{label}\t{median_us:.3}\t{p99_us:.3}\t{spread_pct:.2}\t{budget_pct:.3}\t{:.6}",
        black_box(checksum)
    );
}

fn main() {
    let mut filter: Option<String> = None;
    let mut blocks: usize = 2000;
    let mut runs: usize = 7;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--device" => filter = args.next(),
            "--blocks" => {
                if let Some(v) = args.next() {
                    blocks = v.parse().expect("integer --blocks");
                }
            }
            "--runs" => {
                if let Some(v) = args.next() {
                    runs = v.parse().expect("integer --runs");
                }
            }
            other => {
                eprintln!("usage: bench_dsp [--device NAME] [--blocks N] [--runs R] (got {other})");
                std::process::exit(2);
            }
        }
    }

    let (src_l, src_r) = make_signal(BLOCK * 64);
    println!("device\tmedian_us\tp99_us\tspread_pct\tbudget_pct\tchecksum");
    for &(label, path) in DEVICES {
        if filter
            .as_ref()
            .is_some_and(|f| !label.to_ascii_lowercase().contains(&f.to_ascii_lowercase()))
        {
            continue;
        }
        bench_device(label, path, blocks, runs, &src_l, &src_r);
    }
}
