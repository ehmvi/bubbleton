//! Loads several plugins at once. Only plugins in processes of their own load side by side, and
//! of those only plugins of different vendors: two of one vendor may share licence or settings
//! files, and all Windows plugins of yabridge share a Wine prefix. Built-ins and plugins loaded
//! into this process still load one after another.
use crate::device::{self, DeviceRef};
use crate::model::PluginDesc;
use parking_lot::{Condvar, Mutex};
use std::collections::HashSet;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Most plugins loading at once.
const WIDTH: usize = 4;

/// Loads every description, starting them in order. The results are in the order of `descs`. A
/// plugin that panics while loading leaves the others to load.
pub fn load(descs: &[&PluginDesc], sr: f64, max_block: usize) -> Vec<Result<DeviceRef, String>> {
    let results: Vec<_> = descs.iter().map(|_| Mutex::new(None)).collect();
    load_each(descs, sr, max_block, &|i, loaded| *results[i].lock() = Some(loaded));
    let missed = || Err("Could not load".into());
    results
        .into_iter()
        .map(|r| r.into_inner().unwrap_or_else(missed))
        .collect()
}

/// [`load`] that hands each result to `done` with its index as soon as it is there, on the thread
/// that loaded it.
pub fn load_each(
    descs: &[&PluginDesc],
    sr: f64,
    max_block: usize,
    done: &(dyn Fn(usize, Result<DeviceRef, String>) + Sync),
) {
    let families: Vec<String> = descs.iter().map(|d| family(&d.path)).collect();
    run(&families, width(), &|i| {
        let loaded = catch_unwind(AssertUnwindSafe(|| device::load(descs[i], sr, max_block)));
        done(i, loaded.unwrap_or_else(|_| Err("Could not load".into())));
    });
}

/// One processor stays free for the audio that may be running, but never less than two loads, so
/// that one hung plugin does not hold up the others.
fn width() -> usize {
    if cfg!(test) {
        return WIDTH;
    }
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    cpus.saturating_sub(1).clamp(2, WIDTH)
}

/// Plugins of one family never load at the same time.
fn family(path: &str) -> String {
    if isolated(path) { vendor(path) } else { String::new() }
}

fn isolated(path: &str) -> bool {
    #[cfg(test)]
    if path.starts_with(device::slow::PREFIX) {
        return true;
    }
    #[cfg(target_os = "linux")]
    let enabled = super::isolated::enabled();
    #[cfg(not(target_os = "linux"))]
    let enabled = false;
    enabled && !device::is_builtin(path)
}

/// The best guess at the vendor from the path alone: the folder below the plugin folder
/// (`~/.vst3/Vendor/Plugin.vst3`), or the plugin itself when it lies directly in there. Outside
/// the usual plugin folders it is the folder the plugin is in.
fn vendor(path: &str) -> String {
    let parts: Vec<String> = path
        .split('/')
        .filter(|p| !p.is_empty())
        .map(str::to_lowercase)
        .collect();
    let Some((file, folders)) = parts.split_last() else {
        return String::new();
    };
    if folders.iter().any(|p| p == "yabridge") {
        return "yabridge".into();
    }
    let is_root = |p: &String| matches!(p.trim_start_matches('.'), "clap" | "vst" | "vst3" | "lxvst");
    // The CLAP and the VST3 of one plugin are one family too.
    let stem = || file.rsplit_once('.').map_or(file.as_str(), |(stem, _)| stem);
    match folders.iter().rposition(is_root) {
        Some(root) => folders.get(root + 1).map_or_else(stem, String::as_str),
        None => folders.last().map_or_else(stem, String::as_str),
    }
    .to_string()
}

#[derive(Default)]
struct Queue {
    started: Vec<bool>,
    busy: HashSet<String>,
}

/// Calls `work` once for each index of `families`, on at most `width` threads, this one
/// included. Indices start in order, but one whose family is at work lets others go first.
fn run(families: &[String], width: usize, work: &(dyn Fn(usize) + Sync)) {
    let queue = Mutex::new(Queue {
        started: vec![false; families.len()],
        ..Queue::default()
    });
    let done = Condvar::new();
    let worker = || {
        let mut q = queue.lock();
        while q.started.contains(&false) {
            let free = (0..families.len()).find(|&i| !q.started[i] && !q.busy.contains(&families[i]));
            let Some(i) = free else {
                done.wait(&mut q);
                continue;
            };
            q.started[i] = true;
            q.busy.insert(families[i].clone());
            drop(q);
            work(i);
            q = queue.lock();
            q.busy.remove(&families[i]);
            done.notify_all();
        }
    };
    let distinct = families.iter().collect::<HashSet<_>>().len();
    std::thread::scope(|s| {
        for _ in 1..width.min(distinct) {
            // Without another thread this one does all the work.
            let thread = std::thread::Builder::new().name("plugin loader".into());
            if thread.spawn_scoped(s, worker).is_err() {
                break;
            }
        }
        worker();
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    fn names(families: &[&str]) -> Vec<String> {
        families.iter().map(|f| f.to_string()).collect()
    }

    #[test]
    fn different_families_run_together_and_no_more_than_the_width() {
        let families = names(&["a", "b", "c", "d", "e", "f", "g", "h", "i"]);
        // Each group of three can only pass when all three are at work.
        let meet = Barrier::new(3);
        let (now, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        run(&families, 3, &|_| {
            most.fetch_max(now.fetch_add(1, SeqCst) + 1, SeqCst);
            meet.wait();
            now.fetch_sub(1, SeqCst);
        });
        assert_eq!(most.into_inner(), 3);
    }

    #[test]
    fn one_family_runs_in_order_and_alone_while_others_overtake() {
        let families = names(&["a", "a", "b", "a", "b"]);
        let busy = [AtomicUsize::new(0), AtomicUsize::new(0)];
        let (order, together) = (Mutex::new(Vec::new()), AtomicUsize::new(0));
        // The first of "a" ends only once "b" has overtaken the second.
        let b_done = Barrier::new(2);
        run(&families, 4, &|i| {
            let mine = &busy[usize::from(families[i] == "b")];
            together.fetch_add(mine.fetch_add(1, SeqCst), SeqCst);
            order.lock().push(i);
            if i == 0 || i == 4 {
                b_done.wait();
            }
            mine.fetch_sub(1, SeqCst);
        });
        assert_eq!(together.into_inner(), 0, "two of a family at once");
        let order = order.into_inner();
        let of = |family: &str| -> Vec<usize> { order.iter().copied().filter(|&i| families[i] == family).collect() };
        assert_eq!(of("a"), [0, 1, 3]);
        assert_eq!(of("b"), [2, 4]);
    }

    #[test]
    fn one_family_stays_on_the_calling_thread() {
        let me = std::thread::current().id();
        run(&names(&["", "", ""]), 4, &|_| {
            assert_eq!(std::thread::current().id(), me);
        });
        run(&[], 4, &|_| panic!("nothing to do"));
    }

    #[test]
    fn plugins_that_may_share_files_are_one_family() {
        for (path, family) in [
            ("/home/a/.vst3/Acme/Comp.vst3", "acme"),
            ("/home/a/.clap/ACME/Sub/Verb.clap", "acme"),
            ("/usr/lib/clap/ZamEQ2.clap", "zameq2"),
            ("/usr/lib/vst3/ZamEQ2.vst3", "zameq2"),
            ("/home/a/.vst3/yabridge/Acme/Comp.vst3", "yabridge"),
            ("/home/a/.vst/yabridge/Other.so", "yabridge"),
            ("/opt/tools/Some Synth.so", "tools"),
            ("/home/a/.vst/Größe/リバーブ.so", "größe"),
            ("Loose.so", "loose"),
            ("", ""),
        ] {
            assert_eq!(vendor(path), family, "{path}");
        }
        assert_eq!(self::family(crate::model::BUILTIN_LIMITER), "");
    }
}
