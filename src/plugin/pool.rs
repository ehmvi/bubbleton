//! Loads several plugins at once. Only plugins in processes of their own load side by side, and
//! of those only plugins known to be from different vendors: two of one vendor may share licence
//! or settings files, and all Windows plugins behind yabridge share a Wine prefix. Built-ins and
//! plugins loaded into this process still load one after another.
use crate::device::{self, DeviceRef};
use crate::model::PluginDesc;
use parking_lot::{Condvar, Mutex};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::time::{Duration, Instant};

/// Most plugins loading at once.
const WIDTH: usize = 4;
/// A plugin that loads for longer than this mostly waits, or hangs. It no longer counts for the
/// width, so that it does not hold up the others.
const SLOW: Duration = Duration::from_secs(1);
/// How long a plugin of an unknown vendor and any other keep out of each other's way. A hung one
/// must not hold up the others for a mere doubt.
const DOUBT: Duration = Duration::from_secs(3);
/// Plugins that surely share files never load together.
const ALWAYS: Duration = Duration::MAX;
/// Threads at most, those with slow plugins included.
const THREADS: usize = 2 * WIDTH;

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
    let families: Vec<Family> = descs.iter().map(|d| Family::of(d)).collect();
    let turns = |a: usize, b: usize| families[a].turns(&families[b]);
    run(descs.len(), &turns, width(), SLOW, &|i| {
        let loaded = catch_unwind(AssertUnwindSafe(|| device::load(descs[i], sr, max_block)));
        done(i, loaded.unwrap_or_else(|_| Err("Could not load".into())));
    });
}

/// One processor stays free for the audio that may be running.
fn width() -> usize {
    if cfg!(test) {
        return WIDTH;
    }
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    cpus.saturating_sub(1).clamp(1, WIDTH)
}

/// What decides which plugins must not load at the same time.
#[derive(Debug, PartialEq)]
enum Family {
    /// Loads into this process.
    Local,
    /// Runs in Wine.
    Wine,
    /// Names of the vendor, in lower-case letters and digits.
    Vendor(Vec<String>),
    /// Lies loose in a plugin folder, and nothing tells its vendor. With its path.
    Unknown(String),
}

impl Family {
    fn of(desc: &PluginDesc) -> Family {
        if !isolated(&desc.path) {
            return Family::Local;
        }
        #[cfg(test)]
        if desc.path.starts_with(device::slow::PREFIX) {
            return Family::Vendor(vec![desc.path.clone()]);
        }
        let path = Path::new(&desc.path);
        if in_wine(path) {
            return Family::Wine;
        }
        let names = [
            vendor_folder(&desc.path).map(str::to_string),
            clap_vendor(&desc.cid).map(str::to_string),
            module_vendor(path),
        ];
        let plain = |s: String| {
            s.chars()
                .filter(|c| c.is_alphanumeric())
                .flat_map(char::to_lowercase)
                .collect()
        };
        let names: Vec<String> = names
            .into_iter()
            .flatten()
            .map(plain)
            .filter(|s: &String| !s.is_empty())
            .collect();
        if names.is_empty() {
            Family::Unknown(desc.path.clone())
        } else {
            Family::Vendor(names)
        }
    }

    /// For how long one must wait while the other loads: `None` if they share no files.
    fn turns(&self, other: &Family) -> Option<Duration> {
        let same = match (self, other) {
            (Family::Local, _) | (_, Family::Local) | (Family::Wine, _) | (_, Family::Wine) => self == other,
            (Family::Unknown(a), Family::Unknown(b)) if a == b => true,
            (Family::Unknown(_), _) | (_, Family::Unknown(_)) => return Some(DOUBT),
            // "Acme" and "Acme Audio" are one vendor.
            (Family::Vendor(a), Family::Vendor(b)) => a.iter().any(|a| {
                b.iter().any(|b| {
                    a == b || a.len().min(b.len()) >= 4 && (a.starts_with(b.as_str()) || b.starts_with(a.as_str()))
                })
            }),
        };
        same.then_some(ALWAYS)
    }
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

/// A bridge of yabridge or the like: wherever it lies, the Windows plugin is in it or beside it.
fn in_wine(path: &Path) -> bool {
    path.components()
        .any(|c| c.as_os_str().eq_ignore_ascii_case("yabridge"))
        || ["x86_64-win", "x86-win"]
            .iter()
            .any(|d| path.join("Contents").join(d).exists())
        || ["dll", "DLL", "clap-win"]
            .iter()
            .any(|e| path.with_extension(e).exists())
}

/// The folder below the plugin folder (`~/.vst3/Vendor/Plugin.vst3`). Outside the usual plugin
/// folders it is the folder the plugin is in. `None` for a plugin directly in a plugin folder.
fn vendor_folder(path: &str) -> Option<&str> {
    let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
    let (_, folders) = parts.split_last()?;
    let is_root = |p: &&str| {
        let p = p.trim_start_matches('.');
        ["clap", "vst", "vst3", "lxvst"]
            .iter()
            .any(|r| p.eq_ignore_ascii_case(r))
    };
    match folders.iter().rposition(is_root) {
        Some(root) => folders.get(root + 1).copied(),
        None => folders.last().copied(),
    }
}

/// "acme" of the CLAP id "com.acme.comp". A VST3 class id has no dots.
fn clap_vendor(cid: &str) -> Option<&str> {
    let mut parts = cid.split('.');
    let (_, vendor) = (parts.next()?, parts.next()?);
    parts.next().map(|_| vendor)
}

/// The vendor a VST3 bundle names in its `moduleinfo.json`, if it has one. The file is JSON5, so it is
/// searched, not parsed.
fn module_vendor(path: &Path) -> Option<String> {
    let read = |p: &str| {
        let file = std::fs::File::open(path.join(p)).ok()?;
        let mut text = Vec::new();
        std::io::Read::read_to_end(&mut std::io::Read::take(file, 1 << 16), &mut text).ok()?;
        Some(String::from_utf8_lossy(&text).into_owned())
    };
    let text = read("Contents/Resources/moduleinfo.json").or_else(|| read("Contents/moduleinfo.json"))?;
    let (_, value) = text.split_once("\"Vendor\"")?;
    let value = value.trim_start().strip_prefix(':')?.trim_start().strip_prefix('"')?;
    value.split_once('"').map(|(vendor, _)| vendor.to_string())
}

#[derive(Default)]
struct Queue {
    started: Vec<bool>,
    /// At work, and since when.
    busy: Vec<(usize, Instant)>,
}

/// Calls `work` once for each index below `n`, on several threads, this one included. Indices
/// start in order, but one that must wait for one at work, for as long as `turns` tells, lets
/// others go first. At most `width` are at work, not counting those that take longer than `slow`.
fn run(
    n: usize,
    turns: &(dyn Fn(usize, usize) -> Option<Duration> + Sync),
    width: usize,
    slow: Duration,
    work: &(dyn Fn(usize) + Sync),
) {
    let queue = Mutex::new(Queue {
        started: vec![false; n],
        ..Queue::default()
    });
    let done = Condvar::new();
    let worker = || {
        let mut q = queue.lock();
        while q.started.contains(&false) {
            let now = Instant::now();
            // When the ones at work that still count begin to be slow.
            let quick = q
                .busy
                .iter()
                .map(|&(_, at)| at.checked_add(slow))
                .filter(|end| end.is_none_or(|e| e > now));
            if quick.clone().count() >= width {
                match quick.flatten().min() {
                    Some(end) => {
                        done.wait_until(&mut q, end);
                    }
                    None => done.wait(&mut q),
                }
                continue;
            }
            // How long an index still has to wait.
            let wait = |i: usize| {
                let left = |&(b, at): &(usize, Instant)| turns(i, b).map(|t| t.saturating_sub(now - at));
                q.busy.iter().filter_map(left).max().unwrap_or_default()
            };
            let waits = (0..n).filter(|&i| !q.started[i]).map(|i| (wait(i), i));
            // The first of those that wait the least.
            let Some((wait, i)) = waits.min() else { break };
            if !wait.is_zero() {
                match now.checked_add(wait) {
                    Some(end) => {
                        done.wait_until(&mut q, end);
                    }
                    None => done.wait(&mut q),
                }
                continue;
            }
            q.started[i] = true;
            q.busy.push((i, now));
            drop(q);
            work(i);
            q = queue.lock();
            q.busy.retain(|&(b, _)| b != i);
            done.notify_all();
        }
    };
    // As many threads as can be at work together.
    let mut together: Vec<usize> = Vec::new();
    for i in 0..n {
        if together.len() < THREADS && together.iter().all(|&t| turns(i, t) != Some(ALWAYS)) {
            together.push(i);
        }
    }
    std::thread::scope(|s| {
        for _ in 1..together.len() {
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

    const NEVER: Duration = ALWAYS;

    #[test]
    fn different_families_run_together_and_no_more_than_the_width() {
        // Each group of three can only pass when all three are at work.
        let meet = Barrier::new(3);
        let (now, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        run(9, &|_, _| None, 3, NEVER, &|_| {
            most.fetch_max(now.fetch_add(1, SeqCst) + 1, SeqCst);
            meet.wait();
            now.fetch_sub(1, SeqCst);
        });
        assert_eq!(most.into_inner(), 3);
    }

    /// One that hangs does not hold up the others, even where only one loads at a time.
    #[test]
    fn a_slow_one_does_not_count() {
        let rest = Barrier::new(2);
        run(3, &|_, _| None, 1, Duration::from_millis(5), &|i| {
            // The first ends only once the last has run.
            if i != 1 {
                rest.wait();
            }
        });
        // One after another otherwise.
        let (now, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        run(20, &|_, _| None, 1, NEVER, &|_| {
            most.fetch_max(now.fetch_add(1, SeqCst) + 1, SeqCst);
            std::thread::yield_now();
            now.fetch_sub(1, SeqCst);
        });
        assert_eq!(most.into_inner(), 1);
    }

    /// Two that may share files load one after the other, unless the first one hangs.
    #[test]
    fn a_doubt_ends_after_a_while() {
        let both = Barrier::new(2);
        run(2, &|_, _| Some(Duration::from_millis(5)), 4, NEVER, &|_| {
            both.wait();
        });
    }

    #[test]
    fn one_family_runs_in_order_and_alone_while_others_overtake() {
        let families = ["a", "a", "b", "a", "b"];
        let busy = [AtomicUsize::new(0), AtomicUsize::new(0)];
        let (order, together) = (Mutex::new(Vec::new()), AtomicUsize::new(0));
        // The first of "a" ends only once "b" has overtaken the second.
        let b_done = Barrier::new(2);
        run(
            5,
            &|a, b| (families[a] == families[b]).then_some(NEVER),
            4,
            NEVER,
            &|i| {
                let mine = &busy[usize::from(families[i] == "b")];
                together.fetch_add(mine.fetch_add(1, SeqCst), SeqCst);
                order.lock().push(i);
                if i == 0 || i == 4 {
                    b_done.wait();
                }
                mine.fetch_sub(1, SeqCst);
            },
        );
        assert_eq!(together.into_inner(), 0, "two of a family at once");
        let order = order.into_inner();
        let of = |family: &str| -> Vec<usize> { order.iter().copied().filter(|&i| families[i] == family).collect() };
        assert_eq!(of("a"), [0, 1, 3]);
        assert_eq!(of("b"), [2, 4]);
    }

    #[test]
    fn one_family_stays_on_the_calling_thread() {
        let me = std::thread::current().id();
        run(3, &|_, _| Some(NEVER), 4, NEVER, &|_| {
            assert_eq!(std::thread::current().id(), me);
        });
        run(0, &|_, _| None, 4, NEVER, &|_| panic!("nothing to do"));
    }

    #[test]
    fn the_vendor_comes_from_the_folder_or_the_id() {
        for (path, vendor) in [
            ("/home/a/.vst3/Acme/Comp.vst3", Some("Acme")),
            ("/home/a/.clap/Acme/Sub/Verb.clap", Some("Acme")),
            ("/usr/lib/clap/ZamEQ2.clap", None),
            ("/opt/tools/Some Synth.so", Some("tools")),
            ("/home/a/.vst/Größe/リバーブ.so", Some("Größe")),
            ("Loose.so", None),
            ("", None),
        ] {
            assert_eq!(vendor_folder(path), vendor, "{path}");
        }
        assert_eq!(clap_vendor("com.acme.comp"), Some("acme"));
        for other in ["", "acme.comp", "2046504473616C633172666400000000"] {
            assert_eq!(clap_vendor(other), None, "{other}");
        }
    }

    #[test]
    fn plugins_that_may_share_files_take_turns() {
        let vendor = |names: &[&str]| Family::Vendor(names.iter().map(|n| n.to_string()).collect());
        let acme = vendor(&["acme"]);
        for (other, turns) in [
            (vendor(&["acme"]), Some(ALWAYS)),
            (vendor(&["tools", "acme"]), Some(ALWAYS)),
            (vendor(&["acmeaudio"]), Some(ALWAYS)),
            (vendor(&["other"]), None),
            (Family::Unknown("a.so".into()), Some(DOUBT)),
            (Family::Wine, None),
            (Family::Local, None),
        ] {
            assert_eq!(acme.turns(&other), turns, "{other:?}");
            assert_eq!(other.turns(&acme), turns, "{other:?}");
            assert_eq!(other.turns(&other), Some(ALWAYS), "{other:?}");
        }
        let unknown = |path: &str| Family::Unknown(path.into());
        assert_eq!(unknown("a.so").turns(&unknown("b.so")), Some(DOUBT));
    }

    #[test]
    fn bridges_and_vendors_are_found_in_the_files() {
        let dir = std::env::temp_dir().join(format!("bubbleton-family-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for d in [
            "Win.vst3/Contents/x86_64-win",
            "Native.vst3/Contents/Resources",
            "Plain.vst3/Contents",
        ] {
            std::fs::create_dir_all(dir.join(d)).unwrap();
        }
        for f in ["Old.so", "Old.dll", "New.clap", "New.clap-win", "Own.so"] {
            std::fs::write(dir.join(f), "").unwrap();
        }
        let info = "{\n  // JSON5\n  \"Name\": \"x\",\n  \"Factory Info\": { \"Vendor\" : \"Acme Audio\", },\n}";
        std::fs::write(dir.join("Native.vst3/Contents/Resources/moduleinfo.json"), info).unwrap();
        for (file, wine) in [
            ("Win.vst3", true),
            ("Old.so", true),
            ("New.clap", true),
            ("yabridge/Gone.vst3", true),
            ("Native.vst3", false),
            ("Plain.vst3", false),
            ("Own.so", false),
        ] {
            assert_eq!(in_wine(&dir.join(file)), wine, "{file}");
        }
        assert_eq!(module_vendor(&dir.join("Native.vst3")).as_deref(), Some("Acme Audio"));
        assert_eq!(module_vendor(&dir.join("Plain.vst3")), None);
        assert_eq!(module_vendor(&dir.join("Own.so")), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
