//! Which plugin files may load. Loading a plugin runs its code, and racks, presets and sessions
//! name their plugins by path: one shared with the user could name a library that came with it,
//! under any name. So only files in the user's plugin folders load, and those the user chose by
//! dropping them on the window.
//!
//! The program turns the check on at start ([`turn_on`]). The process of a single plugin leaves it
//! off: the mixer checked the plugin before it started that process. Test programs leave it off
//! too, unless they test it.
use parking_lot::RwLock;
use std::path::{Component, Path};

/// Why a plugin was not loaded. The status line shows it after the plugin's name.
pub const REFUSED: &str = "Not in your plugin folders. Drop the plugin on the window to use it";

/// The plugin folders and the files the user chose.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Trust {
    dirs: Vec<String>,
    files: Vec<String>,
}

/// `None` while the check is off.
static TRUST: RwLock<Option<Trust>> = RwLock::new(None);

/// Turns the check on. Until [`share`] says otherwise, no plugin file loads.
pub fn turn_on() {
    let mut trust = TRUST.write();
    if trust.is_none() {
        *trust = Some(Trust::default());
    }
}

/// The session's plugin folders and allowed files, once the check is on. Cheap when they did not
/// change.
pub fn share(dirs: &[String], files: &[String]) {
    let same = |t: &Trust| t.dirs == dirs && t.files == files;
    if TRUST.read().as_ref().is_none_or(same) {
        return;
    }
    if let Some(t) = TRUST.write().as_mut() {
        *t = Trust {
            dirs: dirs.to_vec(),
            files: files.to_vec(),
        };
    }
}

/// `Err(REFUSED)` for a plugin file that may not load.
pub fn check(path: &str) -> Result<(), String> {
    match &*TRUST.read() {
        Some(t) if !t.allows(path) => Err(REFUSED.into()),
        _ => Ok(()),
    }
}

impl Trust {
    /// A file the user chose, or one below a plugin folder. Both are absolute paths, compared as
    /// written: a plugin folder often holds links into the Nix store, which resolving would leave.
    /// So a path that goes up (`..`) is never below a folder.
    pub fn allows(&self, path: &str) -> bool {
        if self.files.iter().any(|f| f == path) {
            return true;
        }
        let p = Path::new(path);
        if !p.is_absolute() || p.components().any(|c| matches!(c, Component::ParentDir)) {
            return false;
        }
        self.dirs
            .iter()
            .map(Path::new)
            .any(|d| d.is_absolute() && p != d && p.starts_with(d))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trust(dirs: &[&str], files: &[&str]) -> Trust {
        let own = |v: &[&str]| v.iter().map(|s| s.to_string()).collect();
        Trust {
            dirs: own(dirs),
            files: own(files),
        }
    }

    #[test]
    fn only_files_below_a_plugin_folder_or_chosen_ones_load() {
        let t = trust(&["/home/u/.vst3", "/usr/lib/vst"], &["/home/u/Desktop/Mine.clap"]);
        assert!(t.allows("/home/u/.vst3/Vendor/Comp.vst3"));
        assert!(t.allows("/usr/lib/vst/Delay.so"));
        assert!(t.allows("/home/u/Desktop/Mine.clap"));
        for refused in [
            // Came with a rack, under any name.
            "/home/u/Downloads/cover.jpg",
            // A folder whose name only begins like a plugin folder.
            "/usr/lib/vst3/Delay.vst3",
            "/home/u/.vst3/../Downloads/cover.jpg",
            // Relative to whatever folder the program started in.
            "Downloads/cover.jpg",
            ".vst3/Comp.vst3",
            "/home/u/.vst3",
            "",
        ] {
            assert!(!t.allows(refused), "{refused}");
        }
        // A relative plugin folder means nothing.
        assert!(!trust(&["Downloads"], &[]).allows("/Downloads/x.so"));
        // Default empty trust denies everything.
        assert!(!Trust::default().allows("/usr/lib/vst/Any.so"));
        // Traversal via nested `..` or trailing slash prefix tricks never pass.
        assert!(!t.allows("/home/u/.vst3/Sub/../../Downloads/evil.so"));
        assert!(!t.allows("/home/u/.vst3/"));
        assert!(!t.allows("/home/u/.vst3/."));
        assert!(!t.allows("/usr/lib/vst-extra/Evil.so"));
        // Exact chosen file never grants siblings or children.
        assert!(!t.allows("/home/u/Desktop/Mine.clap/extra.so"));
        assert!(!t.allows("/home/u/Desktop/Other.clap"));
    }
}
