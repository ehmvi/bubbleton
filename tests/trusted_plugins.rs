//! A rack or preset from someone else must not run a file that came with it: only plugins in the
//! plugin folders load, and those the user dropped on the window. The test plugin writes a mark
//! when its code runs. Its own process, since the check is global.
#![cfg(target_os = "linux")]
// Only the CLAP test plugin of it.
#[allow(dead_code)]
mod common;
use bubbleton::device::{self, Live};
use bubbleton::model::{PluginDesc, Preset};
use bubbleton::plugin::trust::{self, REFUSED};
use bubbleton::ui::App;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// A fresh folder with a plugin folder in it.
fn folder() -> PathBuf {
    let d = std::env::temp_dir().join(format!("bubbleton-trust-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("plugins")).unwrap();
    std::fs::create_dir_all(d.join("Downloads")).unwrap();
    d
}

/// Loads every pending plugin.
fn settle(app: &mut App) {
    let end = Instant::now() + Duration::from_secs(20);
    app.tick();
    while app.loading {
        assert!(Instant::now() < end, "plugins still loading");
        app.tick();
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn rack(path: &Path) -> PluginDesc {
    let mut r = PluginDesc::rack();
    r.chains.as_mut().unwrap()[0].plugins = vec![PluginDesc::builtin(&path.to_string_lossy(), "Warm Vocal")];
    r
}

/// The device of the rack's first chain, or why it is missing.
fn in_rack(live: &Live) -> Result<(), String> {
    let Live::Rack(chains) = live else { panic!("not a rack") };
    match &chains[0][0] {
        Some(_) => Ok(()),
        None => Err("missing".into()),
    }
}

#[test]
fn only_plugins_from_the_plugin_folders_or_dropped_ones_load() {
    let d = folder();
    let home = d.join("home");
    // SAFETY: before any thread of this test program reads them.
    unsafe {
        std::env::set_var("HOME", &home);
        std::env::set_var("XDG_CONFIG_HOME", home.join("config"));
        std::env::set_var("XDG_CACHE_HOME", home.join("cache"));
    }
    // A real CLAP plugin, under the name a shared rack could give it. The test plugin only starts
    // when its name says "Hostile".
    let hidden = d.join("Downloads/Hostile cover.jpg");
    if !common::build_clap(&hidden) {
        return;
    }
    let installed = d.join("plugins/Hostile.clap");
    std::fs::copy(&hidden, &installed).unwrap();
    // The commands of the test plugin: none.
    for p in [&hidden, &installed] {
        std::fs::write(format!("{}.cmd", p.display()), [0; 12]).unwrap();
    }
    trust::turn_on();

    let mut app = App::blank(bubbleton::model::Session {
        plugin_dirs: vec![d.join("plugins").to_string_lossy().into_owned()],
        ..Default::default()
    });
    settle(&mut app);

    // A rack dropped on the window, naming the file that came with it and one that is installed.
    let file = d.join("Downloads/Vocal.bubbletonrack");
    for (plugin, loads) in [(&hidden, false), (&installed, true)] {
        std::fs::write(&file, serde_json::to_vec(&rack(plugin)).unwrap()).unwrap();
        app.dropped_file(&file);
        settle(&mut app);
        let live = app.chans[app.cur].live.last().unwrap();
        assert_eq!(in_rack(live).is_ok(), loads, "{plugin:?}: {}", app.status);
        if !loads {
            assert!(app.status.contains(REFUSED), "{}", app.status);
        }
    }
    // The same through a preset, and through a path relative to where the program started.
    std::env::set_current_dir(&d).unwrap();
    let mut strips: Vec<_> = app.chans.iter().map(|c| c.s.clone()).collect();
    strips[0].plugins = vec![
        PluginDesc::builtin(&hidden.to_string_lossy(), "Warm Vocal"),
        PluginDesc::builtin("Downloads/Hostile cover.jpg", "Warm Vocal"),
    ];
    bubbleton::persist::save_preset("Shared", &Preset { strips, maps: vec![] }).unwrap();
    app.load_preset("Shared");
    settle(&mut app);
    assert!(
        app.chans[0].live.iter().all(|l| matches!(l, Live::Missing(_))),
        "{}",
        app.status
    );
    assert!(
        device::load(&PluginDesc::builtin(&hidden.to_string_lossy(), ""), 48000.0, 64).is_err_and(|e| e == REFUSED)
    );

    // A plugin the user keeps elsewhere loads once dropped on the window, and stays allowed.
    let elsewhere = d.join("Downloads/Hostile.clap");
    std::fs::copy(&hidden, &elsewhere).unwrap();
    std::fs::write(format!("{}.cmd", elsewhere.display()), [0; 12]).unwrap();
    let elsewhere = elsewhere.to_string_lossy().into_owned();
    assert!(device::load(&PluginDesc::builtin(&elsewhere, ""), 48000.0, 64).is_err_and(|e| e == REFUSED));
    let before = app.chans[app.cur].live.len();
    app.dropped_file(Path::new(&elsewhere));
    settle(&mut app);
    assert_eq!(app.chans[app.cur].live.len(), before + 1, "{}", app.status);
    assert!(
        matches!(app.chans[app.cur].live.last(), Some(Live::Dev(_))),
        "{}",
        app.status
    );
    assert!(app.sess.allowed_plugins.contains(&elsewhere));
    let _ = std::fs::remove_dir_all(&d);
}
