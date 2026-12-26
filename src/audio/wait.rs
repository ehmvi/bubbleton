//! Waits for an audio server that is gone, on a helper thread, and wakes the UI loop once audio
//! can start again. The UI thread never asks a missing or half-started server itself.
//!
//! Opening a JACK client costs a thread and a configuration read, so while PipeWire's socket does
//! not answer only a `connect` is tried. An answering server is asked for its devices until those
//! that ran before are back: starting on the first port to show up would leave a mixer without
//! its microphone, or on the wrong output, for good.
use super::Dev;
use super::jack::{audio_ports, dev_list, open_query, request_rate_fn};
use crate::model::AudioCfg;
use jack::{Client, PortFlags};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Between two looks: at first, and once nothing has happened for [`FRESH`].
const POLL: Duration = Duration::from_millis(25);
const POLL_LATER: Duration = Duration::from_millis(100);
const FRESH: Duration = Duration::from_secs(5);
/// First and longest pause after a server that answers would not let us in. The longest one is
/// also the least time between two starts of the backend, so a server that comes and goes does
/// not keep the UI thread starting audio.
const BACKOFF: Duration = Duration::from_millis(50);
const RETRY: Duration = Duration::from_secs(1);
/// Longest pause between attempts without an answering PipeWire socket, where one is expected.
const BLIND: Duration = Duration::from_secs(5);
/// How long the list of devices must stay the same when none is known to be missing.
const QUIET: Duration = Duration::from_millis(200);
/// How long a missing device is waited for once another playback device is there.
const GRACE: Duration = Duration::from_secs(1);

/// A server was reached although no known PipeWire socket answered (PipeWire's own configuration
/// can name another one): the socket says nothing here.
static ELSEWHERE: AtomicBool = AtomicBool::new(false);

/// The main devices of the backend that ran last.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mains {
    pub input: Option<Dev>,
    pub output: Option<Dev>,
}

/// What the wait sees of the server; a stand-in in tests.
trait Server {
    fn now(&self) -> Instant;
    /// A PipeWire socket accepts connections.
    fn answers(&mut self) -> bool;
    /// Opens a client that never starts a server.
    fn open(&mut self) -> bool;
    fn close(&mut self);
    /// Playback and capture devices, as the open client sees them.
    fn devices(&mut self) -> (Vec<Dev>, Vec<Dev>);
}

#[derive(Debug, PartialEq)]
enum Step {
    Ready,
    Sleep(Duration),
}

struct Watch {
    /// Devices to wait for, with the least number of channels (0 = not known).
    output: Option<Dev>,
    input: Option<Dev>,
    /// Longest pause between attempts while no socket answers.
    blind: Duration,
    /// Not before this: see [`RETRY`].
    earliest: Instant,
    /// Last change for the better; the short [`POLL`] counts from here.
    fresh: Instant,
    answering: bool,
    pause: Duration,
    next_open: Instant,
    opened: Option<Instant>,
    seen: (Vec<Dev>, Vec<Dev>),
    first_device: Option<Instant>,
    changed: Instant,
}

impl Watch {
    fn new(cfg: &AudioCfg, last: &Mains, blind: Duration, earliest: Instant, now: Instant) -> Watch {
        let start = now.max(earliest);
        let known = |name: &str, last: &Option<Dev>| Dev {
            name: name.to_string(),
            channels: last.as_ref().filter(|d| d.name == name).map_or(0, |d| d.channels),
        };
        let wanted = |name: &str, last: &Option<Dev>| (!name.is_empty()).then(|| known(name, last));
        Watch {
            output: wanted(&cfg.wasapi_out, &last.output).or(last.output.clone()),
            input: wanted(&cfg.wasapi_in, &last.input),
            blind,
            earliest,
            fresh: start,
            answering: false,
            pause: RETRY,
            next_open: start,
            opened: None,
            seen: Default::default(),
            first_device: None,
            changed: start,
        }
    }

    fn poll(&self, now: Instant) -> Step {
        let fresh = now.saturating_duration_since(self.fresh) < FRESH;
        Step::Sleep(if fresh { POLL } else { POLL_LATER })
    }

    fn step(&mut self, s: &mut impl Server) -> Step {
        let now = s.now();
        if now < self.earliest {
            return Step::Sleep(self.earliest - now);
        }
        if self.opened.is_none() {
            if self.answering && now < self.next_open {
                return Step::Sleep(self.next_open - now);
            }
            let answers = s.answers();
            if answers != self.answering {
                self.answering = answers;
                self.pause = if answers { BACKOFF } else { RETRY };
                if answers {
                    self.fresh = now;
                    self.next_open = now;
                } else {
                    self.next_open = now + RETRY;
                }
            }
            if now < self.next_open {
                return self.poll(now);
            }
            if !s.open() {
                // Counted from here: the attempt itself may have taken long.
                self.next_open = s.now() + self.pause;
                self.pause = (self.pause * 2).min(if answers { RETRY } else { self.blind });
                return if answers {
                    Step::Sleep(self.next_open - s.now())
                } else {
                    self.poll(now)
                };
            }
            self.opened = Some(s.now());
        }
        let now = s.now();
        if self.settled(s.devices(), now) {
            s.close();
            return Step::Ready;
        }
        // A client of a server that went away may keep an old list: open another now and then.
        if self.opened.is_some_and(|t| now.saturating_duration_since(t) >= RETRY) {
            s.close();
            self.opened = None;
            self.next_open = now;
        }
        self.poll(now)
    }

    /// Whether audio should start with these devices.
    fn settled(&mut self, devices: (Vec<Dev>, Vec<Dev>), now: Instant) -> bool {
        if devices.0.is_empty() {
            self.first_device = None;
            self.seen = devices;
            return false;
        }
        let first = *self.first_device.get_or_insert(now);
        if self.seen != devices {
            self.seen = devices;
            self.changed = now;
        }
        let wanted = [(&self.output, &self.seen.0), (&self.input, &self.seen.1)];
        let mut known = self.output.is_some();
        for (want, have) in wanted {
            let Some(want) = want else { continue };
            known &= want.channels > 0;
            if !have
                .iter()
                .any(|d| d.name == want.name && d.channels >= want.channels.max(1))
            {
                return now.saturating_duration_since(first) >= GRACE;
            }
        }
        known || now.saturating_duration_since(self.changed) >= QUIET
    }
}

/// The candidates for PipeWire's socket, as libpipewire looks for it: `PIPEWIRE_REMOTE` (a name, a
/// path, or a list in brackets) or the default name, in the user's folder, then the system's.
fn sockets(var: impl Fn(&str) -> Option<String>) -> Vec<PathBuf> {
    let var = |k: &str| var(k).filter(|v| !v.is_empty());
    let remote = var("PIPEWIRE_REMOTE").unwrap_or_else(|| "pipewire-0".into());
    let user = var("PIPEWIRE_RUNTIME_DIR").or_else(|| var("XDG_RUNTIME_DIR"));
    let dirs: Vec<PathBuf> = user
        .map(PathBuf::from)
        .into_iter()
        .chain([PathBuf::from("/run/pipewire")])
        .collect();
    remote
        .split(|c: char| c.is_whitespace() || matches!(c, '[' | ']' | ',' | '"'))
        .filter(|n| !n.is_empty())
        // An absolute name replaces the folder.
        .flat_map(|n| dirs.iter().map(move |d| d.join(n)))
        .collect()
}

struct Real {
    sockets: Vec<PathBuf>,
    pipewire: bool,
    answered: bool,
    client: Option<Client>,
}

impl Server for Real {
    fn now(&self) -> Instant {
        Instant::now()
    }

    fn answers(&mut self) -> bool {
        // The file first: that is one cheap call while there is none.
        let up = |p: &PathBuf| p.exists() && UnixStream::connect(p).is_ok();
        self.answered = self.pipewire && self.sockets.iter().any(up);
        self.answered
    }

    fn open(&mut self) -> bool {
        self.client = open_query();
        if self.client.is_some() && !self.answered {
            ELSEWHERE.store(true, Ordering::Relaxed);
        }
        self.client.is_some()
    }

    fn close(&mut self) {
        self.client = None;
    }

    fn devices(&mut self) -> (Vec<Dev>, Vec<Dev>) {
        let list = |flag| {
            let c = self.client.as_ref();
            c.map_or_else(Vec::new, |c| {
                dev_list(&audio_ports(c, flag | PortFlags::IS_PHYSICAL), &[super::CLIENT_NAME])
            })
        };
        (list(PortFlags::IS_INPUT), list(PortFlags::IS_OUTPUT))
    }
}

#[derive(Default)]
struct Flags {
    stop: AtomicBool,
    ready: AtomicBool,
}

/// A wait in progress. Dropping it ends the wait without blocking.
pub struct Wait {
    flags: Arc<Flags>,
    since: Instant,
    thread: Option<JoinHandle<()>>,
}

impl Wait {
    /// Waits for a server with the devices of `cfg` and `last`. `retried` is when a wait last led
    /// to a start: this one ends at the earliest a second after it.
    pub fn start(cfg: &AudioCfg, last: &Mains, retried: Option<Instant>) -> Wait {
        let flags = Arc::new(Flags::default());
        let since = Instant::now();
        let earliest = retried.map_or(since, |t| t + RETRY);
        // Only PipeWire's libjack has this function; JACK2 has another socket.
        let pipewire = request_rate_fn(|_| ()).is_some();
        let blind = if pipewire && !ELSEWHERE.load(Ordering::Relaxed) {
            BLIND
        } else {
            RETRY
        };
        let mut watch = Watch::new(cfg, last, blind, earliest, since);
        let f = flags.clone();
        let thread = std::thread::Builder::new()
            .name("bubbleton-audio-wait".into())
            .spawn(move || {
                let mut server = Real {
                    sockets: sockets(|k| std::env::var(k).ok()),
                    pipewire,
                    answered: false,
                    client: None,
                };
                while !f.stop.load(Ordering::Acquire) {
                    match watch.step(&mut server) {
                        Step::Sleep(d) => std::thread::park_timeout(d),
                        Step::Ready => {
                            f.ready.store(true, Ordering::Release);
                            crate::shell::wake();
                            return;
                        }
                    }
                }
            })
            .ok();
        Wait { flags, since, thread }
    }

    /// True when it is time to start audio. Polled every tick; the wait also wakes the loop.
    pub fn ready(&self) -> bool {
        // Without its thread (it could not start, or panicked) the caller tries once a second.
        self.flags.ready.load(Ordering::Acquire)
            || self.thread.as_ref().is_none_or(JoinHandle::is_finished) && self.since.elapsed() >= RETRY
    }

    /// Ends the wait and returns once its thread is gone, which a hung server can delay.
    pub fn stop(mut self) {
        self.cancel();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }

    fn cancel(&self) {
        self.flags.stop.store(true, Ordering::Release);
        if let Some(t) = &self.thread {
            t.thread().unpark();
        }
    }
}

impl Drop for Wait {
    fn drop(&mut self) {
        self.cancel();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A server on a virtual clock.
    struct Fake {
        t0: Instant,
        now: Instant,
        /// (from, to) in ms: when the socket answers.
        up: Vec<(u64, u64)>,
        /// From when a client can be opened, and what it sees from when on.
        opens_from: u64,
        list: Vec<(u64, Vec<Dev>, Vec<Dev>)>,
        socket: bool,
        looks: u32,
        opens: Vec<u64>,
        open: bool,
    }

    impl Fake {
        fn new(up: &[(u64, u64)], list: Vec<(u64, Vec<Dev>, Vec<Dev>)>) -> Fake {
            let t0 = Instant::now();
            Fake {
                t0,
                now: t0,
                up: up.to_vec(),
                opens_from: 0,
                list,
                socket: true,
                looks: 0,
                opens: vec![],
                open: false,
            }
        }
        fn ms(&self) -> u64 {
            (self.now - self.t0).as_millis() as u64
        }
        fn is_up(&self) -> bool {
            self.up.iter().any(|&(a, b)| (a..b).contains(&self.ms()))
        }
        /// Runs until ready or `end`; the time of readiness.
        fn run(&mut self, w: &mut Watch, end: u64) -> Option<u64> {
            while self.ms() < end {
                match w.step(self) {
                    Step::Ready => {
                        assert!(!self.open, "the query client must be gone before audio starts");
                        return Some(self.ms());
                    }
                    Step::Sleep(d) => {
                        assert!(!d.is_zero(), "never spins");
                        self.now += d;
                    }
                }
            }
            None
        }
    }

    impl Server for Fake {
        fn now(&self) -> Instant {
            self.now
        }
        fn answers(&mut self) -> bool {
            self.looks += 1;
            self.socket && self.is_up()
        }
        fn open(&mut self) -> bool {
            self.opens.push(self.ms());
            self.open = self.is_up() && self.ms() >= self.opens_from;
            self.open
        }
        fn close(&mut self) {
            self.open = false;
        }
        fn devices(&mut self) -> (Vec<Dev>, Vec<Dev>) {
            assert!(self.open);
            let at = self.ms();
            let l = self.list.iter().rev().find(|(t, ..)| self.is_up() && *t <= at);
            l.map(|(_, o, i)| (o.clone(), i.clone())).unwrap_or_default()
        }
    }

    fn dev(name: &str, channels: usize) -> Dev {
        Dev {
            name: name.into(),
            channels,
        }
    }
    fn cfg(input: &str, output: &str) -> AudioCfg {
        AudioCfg {
            wasapi_in: input.into(),
            wasapi_out: output.into(),
            ..Default::default()
        }
    }
    fn mains(input: Option<Dev>, output: Option<Dev>) -> Mains {
        Mains { input, output }
    }
    fn watch(c: &AudioCfg, last: &Mains, f: &Fake) -> Watch {
        Watch::new(c, last, BLIND, f.t0, f.t0)
    }
    const FOREVER: u64 = u64::MAX;

    #[test]
    fn a_missing_server_is_only_knocked_at() {
        let mut f = Fake::new(&[], vec![]);
        let mut w = watch(&cfg("", "Out"), &Mains::default(), &f);
        assert_eq!(f.run(&mut w, 3_600_000), None);
        // An hour: a client is opened far less often than once a second, and the socket is
        // looked at less often once the server stays away.
        assert!(f.opens.len() <= 725, "{}", f.opens.len());
        assert!(f.looks <= 36_200, "{}", f.looks);
    }

    #[test]
    fn the_same_devices_end_the_wait_at_the_next_look() {
        for up in [700, 60_000] {
            let mut f = Fake::new(&[(up, FOREVER)], vec![(up, vec![dev("Out", 2)], vec![dev("Mic", 1)])]);
            let last = mains(Some(dev("Mic", 1)), Some(dev("Out", 2)));
            let mut w = watch(&cfg("Mic", ""), &last, &f);
            let at = f.run(&mut w, up + 5000).expect("ready");
            assert!(at - up <= POLL_LATER.as_millis() as u64, "{at} for {up}");
        }
    }

    #[test]
    fn devices_still_appearing_are_waited_for() {
        // Another card first, then half of the output, then the microphone.
        let list = vec![
            (100, vec![dev("HDMI", 2)], vec![]),
            (200, vec![dev("HDMI", 2), dev("Out", 1)], vec![]),
            (300, vec![dev("HDMI", 2), dev("Out", 2)], vec![]),
            (400, vec![dev("HDMI", 2), dev("Out", 2)], vec![dev("Mic", 2)]),
        ];
        let last = mains(Some(dev("Mic", 2)), Some(dev("Out", 2)));
        let mut f = Fake::new(&[(100, FOREVER)], list.clone());
        let at = f.run(&mut watch(&cfg("Mic", "Out"), &last, &f), 5000).unwrap();
        assert!((400..500).contains(&at), "{at}");
        // The default output is the one that played.
        let mut f = Fake::new(&[(100, FOREVER)], list.clone());
        let at = f.run(&mut watch(&cfg("", ""), &last, &f), 5000).unwrap();
        assert!((300..400).contains(&at), "{at}");
        // At the first start nothing is known: the list has to rest.
        let mut f = Fake::new(&[(100, FOREVER)], list.clone());
        let at = f.run(&mut watch(&cfg("", ""), &Mains::default(), &f), 5000).unwrap();
        assert!((600..700).contains(&at), "{at}");
        // One that never comes does not keep the others silent.
        let mut f = Fake::new(&[(100, FOREVER)], list);
        let at = f.run(&mut watch(&cfg("Gone", ""), &last, &f), 5000).unwrap();
        assert!((1100..1300).contains(&at), "{at}");
    }

    #[test]
    fn a_server_without_a_device_is_not_ready_until_one_comes() {
        let mut f = Fake::new(
            &[(100, FOREVER)],
            vec![
                (100, vec![], vec![dev("Mic", 1)]),
                (60_000, vec![dev("Out", 2)], vec![]),
            ],
        );
        let last = mains(None, Some(dev("Out", 2)));
        let mut w = watch(&cfg("", ""), &last, &f);
        let at = f.run(&mut w, 70_000).expect("ready");
        assert!((60_000..60_200).contains(&at), "{at}");
        assert!(f.opens.len() <= 62, "{}", f.opens.len());
    }

    #[test]
    fn a_server_that_lets_nobody_in_is_asked_ever_less_often() {
        let mut f = Fake::new(&[(0, FOREVER)], vec![(0, vec![dev("Out", 2)], vec![])]);
        f.opens_from = 30_000;
        let last = mains(None, Some(dev("Out", 2)));
        let mut w = watch(&cfg("", ""), &last, &f);
        let at = f.run(&mut w, 60_000).expect("ready");
        assert!((30_000..=31_000).contains(&at), "{at}");
        assert!(f.opens.len() <= 36, "{:?}", f.opens);
        assert!(f.looks <= 36, "{}", f.looks);
    }

    #[test]
    fn a_server_that_comes_and_goes_is_followed() {
        // Up for 100 ms each second without letting anyone in, then for good.
        let mut up: Vec<_> = (1..5).map(|k| (k * 1000, k * 1000 + 100)).collect();
        up.push((6000, FOREVER));
        let mut f = Fake::new(&up, vec![(0, vec![dev("Out", 2)], vec![])]);
        f.opens_from = 6000;
        let last = mains(None, Some(dev("Out", 2)));
        let at = f.run(&mut watch(&cfg("", ""), &last, &f), 9000).expect("ready");
        assert!((6000..6100).contains(&at), "{at}");
    }

    #[test]
    fn a_start_that_did_not_last_puts_the_next_one_off() {
        let mut f = Fake::new(&[(0, FOREVER)], vec![(0, vec![dev("Out", 2)], vec![])]);
        let last = mains(None, Some(dev("Out", 2)));
        let mut w = Watch::new(&cfg("", ""), &last, BLIND, f.t0 + RETRY, f.t0);
        assert_eq!(f.run(&mut w, 5000), Some(1000));
        assert_eq!(f.opens, [1000]);
    }

    #[test]
    fn a_server_without_a_known_socket_is_found_by_asking() {
        for (blind, most) in [(RETRY, 1100), (BLIND, 5100)] {
            let mut f = Fake::new(&[(20_500, FOREVER)], vec![(0, vec![dev("Out", 2)], vec![])]);
            f.socket = false;
            let last = mains(None, Some(dev("Out", 2)));
            let mut w = Watch::new(&cfg("", ""), &last, blind, f.t0, f.t0);
            let at = f.run(&mut w, 60_000).expect("ready");
            assert!(at - 20_500 <= most, "{at}");
        }
    }

    #[test]
    fn socket_names_as_libpipewire_reads_them() {
        let find = |vars: &[(&str, &str)]| {
            sockets(|k| vars.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string()))
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
        };
        let rt = ("XDG_RUNTIME_DIR", "/rt");
        assert_eq!(find(&[]), ["/run/pipewire/pipewire-0"]);
        assert_eq!(find(&[rt]), ["/rt/pipewire-0", "/run/pipewire/pipewire-0"]);
        assert_eq!(find(&[rt, ("PIPEWIRE_REMOTE", "")])[0], "/rt/pipewire-0");
        assert_eq!(find(&[rt, ("PIPEWIRE_RUNTIME_DIR", "/pw")])[0], "/pw/pipewire-0");
        assert_eq!(find(&[rt, ("PIPEWIRE_REMOTE", "/a/b")])[0], "/a/b");
        assert_eq!(
            find(&[rt, ("PIPEWIRE_REMOTE", r#"[ "x", y ]"#)]),
            ["/rt/x", "/run/pipewire/x", "/rt/y", "/run/pipewire/y"]
        );
    }

    #[test]
    fn a_wait_ends_when_told() {
        // Held back, so that it never looks for a server.
        let far = Instant::now() + Duration::from_secs(3600);
        let w = Wait::start(&cfg("", ""), &Mains::default(), Some(far));
        assert!(!w.ready());
        w.stop();
    }
}
