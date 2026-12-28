//! Waits for an audio server that is gone, on a helper thread, and wakes the UI loop once audio
//! can start again. The UI thread never asks a missing or half-started server itself.
//!
//! Opening a JACK client costs a thread and a configuration read, so while PipeWire's socket does
//! not answer a client is tried once a second only. An answering server is asked for its devices,
//! and audio starts at once when those that ran before are back, with all their channels. While
//! something is missing, or unknown, audio starts with whatever is there at the next full second,
//! the only moment the program looked at before this thread existed.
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

/// The main devices of the backend that ran last.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mains {
    pub input: Option<Dev>,
    pub output: Option<Dev>,
}

impl Mains {
    /// The devices audio should run with: those `cfg` names, or else the output that played last.
    /// The channel counts are those of the last run, 0 where not known.
    pub fn expected(cfg: &AudioCfg, last: &Mains) -> Mains {
        let named = |name: &str, last: &Option<Dev>| {
            (!name.is_empty()).then(|| Dev {
                name: name.to_string(),
                channels: last.as_ref().filter(|d| d.name == name).map_or(0, |d| d.channels),
            })
        };
        Mains {
            input: named(&cfg.wasapi_in, &last.input),
            output: named(&cfg.wasapi_out, &last.output).or(last.output.clone()),
        }
    }

    /// Those of `self` that `running` does not have, or not with all their channels.
    pub fn missing(&self, running: &Mains) -> Mains {
        let miss =
            |want: &Option<Dev>, run: &Option<Dev>| want.clone().filter(|w| !run.as_ref().is_some_and(|r| fits(r, w)));
        Mains {
            input: miss(&self.input, &running.input),
            output: miss(&self.output, &running.output),
        }
    }

    /// Whether `self` is known, and all of it is among the playback and capture devices.
    fn back(&self, playback: &[Dev], capture: &[Dev]) -> bool {
        // Where no channel count is known, more channels may follow.
        let back = |want: &Dev, have: &[Dev]| want.channels > 0 && have.iter().any(|d| fits(d, want));
        self.output.as_ref().is_some_and(|d| back(d, playback)) && self.input.as_ref().is_none_or(|d| back(d, capture))
    }
}

/// Whether `have` is the device `want`, with all the channels known of it.
fn fits(have: &Dev, want: &Dev) -> bool {
    have.name == want.name && have.channels >= want.channels.max(1)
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
    wanted: Mains,
    /// Not before this: see [`RETRY`].
    earliest: Instant,
    /// Last change for the better; the short [`POLL`] counts from here.
    fresh: Instant,
    answering: bool,
    pause: Duration,
    next_open: Instant,
    opened: Option<Instant>,
    /// The next moment, once a second, at which any playback device will do.
    deadline: Instant,
}

impl Watch {
    fn new(cfg: &AudioCfg, last: &Mains, earliest: Instant, now: Instant) -> Watch {
        let start = now.max(earliest);
        Watch {
            wanted: Mains::expected(cfg, last),
            earliest,
            fresh: start,
            answering: false,
            pause: RETRY,
            next_open: start,
            opened: None,
            deadline: start,
        }
    }

    /// Until the next look, `due` or the deadline, whichever is first.
    fn poll(&self, now: Instant, due: Instant) -> Step {
        let fresh = now.saturating_duration_since(self.fresh) < FRESH;
        let left = due
            .min(self.deadline)
            .saturating_duration_since(now)
            .max(Duration::from_millis(1));
        Step::Sleep(left.min(if fresh { POLL } else { POLL_LATER }))
    }

    fn step(&mut self, s: &mut impl Server) -> Step {
        let now = s.now();
        if now < self.earliest {
            return Step::Sleep(self.earliest - now);
        }
        let due = now >= self.deadline;
        while self.deadline <= now {
            self.deadline += RETRY;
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
                return self.poll(now, self.next_open);
            }
            if !s.open() {
                // Counted from here: the attempt itself may have taken long.
                let now = s.now();
                self.next_open = now + self.pause;
                self.pause = (self.pause * 2).min(RETRY);
                return if answers {
                    Step::Sleep(self.next_open - now)
                } else {
                    self.poll(now, self.next_open)
                };
            }
            self.opened = Some(s.now());
        }
        let now = s.now();
        let (playback, capture) = s.devices();
        if due && !playback.is_empty() || self.wanted.back(&playback, &capture) {
            s.close();
            return Step::Ready;
        }
        // A client of a server that went away may keep an old list: open another now and then.
        if self.opened.is_some_and(|t| now.saturating_duration_since(t) >= RETRY) {
            s.close();
            self.opened = None;
            self.next_open = now;
        }
        self.poll(now, self.deadline)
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
    client: Option<Client>,
}

impl Server for Real {
    fn now(&self) -> Instant {
        Instant::now()
    }

    fn answers(&mut self) -> bool {
        // The file first: that is one cheap call while there is none.
        let up = |p: &PathBuf| p.exists() && UnixStream::connect(p).is_ok();
        self.sockets.iter().any(up)
    }

    fn open(&mut self) -> bool {
        self.client = open_query();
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
        let mut watch = Watch::new(cfg, last, earliest, since);
        let f = flags.clone();
        let thread = std::thread::Builder::new()
            .name("bubbleton-audio-wait".into())
            .spawn(move || {
                let mut server = Real {
                    // Only PipeWire's libjack has this function; JACK2 has another socket.
                    sockets: request_rate_fn(|_| ())
                        .map(|()| sockets(|k| std::env::var(k).ok()))
                        .unwrap_or_default(),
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
        Watch::new(c, last, f.t0, f.t0)
    }
    const FOREVER: u64 = u64::MAX;

    #[test]
    fn a_missing_server_is_only_knocked_at() {
        let mut f = Fake::new(&[], vec![]);
        let mut w = watch(&cfg("", "Out"), &Mains::default(), &f);
        assert_eq!(f.run(&mut w, 3_600_000), None);
        // An hour: a client once a second at most, and the socket is looked at less often once
        // the server stays away.
        assert!(f.opens.len() <= 3600, "{}", f.opens.len());
        assert!(f.looks <= 41_000, "{}", f.looks);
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
        // Nothing ran yet, so more may follow: the once-a-second look decides.
        for c in [cfg("", ""), cfg("", "Out"), cfg("Mic", "Out")] {
            let mut f = Fake::new(&[(100, FOREVER)], list.clone());
            assert_eq!(f.run(&mut watch(&c, &Mains::default(), &f), 5000), Some(1000));
        }
    }

    /// Sound that returns sooner must not cost anybody their device. Whatever comes back in
    /// whatever order: before the main devices are complete, audio starts only at the moments the
    /// program looked at before, once a second.
    #[test]
    fn an_early_start_always_has_the_main_devices() {
        let last = mains(Some(dev("Mic", 2)), Some(dev("Out", 2)));
        let (mut early, mut without) = (0, 0);
        for other in (0..2500).step_by(170) {
            for half in (0..2500).step_by(170) {
                for mic in (0..2500).step_by(170) {
                    let full = half + 60;
                    let at = |t: u64| {
                        let some = |on: bool, d: Dev| on.then_some(d);
                        let out = if t >= full { dev("Out", 2) } else { dev("Out", 1) };
                        let play = [some(t >= other, dev("HDMI", 8)), some(t >= half, out)];
                        let play: Vec<_> = play.into_iter().flatten().collect();
                        (play, some(t >= mic, dev("Mic", 2)).into_iter().collect::<Vec<_>>())
                    };
                    let mut times = [other, half, full, mic];
                    times.sort();
                    let list = times.map(|t| (t, at(t).0, at(t).1)).to_vec();
                    for c in [cfg("Mic", "Out"), cfg("Mic", ""), cfg("", "")] {
                        let mut f = Fake::new(&[(0, FOREVER)], list.clone());
                        let start = f.run(&mut watch(&c, &last, &f), 9000).expect("ready");
                        let complete = start >= full && (c.wasapi_in.is_empty() || start >= mic);
                        assert!(complete || start.is_multiple_of(1000), "{times:?}: {start}");
                        early += !start.is_multiple_of(1000) as u32;
                        without += !complete as u32;
                    }
                }
            }
        }
        assert!(early > 0 && without > 0, "{early} {without}");
    }

    /// The program used to look once a second and take what was there. Whatever is missing or
    /// late, it never waits longer than that.
    #[test]
    fn never_later_than_a_look_once_a_second() {
        let last = mains(Some(dev("Mic", 2)), Some(dev("Out", 2)));
        for up in (0..3000).step_by(130) {
            for after in [0, 40, 450, 990, 1700] {
                for socket in [true, false] {
                    for want in [cfg("Mic", "Out"), cfg("Gone", ""), cfg("", ""), cfg("", "Gone")] {
                        for last in [&last, &Mains::default()] {
                            // A new device every 150 ms, so that the list does not rest.
                            let list =
                                (0..40).map(|n| (up + after + n * 150, vec![dev("Other", 1 + n as usize)], vec![]));
                            let mut f = Fake::new(&[(up, FOREVER)], list.collect());
                            f.socket = socket;
                            let at = f.run(&mut watch(&want, last, &f), 9000).expect("ready");
                            let old = (up + after).div_ceil(1000) * 1000;
                            assert!(at <= old, "{at} > {old}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn what_is_missing_and_what_is_back() {
        let last = mains(Some(dev("Mic", 2)), Some(dev("Out", 2)));
        // The configured names count, and the channels of the last run where the names agree.
        assert_eq!(Mains::expected(&cfg("Mic", ""), &last), last);
        assert_eq!(
            Mains::expected(&cfg("New", "Card"), &last),
            mains(Some(dev("New", 0)), Some(dev("Card", 0)))
        );
        assert_eq!(Mains::expected(&cfg("", ""), &Mains::default()), Mains::default());
        let want = Mains::expected(&cfg("Mic", "Out"), &last);
        // Another output, and half a microphone.
        let running = mains(Some(dev("Mic", 1)), Some(dev("HDMI", 8)));
        assert_eq!(want.missing(&running), want);
        assert_eq!(want.missing(&last), Mains::default());
        assert_eq!(
            want.missing(&mains(None, Some(dev("Out", 2)))),
            mains(last.input.clone(), None)
        );
        assert!(!want.back(&[dev("HDMI", 8), dev("Out", 1)], &[dev("Mic", 2)]));
        assert!(!want.back(&[dev("Out", 2)], &[dev("Mic", 1)]));
        assert!(want.back(&[dev("Out", 2)], &[dev("Mic", 2)]));
        assert!(!Mains::default().back(&[dev("Out", 2)], &[]));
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
        let mut w = Watch::new(&cfg("", ""), &last, f.t0 + RETRY, f.t0);
        assert_eq!(f.run(&mut w, 5000), Some(1000));
        assert_eq!(f.opens, [1000]);
    }

    #[test]
    fn a_server_without_a_known_socket_is_found_within_a_second() {
        let mut f = Fake::new(&[(20_500, FOREVER)], vec![(0, vec![dev("Out", 2)], vec![])]);
        f.socket = false;
        let last = mains(None, Some(dev("Out", 2)));
        let at = f.run(&mut watch(&cfg("", ""), &last, &f), 60_000).expect("ready");
        assert!(at - 20_500 <= 1000, "{at}");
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
