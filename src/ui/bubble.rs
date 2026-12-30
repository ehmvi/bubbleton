//! The bubble faders: how each one moves, when it bursts, and what the glass shows.
//! [`super::glass`] paints them.
use super::App;
use super::glass::{self, Glass};
use super::strip::{BUBBLE_PT, BUBBLE_R as R, db_peak, source_colour};
use super::style::{bold, col, contrast, mix, theme};
use crate::model::{Kind, Out, Theme};
use eframe::egui::{self, Align2, Color32, Pos2, Rect, Stroke, pos2, vec2};
use std::collections::HashMap;
use std::f32::consts::TAU;

/// State owned by this module.
#[derive(Default)]
pub struct State {
    /// By strip id.
    bubbles: HashMap<u32, Bubble>,
    /// Each strip's part of the main mix by strip id, smoothed.
    shares: HashMap<u32, f32>,
    /// Filled while the strips are drawn, painted after the last one.
    frame: Vec<Glass>,
    /// Strip index and rail x of the bubbles that just burst.
    bursts: Vec<(usize, f32)>,
    /// Written over the glass: place, clip, text and colour.
    values: Vec<(Pos2, Rect, String, Color32)>,
    /// By text, strip and source colour (and whether the fader is a blood drop): finding a
    /// readable tint is too slow for every frame.
    looks: HashMap<([[u8; 3]; 3], bool), Look>,
    glass: glass::Painter,
}

/// The colours of a bubble.
#[derive(Clone, Copy)]
pub struct Look {
    tint: [u8; 3],
    /// For the value.
    pub ink: Color32,
}

/// One fader's bubble. The volume changes at once; only the picture follows on a spring.
pub struct Bubble {
    pub y: f32,
    vy: f32,
    /// 0 when burst, 1 at rest.
    pub size: f32,
    vsize: f32,
    wobble: f32,
    /// Time of the soap film in seconds. It stops in silence.
    phase: f32,
    on: bool,
    burst: Option<Burst>,
    seen: bool,
}

struct Burst {
    y: f32,
    t: f32,
    /// Captured when the drop bursts, so a theme change mid-splatter stays coherent.
    blood: bool,
}

/// What a bubble has to follow this frame.
pub struct Aim {
    pub y: f32,
    pub on: bool,
    pub dragged: bool,
    /// 0 in silence, 1 near full scale.
    pub heat: f32,
}

/// How far above silence the skin starts to ripple.
pub fn heat(peak: f32) -> f32 {
    ((db_peak(peak) + 42.0) / 40.0).clamp(0.0, 1.0)
}

impl Bubble {
    fn at_rest(aim: &Aim) -> Bubble {
        Bubble {
            y: aim.y,
            vy: 0.0,
            size: if aim.on { 1.0 } else { 0.0 },
            vsize: 0.0,
            wobble: 0.0,
            phase: 0.0,
            on: aim.on,
            burst: None,
            seen: true,
        }
    }

    /// One frame of `dt` seconds for a soap bubble.
    #[cfg_attr(not(test), allow(dead_code))]
    fn step(&mut self, dt: f32, aim: &Aim) -> bool {
        self.step_with(dt, aim, false)
    }

    /// One frame of `dt` seconds. True while the bubble moves, and so needs the next frame.
    /// Blood drops are heavier and more viscous: slower, syrupy follow and soft coalescing.
    fn step_with(&mut self, dt: f32, aim: &Aim, blood: bool) -> bool {
        let dt = dt.clamp(0.0, 0.05);
        self.seen = true;
        if aim.on != self.on {
            self.on = aim.on;
            self.vsize = 0.0;
            if aim.on {
                if blood {
                    (self.size, self.wobble) = (0.08, 0.45);
                } else {
                    (self.size, self.wobble) = (0.05, 0.6);
                }
            } else {
                self.size = 0.0;
                self.burst = Some(Burst {
                    y: self.y,
                    t: 0.0,
                    blood,
                });
            }
        }
        let (stiff, damp) = match (blood, aim.dragged) {
            (true, true) => (640.0, 36.0),
            (true, false) => (175.0, 15.5),
            (false, true) => (900.0, 42.0),
            (false, false) => (260.0, 15.0),
        };
        // Small steps: the stiff spring would overshoot in one step of an idle frame.
        const STEPS: usize = 8;
        let h = dt / STEPS as f32;
        for _ in 0..STEPS {
            self.vy += (stiff * (aim.y - self.y) - damp * self.vy) * h;
            self.y += self.vy * h;
            if self.on {
                let (grow, settle) = if blood { (115.0, 14.5) } else { (190.0, 11.0) };
                self.vsize += (grow * (1.0 - self.size) - settle * self.vsize) * h;
                self.size = (self.size + self.vsize * h).max(0.0);
            }
        }
        let decay = if blood { 2.4 } else { 3.2 };
        let excite = if blood {
            (self.vy.abs() / 52_000.0).min(0.05)
        } else {
            (self.vy.abs() / 60_000.0).min(0.05)
        };
        self.wobble = (self.wobble * (-decay * dt).exp() + excite).min(1.0);
        if self.on && aim.heat > 0.0 {
            self.phase = (self.phase + dt) % 1000.0;
        } else if self.wobble > 0.0 {
            // The wobble uses the same clock.
            self.phase = (self.phase + dt * self.wobble.min(0.2) * 5.0) % 1000.0;
        }
        if let Some(b) = &mut self.burst {
            b.t += dt;
            if b.t >= b.life() {
                self.burst = None;
            }
        }
        let still = (self.y - aim.y).abs() < 0.05
            && self.vy.abs() < 1.0
            && self.wobble < 0.02
            && (!self.on || ((self.size - 1.0).abs() < 0.004 && self.vsize.abs() < 0.05));
        if still {
            (self.y, self.vy, self.wobble, self.vsize) = (aim.y, 0.0, 0.0, 0.0);
            self.size = if self.on { 1.0 } else { 0.0 };
        }
        !still || self.burst.is_some()
    }

    /// The bubble leans into its speed: signed, positive when falling with the pointer, negative
    /// when rising. Blood drops stretch further downward and resist the upward pull.
    fn stretch(&self, blood: bool) -> f32 {
        if blood {
            let raw = self.vy / (R * 36.0);
            if raw >= 0.0 {
                raw.min(0.48)
            } else {
                (raw * 0.75).max(-0.36)
            }
        } else {
            (self.vy / (R * 52.0)).clamp(-0.34, 0.34)
        }
    }
}

impl Burst {
    const LIFE: f32 = 0.6;
    const BLOOD_LIFE: f32 = 0.85;
    const DROPS: u32 = 26;

    fn life(&self) -> f32 {
        if self.blood { Self::BLOOD_LIFE } else { Self::LIFE }
    }

    /// A ring that opens and droplets that fall, all computed from the age alone.
    fn paint(&self, p: &egui::Painter, x: f32, seed: u32, colour: Color32) {
        if self.blood {
            self.paint_blood(p, x, seed);
            return;
        }
        let c = pos2(x, self.y);
        let ring = self.t * 2.6;
        if ring < 1.0 {
            let stroke = Stroke::new(2.5 * (1.0 - ring), colour.gamma_multiply(1.0 - ring));
            p.circle_stroke(c, R * (1.0 + 0.9 * ring), stroke);
        }
        let fade = 1.0 - self.t / Self::LIFE;
        let mut rng = seed.wrapping_mul(2_654_435_761) | 1;
        let mut random = || {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (rng >> 16) as f32 / 65_536.0
        };
        for i in 0..Self::DROPS {
            let a = i as f32 / Self::DROPS as f32 * TAU + random() * 0.2;
            let speed = R * (3.0 + random() * 7.0);
            let radius = R * (0.03 + random() * 0.08);
            let dir = egui::Vec2::angled(a);
            let fall = vec2(0.0, R * (9.0 * self.t - 2.0) * self.t);
            let at = c + dir * (R + speed * self.t) + fall;
            p.circle(
                at,
                radius,
                colour.gamma_multiply(0.4 * fade),
                Stroke::new(0.8, Color32::from_white_alpha((170.0 * fade) as u8)),
            );
        }
    }

    /// A wet crimson blot, heavy falling droplets and slow viscous drips down the rail.
    fn paint_blood(&self, p: &egui::Painter, x: f32, seed: u32) {
        let c = pos2(x, self.y);
        let fade = (1.0 - self.t / Self::BLOOD_LIFE).clamp(0.0, 1.0);
        let mut rng = seed.wrapping_mul(2_654_435_761) | 1;
        let mut random = || {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (rng >> 16) as f32 / 65_536.0
        };
        let crimson = |t: f32| mix([177, 13, 36], [220, 31, 58], t.clamp(0.0, 1.0));
        let rgba = |rgb: [u8; 3], a: f32| {
            Color32::from_rgba_unmultiplied(rgb[0], rgb[1], rgb[2], (a.clamp(0.0, 1.0) * 255.0) as u8)
        };

        // Impact blot: dark dried outer ring, bright arterial core and sharp radial spray spikes.
        let blot = (self.t / (Self::BLOOD_LIFE * 0.48)).min(1.0);
        let blot_a = 1.0 - blot;
        if blot_a > 0.0 {
            let spread = R * (0.36 + 0.88 * blot);
            p.circle_filled(c, R * (0.56 + 0.28 * blot), rgba([92, 5, 18], blot_a * 0.84));
            p.circle_filled(c, R * (0.38 + 0.18 * blot), rgba([204, 18, 42], blot_a * 0.72));
            const SPIKES: usize = 8;
            for i in 0..SPIKES {
                let a = i as f32 / SPIKES as f32 * TAU + (random() - 0.5) * 0.6;
                let dir = egui::Vec2::angled(a);
                let reach = spread * (0.95 + random() * 0.65);
                let tip = c + dir * reach;
                let w = (2.4 - 1.5 * blot).max(0.6);
                p.line_segment(
                    [c + dir * (R * 0.25), tip],
                    Stroke::new(w, rgba(crimson(random()), blot_a * 0.82)),
                );
                let lobe = R * (0.11 + random() * 0.14) * (1.0 - 0.55 * blot);
                p.circle_filled(tip, lobe, rgba([132, 8, 26], blot_a * 0.75));
            }
        }

        // Viscous rail drips: slow, uneven beads leaving a thinning dark-crimson vein trail.
        const DRIPS: usize = 4;
        for i in 0..DRIPS {
            let offset = (random() * 2.0 - 1.0) * 2.5;
            let delay = random() * 0.09 + i as f32 * 0.025;
            let span = R * (3.1 + random() * 0.8);
            let local = (self.t - delay).max(0.0) / Self::BLOOD_LIFE;
            let progress = local.clamp(0.0, 1.0);
            if progress >= 1.0 {
                continue;
            }
            let y = self.y + R * 0.55 + span * (progress + 0.35 * progress * progress);
            let alpha = (1.0 - progress).powf(0.7);
            let trail = rgba([139, 10, 29], alpha * 0.5);
            p.vline(
                x + offset,
                (self.y + R * 0.35)..=y,
                Stroke::new(1.9 * (1.0 - 0.45 * progress), trail),
            );
            let bead = R * (0.085 + 0.055 * (1.0 - progress));
            let bead_col = rgba(crimson(0.35 + 0.4 * progress), alpha);
            p.circle_filled(pos2(x + offset, y), bead, bead_col);
            p.circle_filled(
                pos2(x + offset - bead * 0.28, y - bead * 0.3),
                (bead * 0.3).max(0.35),
                rgba([255, 238, 236], alpha * 0.72),
            );
        }

        // Heavy falling droplets, biased downward, with stronger gravity and crimson depth.
        for i in 0..Self::DROPS {
            let a = i as f32 / Self::DROPS as f32 * TAU + (random() - 0.5) * 0.5;
            let speed = R * (2.0 + random() * 6.5);
            let radius = R * (0.035 + random() * 0.075);
            let hue = random();
            let dir = (egui::Vec2::angled(a) + vec2(0.0, 0.4)).normalized();
            let fall = vec2(0.0, R * (18.0 * self.t - 1.2) * self.t);
            let at = c + dir * (R * 0.62 + speed * self.t) + fall;
            let vel = dir * speed + vec2(0.0, R * (36.0 * self.t - 1.2));
            let alpha = fade.sqrt();
            let rgb = crimson(hue);
            let colour = rgba(rgb, alpha);
            let speed_len = vel.length();
            if speed_len > 1.0 {
                let away = vel / speed_len;
                let tail = (speed_len * 0.016).min(R * 0.44);
                p.line_segment([at - away * tail, at], Stroke::new(radius * 1.45, colour));
            }
            p.circle_filled(at, radius, colour);
            p.circle_filled(
                at + vec2(-radius * 0.28, -radius * 0.3),
                (radius * 0.32).max(0.35),
                rgba([255, 240, 238], alpha * 0.78),
            );
        }
    }
}

/// Arterial crimson the blood drops and rail are built around.
pub(super) const BLOOD_ARTERIAL: [u8; 3] = [220, 31, 58];
/// The thick venous core the blood shader shows behind the dB value.
const BLOOD_CORE: [u8; 3] = [52, 7, 15];
/// Off-white ink that stays crisp on the dark venous core.
const BLOOD_INK: [u8; 3] = [237, 236, 231];

/// A track colour shifted into blood: mostly arterial crimson, with a little of the track's own
/// hue so sources stay distinguishable as garnet, oxblood, vermilion, ruby or claret.
pub(super) fn blood_colour(source: [u8; 3]) -> [u8; 3] {
    mix(source, BLOOD_ARTERIAL, 0.82)
}

/// `source` as it colours the bubble: darkened on dark strips, lightened on light ones, until the
/// value stays readable. In the blood theme every drop is shifted into wet crimson.
fn tint(t: &Theme, source: [u8; 3], strip: [u8; 3]) -> [u8; 3] {
    if t.fader.is_blood() {
        return blood_colour(source);
    }
    let ink = value_ink(t, strip);
    let end = if ink == Color32::WHITE { [0; 3] } else { [255; 3] };
    (0..=14)
        .map(|step| mix(source, end, step as f32 * 0.05))
        .find(|c| contrast(middle(t, *c, strip), ink) >= 4.5)
        .unwrap_or(source)
}

/// The bubble behind the value, as the shader makes it: the strip seen through the tint, some of
/// the tint itself, and a little of the film. A blood drop's thick core is deep venous crimson.
fn middle(t: &Theme, tint: [u8; 3], strip: [u8; 3]) -> Color32 {
    if t.fader.is_blood() {
        let core = mix(BLOOD_CORE, tint, 0.14);
        return col(mix(core, strip, 0.04));
    }
    let linear = |v: u8| (f32::from(v) / 255.0).powf(2.2);
    let mut out = [0; 3];
    for ((o, tint), strip) in out.iter_mut().zip(tint).zip(strip) {
        let body = linear(tint);
        let through = linear(strip) * body.max(0.012).powf(0.35 * 0.87);
        let v = 0.92 * through + 0.08 * 1.07 * body + 0.02;
        *o = (255.0 * v.min(1.0).powf(1.0 / 2.2)) as u8;
    }
    col(out)
}

/// How the colour `source` shows on a strip of the colour `strip`.
pub fn look(app: &mut App, source: [u8; 3], strip: [u8; 3]) -> Look {
    let looks = &mut app.bubbles.looks;
    // Themes can be edited at will: do not keep every colour ever tried.
    if looks.len() > 100 {
        looks.clear();
    }
    let t = theme();
    *looks
        .entry(([t.text, strip, source], t.fader.is_blood()))
        .or_insert_with(|| Look {
            tint: tint(&t, source, strip),
            ink: value_ink(&t, strip),
        })
}

/// The value in the bubble: white, or the theme's dark text on a light strip. On blood the
/// venous core is always dark, so it uses the off-white ink.
fn value_ink(t: &Theme, strip: [u8; 3]) -> Color32 {
    if t.fader.is_blood() {
        let ink = col(BLOOD_INK);
        return if contrast(col(strip), ink) >= 4.5 {
            ink
        } else {
            Color32::WHITE
        };
    }
    if contrast(col(strip), Color32::WHITE) >= 4.5 {
        Color32::WHITE
    } else {
        col(t.text)
    }
}

/// Each strip's part of what the Main plays, by power. All zero in silence.
fn shares(app: &App) -> Vec<f32> {
    let mut v: Vec<f32> = app
        .chans
        .iter()
        .map(|c| {
            let peak = c.disp[0].max(c.disp[1]);
            let heard = c.s.kind != Kind::Master && c.s.parent == 0 && c.s.active && c.s.out == Out::Master;
            if heard && heat(peak) > 0.0 { peak * peak } else { 0.0 }
        })
        .collect();
    let sum: f32 = v.iter().sum();
    if sum > 0.0 {
        v.iter_mut().for_each(|s| *s /= sum);
    }
    v
}

impl State {
    /// The colours mixed into the Main have faded out. A bubble that moves asks for its frames.
    pub fn settled(&self) -> bool {
        self.shares.values().all(|share| *share == 0.0)
    }

    #[cfg(test)]
    pub fn share(&self, id: u32) -> f32 {
        self.shares.get(&id).copied().unwrap_or(0.0)
    }
}

/// Before the first strip of a frame: who plays into the Main, and how much.
pub fn begin(app: &mut App, ui: &egui::Ui) {
    // Capped as in `Bubble::step`: the first frame after a rest starts the fade, not ends it.
    let follow = 1.0 - (-6.0 * ui.input(|inp| inp.unstable_dt).min(0.05)).exp();
    let old = std::mem::take(&mut app.bubbles.shares);
    app.bubbles.shares = shares(app)
        .into_iter()
        .zip(&app.chans)
        .map(|(aim, c)| {
            let now = old.get(&c.s.id).copied().unwrap_or(0.0);
            let next = now + (aim - now) * follow;
            (c.s.id, if (aim - next).abs() < 0.004 { aim } else { next })
        })
        .collect();
}

/// Moves the bubble of strip `i`, whose rail is at `x`. Returns its height and its size.
pub fn advance(app: &mut App, ui: &egui::Ui, i: usize, x: f32, aim: &Aim) -> (f32, f32) {
    let dt = ui.input(|inp| inp.unstable_dt);
    let id = app.chans[i].s.id;
    let blood = theme().fader.is_blood();
    let b = app.bubbles.bubbles.entry(id).or_insert_with(|| Bubble::at_rest(aim));
    if b.step_with(dt, aim, blood) {
        ui.ctx().request_repaint();
    }
    if b.burst.is_some() {
        app.bubbles.bursts.push((i, x));
    }
    (b.y, b.size)
}

/// Puts the glass of strip `i` over what the strip has drawn. `behind` stands for everything
/// near the bubble that can change: the picture is kept while it and the bubble stay the same.
pub fn cover(app: &mut App, i: usize, x: f32, clip: Rect, heat: f32, strip: [u8; 3], behind: u64) {
    let source = source_colour(app, i);
    let Look { tint, ink } = look(app, source, strip);
    let master = app.chans[i].s.kind == Kind::Master;
    let mut parts = [([0; 3], 0.0); 3];
    if master {
        let mut heard: Vec<(usize, f32)> = (0..app.chans.len())
            .filter_map(|k| Some((k, *app.bubbles.shares.get(&app.chans[k].s.id)?)))
            .filter(|(_, share)| *share > 0.0)
            .collect();
        heard.sort_by(|a, b| b.1.total_cmp(&a.1));
        heard.truncate(parts.len());
        // In strip order, so that two equal sources do not swap places.
        heard.sort_by_key(|h| h.0);
        for (part, (k, share)) in parts.iter_mut().zip(heard) {
            let source = source_colour(app, k);
            *part = (look(app, source, strip).tint, share);
        }
    }
    let id = app.chans[i].s.id;
    let blood = theme().fader.is_blood();
    let Some(b) = app.bubbles.bubbles.get(&id) else { return };
    if b.size < 0.03 {
        return;
    }
    app.bubbles.frame.push(Glass {
        id,
        centre: pos2(x, b.y),
        clip,
        radius: R * b.size * (1.0 + 0.04 * heat),
        stretch: b.stretch(blood),
        wobble: b.wobble * 0.1,
        heat,
        phase: b.phase,
        tint,
        strip,
        light: !blood && ink != Color32::WHITE,
        parts,
        behind,
        blood,
    });
}

/// Writes the value of a bubble on its glass.
pub fn value(app: &mut App, at: Pos2, clip: Rect, text: String, ink: Color32) {
    app.bubbles.values.push((at, clip, text, ink));
}

/// Paints the glass and the bursts over the finished strips. `area` is the mixer.
pub fn paint(app: &mut App, ui: &egui::Ui, area: Rect) {
    let p = ui.painter().with_clip_rect(area.intersect(ui.clip_rect()));
    let frame = std::mem::take(&mut app.bubbles.frame);
    app.bubbles.glass.paint(&p, frame);
    for (at, clip, text, ink) in std::mem::take(&mut app.bubbles.values) {
        let mut p = p.clone();
        // With the same clip, egui draws all the values at once.
        if !clip.contains_rect(Rect::from_center_size(at, vec2(2.0 * R, R))) {
            p.shrink_clip_rect(clip);
        }
        p.text(at, Align2::CENTER_CENTER, text, bold(BUBBLE_PT), ink);
    }
    for (i, x) in std::mem::take(&mut app.bubbles.bursts) {
        let id = app.chans[i].s.id;
        let source = source_colour(app, i);
        if let Some(burst) = app.bubbles.bubbles.get(&id).and_then(|b| b.burst.as_ref()) {
            let colour = if burst.blood {
                col(blood_colour(source))
            } else {
                col(source)
            };
            burst.paint(&p, x, id, colour);
        }
    }
    // Forget deleted strips, and those scrolled out of view.
    app.bubbles.bubbles.retain(|_, b| std::mem::take(&mut b.seen));
}

/// The place of a muted bubble: a dashed ring, clear of the scale's lines. On blood, a dashed
/// teardrop (bulbous bottom, rounded upper apex clinging to the rail) in dried crimson-ash.
pub fn paint_ring(p: &egui::Painter, c: Pos2, colour: Color32, strip: [u8; 3]) {
    let t = theme();
    if t.fader.is_blood() {
        let outline = teardrop(c);
        fill_fan(p, c, &outline, col(strip));
        let ash = col(mix(t.dim, t.cyan, 0.58));
        // A tiny dried bead where the pinched stem met the rail.
        p.circle_filled(c + vec2(0.0, -R * 0.9 * 1.40), 1.6, col(mix(t.off, t.cyan, 0.7)));
        const DASH: f32 = 4.6;
        const GAP: f32 = 3.1;
        let mut drawing = true;
        let mut remain = DASH;
        let n = outline.len();
        for i in 0..n {
            let a = outline[i];
            let b = outline[(i + 1) % n];
            let seg = b - a;
            let len = seg.length();
            if len <= f32::EPSILON {
                continue;
            }
            let mut at = 0.0;
            while at < len {
                let step = remain.min(len - at);
                if drawing {
                    let p0 = a + seg * (at / len);
                    let p1 = a + seg * ((at + step) / len);
                    p.line_segment([p0, p1], Stroke::new(1.5, ash));
                }
                at += step;
                remain -= step;
                if remain <= 1e-4 {
                    drawing = !drawing;
                    remain = if drawing { DASH } else { GAP };
                }
            }
        }
        return;
    }
    const DASHES: usize = 16;
    let r = R * 0.9;
    p.circle_filled(c, r, col(strip));
    for k in 0..DASHES {
        let at = |f: f32| c + r * egui::Vec2::angled((k as f32 + f) / DASHES as f32 * TAU);
        p.line_segment([at(0.0), at(0.5)], Stroke::new(1.5, colour));
    }
}

/// Closed outline of a blood drop matching `glass.frag`: heavy lower belly tapering into a taut
/// clinging stem at the top.
fn teardrop(c: Pos2) -> Vec<Pos2> {
    const N: usize = 48;
    let r = R * 0.9;
    (0..N)
        .map(|i| {
            let (y, x) = (i as f32 * TAU / N as f32).sin_cos();
            let neck = 1.0 - 0.70 * (-y).max(0.0).powf(1.85);
            let height = if y < 0.0 { 1.40 } else { 1.05 };
            c + r * vec2(x * neck, y * height)
        })
        .collect()
}

/// Fills a star-shaped polygon around `center` so concave waists triangulate cleanly.
fn fill_fan(p: &egui::Painter, center: Pos2, outline: &[Pos2], fill: Color32) {
    let mut mesh = egui::Mesh::default();
    mesh.colored_vertex(center, fill);
    for &pt in outline {
        mesh.colored_vertex(pt, fill);
    }
    let n = outline.len() as u32;
    for i in 0..n {
        mesh.add_triangle(0, 1 + i, 1 + (i + 1) % n);
    }
    p.add(egui::Shape::mesh(mesh));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{PALETTE, Theme};
    use crate::ui::style::PRESETS;

    fn aim(y: f32) -> Aim {
        Aim {
            y,
            on: true,
            dragged: false,
            heat: 0.0,
        }
    }

    fn frames_until_still(b: &mut Bubble, a: &Aim, dt: f32) -> usize {
        (1..400).find(|_| !b.step(dt, a)).expect("the bubble comes to rest")
    }

    #[test]
    fn a_still_and_silent_bubble_asks_for_nothing() {
        let a = aim(100.0);
        let mut b = Bubble::at_rest(&a);
        for _ in 0..50 {
            assert!(!b.step(0.033, &a));
        }
        assert_eq!((b.y, b.size, b.phase, b.stretch(false)), (100.0, 1.0, 0.0, 0.0));
        // Sound moves the film, but the regular frames are enough for it.
        let loud = Aim {
            heat: 0.5,
            ..aim(100.0)
        };
        assert!(!b.step(0.033, &loud));
        assert!(b.phase > 0.0);
    }

    #[test]
    fn it_follows_the_value_stretches_and_settles() {
        for (dt, dragged) in [(0.0166, true), (0.033, true), (0.033, false), (0.05, true)] {
            let mut b = Bubble::at_rest(&aim(100.0));
            let a = Aim { dragged, ..aim(300.0) };
            assert!(b.step(dt, &a));
            assert!(b.stretch(false) > 0.0 && b.y > 100.0);
            let n = frames_until_still(&mut b, &a, dt);
            assert!((n as f32) * dt < 3.0, "{n} frames of {dt}");
            assert_eq!((b.y, b.stretch(false), b.wobble), (300.0, 0.0, 0.0));
        }
    }

    #[test]
    fn mute_bursts_once_and_return_inflates() {
        let mut b = Bubble::at_rest(&aim(50.0));
        let off = Aim { on: false, ..aim(50.0) };
        assert!(b.step(0.033, &off));
        assert_eq!(b.size, 0.0);
        assert!(b.burst.is_some());
        frames_until_still(&mut b, &off, 0.033);
        assert!(b.burst.is_none());
        assert!(b.step(0.033, &aim(50.0)));
        assert!(b.size < 0.6 && b.burst.is_none());
        frames_until_still(&mut b, &aim(50.0), 0.033);
        assert_eq!(b.size, 1.0);
        // A strip that opens muted does not burst.
        assert!(Bubble::at_rest(&off).burst.is_none());
    }

    #[test]
    fn the_value_reads_in_every_colour_and_theme() {
        for (name, t) in PRESETS {
            for strip in [t.strip_bg, t.strip_sel] {
                for source in PALETTE {
                    let ratio = contrast(middle(&t, tint(&t, source, strip), strip), value_ink(&t, strip));
                    assert!(ratio >= 4.5, "{name} {source:?}: {ratio}");
                }
            }
        }
    }

    #[test]
    fn blood_drop_settles_with_heavier_viscosity_and_signed_stretch() {
        let a = Aim {
            dragged: true,
            ..aim(300.0)
        };
        // Moving down: positive stretch, physically capped, and trailing behind a soap bubble.
        let mut blood = Bubble::at_rest(&aim(100.0));
        let mut soap = Bubble::at_rest(&aim(100.0));
        assert!(blood.step_with(0.033, &a, true));
        assert!(soap.step_with(0.033, &a, false));
        assert!(blood.y > 100.0 && blood.y < soap.y);
        assert!(blood.stretch(true) > 0.0 && blood.stretch(true) <= 0.48);
        // Moving up: negative stretch resists with heavier viscous drag.
        let up = Aim {
            dragged: true,
            ..aim(0.0)
        };
        let mut rising = Bubble::at_rest(&aim(100.0));
        assert!(rising.step_with(0.033, &up, true));
        assert!(rising.y < 100.0);
        assert!(rising.stretch(true) < 0.0 && rising.stretch(true) >= -0.36);
        // Settles fully, then requests no more frames.
        let mut n = 0;
        while blood.step_with(0.033, &a, true) {
            n += 1;
            assert!(n < 400, "blood drop must come to rest");
        }
        assert_eq!((blood.y, blood.stretch(true), blood.wobble), (300.0, 0.0, 0.0));
        for _ in 0..20 {
            assert!(!blood.step_with(0.033, &a, true));
        }
        // Released snapping is syrupy but still settles.
        let release = aim(240.0);
        let mut n = 0;
        while blood.step_with(0.0166, &release, true) {
            n += 1;
            assert!(n < 800, "released blood drop must settle");
        }
        assert_eq!((blood.y, blood.wobble), (240.0, 0.0));
        assert!(!blood.step_with(0.0166, &release, true));
    }

    #[test]
    fn blood_mute_splatters_and_coalesces_on_return() {
        let mut b = Bubble::at_rest(&aim(50.0));
        let off = Aim { on: false, ..aim(50.0) };
        assert!(b.step_with(0.033, &off, true));
        assert_eq!(b.size, 0.0);
        let burst = b.burst.as_ref().expect("mute bursts into splatter");
        assert!(burst.blood);
        assert_eq!(burst.life(), Burst::BLOOD_LIFE);
        const { assert!(Burst::BLOOD_LIFE > Burst::LIFE) };
        let mut elapsed = 0.033;
        while b.burst.is_some() {
            assert!(b.step_with(0.033, &off, true) || b.burst.is_none());
            elapsed += 0.033;
            assert!(elapsed < 1.2, "blood splatter must finish");
        }
        assert!(
            (Burst::BLOOD_LIFE..Burst::BLOOD_LIFE + 0.1).contains(&elapsed),
            "blood splatter lasts {elapsed}s"
        );
        // Unmute: a small drop swells from the rail rather than popping out.
        assert!(b.step_with(0.033, &aim(50.0), true));
        assert!(b.size > 0.0 && b.size < 0.6 && b.burst.is_none());
        let mut n = 0;
        while b.step_with(0.033, &aim(50.0), true) {
            n += 1;
            assert!(n < 400, "blood drop must coalesce");
        }
        assert_eq!(b.size, 1.0);
        // A strip that opens muted does not splatter.
        assert!(Bubble::at_rest(&off).burst.is_none());
    }

    #[test]
    fn blood_value_reads_in_every_palette_colour() {
        let t = Theme::BLOOD;
        assert!(t.fader.is_blood());
        for strip in [t.strip_bg, t.strip_sel] {
            for source in PALETTE {
                let drop = tint(&t, source, strip);
                assert!(
                    drop[0] > drop[1].max(drop[2]),
                    "blood drop stays crimson for {source:?}: {drop:?}"
                );
                let bg = middle(&t, drop, strip);
                let ink = value_ink(&t, strip);
                let ratio = contrast(bg, ink);
                assert!(ratio >= 4.5, "{source:?} on {strip:?}: {ratio:.2}:1");
                assert!(ratio > 9.0, "{source:?} on {strip:?}: {ratio:.2}:1");
            }
        }
    }

    #[test]
    fn main_takes_the_colours_it_hears() {
        let mut app = App::blank(crate::model::Session::default());
        assert!(shares(&app).iter().all(|s| *s == 0.0));
        app.chans[0].disp = [0.5, 0.1];
        app.chans[1].disp = [0.5, 0.5];
        assert_eq!(shares(&app), vec![0.5, 0.5, 0.0, 0.0, 0.0]);
        app.chans[1].s.active = false;
        assert_eq!(shares(&app)[..2], [1.0, 0.0]);
    }
}
