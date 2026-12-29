//! Shared RL-8 compressor dashboard. Geometry is in design points, with one transform
//! for hit testing, labels, gauges and meters at either aspect ratio.
use super::{
    App,
    leveler::{digits, unlit},
    style::{col, mix as mix_rgb, mono, readable_on, theme, with_contrast},
};
use crate::{
    builtin::compressor::Compressor,
    device::{DeviceRef, Param, Processor},
    dsp::compressor::{DistMode, RATIO_COUNT, RATIO_LABELS, attack_ms, release_ms},
    model::Theme,
};
use eframe::egui::{
    self, Align2, Color32, CursorIcon, Painter, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, Ui, Vec2, vec2,
};
use std::f32::consts::PI;

pub(super) fn windows(app: &mut App, ctx: &egui::Context) {
    if app.panel_ui.compressors.is_empty() {
        return;
    }
    let builder = egui::ViewportBuilder::default()
        .with_inner_size([990.0, 330.0])
        .with_min_inner_size([540.0, 180.0])
        .with_resizable(true);
    app.panel_ui
        .compressors
        .devices()
        .for_each(|dev| app.rest_ui.shows(&dev));
    app.dirty |= app
        .panel_ui
        .compressors
        .show(ctx, &app.chans, "RL-8".into(), builder, |ui, dev, _| {
            let rect = ui.max_rect();
            ui.painter().rect_filled(rect, 0.0, col(theme().panel));
            dashboard(ui, rect, dev)
        });
}

const RATIO_TIPS: [&str; RATIO_COUNT] = [
    "1:1: no compression, only harmonic warmth.",
    "2:1: gentle leveling for voices and buses.",
    "3:1: smooth vocal and bass control.",
    "4:1: punchy all-round compression.",
    "6:1: firm, energetic control.",
    "10:1 (Opto): fast grab with a smooth two-stage optical release.",
    "20:1: hard peak limiting.",
    "NUKE: brickwall limiting that flattens everything.",
];

const MODE_TIPS: [&str; 3] = [
    "Dist 2: warm tube-like 2nd-order harmonics. Lights up red as you drive it.",
    "Dist 3: grittier tape-like 3rd-order harmonics. Lights up red as you drive it.",
    "HP: 80 Hz sidechain high-pass filter so plosives and sub-bass don't pump the compressor.",
];

/// Segments of the gain-reduction meter bar.
const SEGMENTS: usize = 24;
/// Bottom of the gain-reduction bar in dB.
const GR_RANGE: f32 = 24.0;
/// Idle and full-drive red colours for the Dist 2 / Dist 3 buttons.
const DIST_IDLE_RED: [u8; 3] = [118, 28, 30];
const DIST_HOT_RED: [u8; 3] = [255, 52, 44];

struct Layout {
    area: Rect,
    scale: f32,
    wide: bool,
}

impl Layout {
    fn new(rect: Rect) -> Self {
        let wide = rect.width() > 4.2 * rect.height();
        let size = if wide { vec2(460.0, 84.0) } else { vec2(660.0, 220.0) };
        let scale = (rect.width() / size.x).min(rect.height() / size.y);
        Self {
            area: Rect::from_center_size(rect.center(), size * scale),
            scale,
            wide,
        }
    }

    fn at(&self, x: f32, y: f32) -> Pos2 {
        self.area.min + vec2(x, y) * self.scale
    }

    fn rect(&self, x: f32, y: f32, w: f32, h: f32) -> Rect {
        Rect::from_min_size(self.at(x, y), vec2(w, h) * self.scale)
    }

    /// 0..=3 are the four rotary gauges (Input, Attack, Release, Output); 4 is the Mix bar.
    fn gauge(&self, i: usize) -> Rect {
        if i == 4 {
            return if self.wide {
                self.rect(360.0, 60.0, 93.0, 17.0)
            } else {
                self.rect(478.0, 128.0, 168.0, 26.0)
            };
        }
        if self.wide {
            let x = 6.0 + i as f32 * 62.0;
            self.rect(x, 5.0, 58.0, 74.0)
        } else {
            let x = 22.0 + i as f32 * 112.0;
            self.rect(x, 90.0, 104.0, 104.0)
        }
    }

    fn ratio_button(&self, i: usize) -> Rect {
        let (col_i, row_i) = (i % 4, i / 4);
        if self.wide {
            self.rect(260.0 + col_i as f32 * 49.0, 26.0 + row_i as f32 * 16.0, 46.0, 13.0)
        } else {
            self.rect(478.0 + col_i as f32 * 43.0, 18.0 + row_i as f32 * 28.0, 39.0, 22.0)
        }
    }

    /// 0 = Dist 2, 1 = Dist 3, 2 = HP.
    fn mode_button(&self, i: usize) -> Rect {
        if self.wide {
            match i {
                0 => self.rect(260.0, 60.0, 32.0, 17.0),
                1 => self.rect(295.0, 60.0, 32.0, 17.0),
                _ => self.rect(330.0, 60.0, 26.0, 17.0),
            }
        } else {
            match i {
                0 => self.rect(478.0, 84.0, 58.0, 26.0),
                1 => self.rect(542.0, 84.0, 58.0, 26.0),
                _ => self.rect(606.0, 84.0, 40.0, 26.0),
            }
        }
    }
}

fn angle(norm: f32) -> f32 {
    (0.75 + norm.clamp(0.0, 1.0) * 1.5) * PI
}

fn drag(value: f32, min: f32, max: f32, dy: f32, shift: bool) -> f32 {
    let travel = if shift { 1200.0 } else { 240.0 };
    (value - (max - min) * dy / travel).clamp(min, max)
}

fn gr_display_db(gr: f32) -> f32 {
    if !gr.is_finite() || gr.abs() < 0.05 {
        0.0
    } else {
        gr.clamp(-99.9, 0.0)
    }
}

fn gr_position(db: f32) -> f32 {
    (1.0 + db / GR_RANGE).clamp(0.0, 1.0)
}

fn gr_is_lit(position: f32, i: usize) -> bool {
    (i as f32 + 0.86) / SEGMENTS as f32 > position
}

/// Everything the RL-8 display shows of the live audio: GR in tenths, lit GR segments,
/// and quantized distortion glow step (0 when distortion is off).
pub(super) fn reading(comp: &Compressor) -> (i32, usize, i32) {
    let (gr, glow) = comp.meters();
    let db = gr_display_db(gr);
    let pos = gr_position(db);
    let lit = (0..SEGMENTS).filter(|&i| gr_is_lit(pos, i)).count();
    let dist_on = comp
        .params()
        .get(5)
        .is_some_and(|p| DistMode::from_param(p.get()) != DistMode::Off);
    let glow_step = if dist_on {
        (glow.clamp(0.0, 1.0) * 32.0).round() as i32
    } else {
        0
    };
    ((db * 10.0).round() as i32, lit, glow_step)
}

struct Display {
    p: Painter,
    layout: Layout,
    t: Theme,
}

impl Display {
    fn label(&self, at: Pos2, text: &str, size: f32, color: [u8; 3]) {
        if size >= 5.5 {
            self.p.text(at, Align2::CENTER_CENTER, text, mono(size), col(color));
        }
    }

    fn digit_color(&self, color: [u8; 3]) -> Color32 {
        col(with_contrast(color, self.t.field, 4.5))
    }

    fn segment(&self, points: [Pos2; 4], lit: bool, warning: bool) {
        let fill = if !lit {
            unlit(&self.t)
        } else if warning {
            col(self.t.orange)
        } else {
            col(self.t.cyan)
        };
        self.p.add(Shape::convex_polygon(points.to_vec(), fill, Stroke::NONE));
    }

    fn round(&self, rect: Rect, value: f32, label: &str, active: bool) {
        let s = self.layout.scale;
        let (centre, outer, inner, major, digit_h, label_y, label_sz) = if self.layout.wide {
            (
                Pos2::new(rect.center().x, rect.top() + 33.0 * s),
                25.0 * s,
                20.5 * s,
                19.0 * s,
                11.0 * s,
                rect.bottom() - 7.0 * s,
                8.0 * s,
            )
        } else {
            (
                Pos2::new(rect.center().x, rect.top() + 47.0 * s),
                48.0 * s,
                40.5 * s,
                37.5 * s,
                20.0 * s,
                rect.bottom() - 9.0 * s,
                10.5 * s,
            )
        };
        let norm = (value / 10.0).clamp(0.0, 1.0);
        let point = |t: f32, r: f32| centre + Vec2::angled(angle(t)) * r;
        let count = if self.layout.wide { 28 } else { 40 };
        for i in 0..count {
            let a = (i as f32 + 0.14) / count as f32;
            let b = (i as f32 + 0.86) / count as f32;
            let r_in = if i % 8 == 0 || i + 1 == count { major } else { inner };
            self.segment(
                [point(a, r_in), point(a, outer), point(b, outer), point(b, r_in)],
                (i as f32 / count as f32) < norm,
                i * 5 >= count * 4,
            );
        }
        let color = if active { self.t.text } else { self.t.cyan };
        digits(
            &self.p,
            centre - vec2(0.0, 1.0 * s),
            &format!("{value:.1}"),
            digit_h,
            self.digit_color(color),
        );
        self.label(Pos2::new(centre.x, label_y), label, label_sz, self.t.text);
    }

    fn mix_bar(&self, rect: Rect, value: f32, active: bool) {
        let s = self.layout.scale;
        let width = if self.layout.wide { 23.0 } else { 32.0 } * s;
        let color = if active { self.t.cyan } else { self.t.text };
        self.label(
            rect.left_center() + vec2(width * 0.45, 0.0),
            "MIX",
            if self.layout.wide { 8.5 } else { 11.0 } * s,
            color,
        );
        let count = if self.layout.wide { 14 } else { 20 };
        let step = (rect.width() - width) / count as f32;
        for i in 0..count {
            let centre = rect.left_center() + vec2(width + (i as f32 + 0.5) * step, 0.0);
            let block = Rect::from_center_size(centre, vec2(step * 0.72, rect.height() * 0.72));
            let lit = (i as f32 + 0.01) * (100.0 / count as f32) < value;
            self.p
                .rect_filled(block, 0.0, if lit { col(self.t.cyan) } else { unlit(&self.t) });
        }
    }

    fn meter(&self, gr: f32) {
        let layout = &self.layout;
        let s = layout.scale;
        let db = gr_display_db(gr);
        let pos = gr_position(db);
        if layout.wide {
            let bar = layout.rect(260.0, 7.0, 144.0, 13.0);
            let step = bar.width() / SEGMENTS as f32;
            for i in 0..SEGMENTS {
                let x0 = bar.left() + (i as f32 + 0.12) * step;
                let x1 = bar.left() + (i as f32 + 0.88) * step;
                let a = i as f32 / SEGMENTS as f32;
                self.segment(
                    [
                        Pos2::new(x0, bar.top()),
                        Pos2::new(x1, bar.top()),
                        Pos2::new(x1, bar.bottom()),
                        Pos2::new(x0, bar.bottom()),
                    ],
                    gr_is_lit(pos, i),
                    a < 0.34,
                );
            }
            digits(
                &self.p,
                layout.at(430.0, 13.5),
                &format!("{db:.1}"),
                10.5 * s,
                self.digit_color(self.t.text),
            );
        } else {
            self.label(layout.at(46.0, 26.0), "RL-8", 13.0 * s, self.t.text);
            for i in 0..3 {
                let y = 21.0 + i as f32 * 4.0;
                self.p.line_segment(
                    [layout.at(78.0, y), layout.at(114.0 - 7.0 * i as f32, y)],
                    Stroke::new(s, col(self.t.off)),
                );
            }
            let (x, width, base, height, rise) = (132.0, 240.0, 56.0, 26.0, 12.0);
            let top = |t: f32| layout.at(x + t * width, base - height - rise * (1.25 * t).min(1.0).sqrt());
            for i in 0..SEGMENTS {
                let a = (i as f32 + 0.1) / SEGMENTS as f32;
                let b = (i as f32 + 0.86) / SEGMENTS as f32;
                self.segment(
                    [
                        top(a),
                        top(b),
                        layout.at(x + b * width, base),
                        layout.at(x + a * width, base),
                    ],
                    gr_is_lit(pos, i),
                    a < 0.34,
                );
            }
            for &(t, text) in &[(0.02, "24"), (0.25, "18"), (0.5, "12"), (0.75, "6"), (1.0, "0")] {
                self.label(layout.at(x + t * width, base + 8.0), text, 8.5 * s, self.t.dim);
            }
            digits(
                &self.p,
                layout.at(418.0, 38.0),
                &format!("{db:.1}"),
                22.0 * s,
                self.digit_color(self.t.text),
            );
            self.label(layout.at(418.0, 64.0), "GR dB", 9.0 * s, self.t.dim);
        }
    }

    fn ratio_btn(&self, ui: &mut Ui, id: egui::Id, i: usize, param: &Param) -> bool {
        let rect = self.layout.ratio_button(i);
        let resp = ui
            .interact(rect, id.with(("ratio", i)), Sense::click())
            .on_hover_text(RATIO_TIPS[i]);
        let clicked = resp.clicked();
        if clicked {
            param.set(i as f32);
        }
        let selected = param.get().round() as usize == i;
        let active_col = if i == RATIO_COUNT - 1 {
            self.t.orange
        } else {
            self.t.cyan
        };
        let fill = if selected {
            col(active_col)
        } else if resp.hovered() {
            col(self.t.off)
        } else {
            col(self.t.panel)
        };
        let fg = if selected {
            readable_on(&self.t, self.t.field, fill)
        } else {
            col(self.t.text)
        };
        self.p.rect_filled(rect, 2.0, fill);
        let sz = if self.layout.wide { 8.5 } else { 10.0 } * self.layout.scale;
        if sz >= 5.5 {
            self.p
                .text(rect.center(), Align2::CENTER_CENTER, RATIO_LABELS[i], mono(sz), fg);
        }
        clicked
    }

    fn dist_btn(&self, ui: &mut Ui, id: egui::Id, slot: usize, target: DistMode, param: &Param, glow: f32) -> bool {
        let rect = self.layout.mode_button(slot);
        let resp = ui
            .interact(rect, id.with(("dist", slot)), Sense::click())
            .on_hover_text(MODE_TIPS[slot]);
        let clicked = resp.clicked();
        let active = DistMode::from_param(param.get()) == target;
        if clicked {
            param.set(if active { 0.0 } else { target as u8 as f32 });
        }
        let active = DistMode::from_param(param.get()) == target;
        let glow = if active { glow.clamp(0.0, 1.0) } else { 0.0 };
        let fill = if active {
            col(mix_rgb(DIST_IDLE_RED, DIST_HOT_RED, glow))
        } else if resp.hovered() {
            col(self.t.off)
        } else {
            col(self.t.panel)
        };
        self.p.rect_filled(rect, 2.0, fill);
        if active && glow > 0.05 {
            let alpha = (glow * 220.0).round().clamp(0.0, 255.0) as u8;
            self.p.rect_stroke(
                rect,
                2.0,
                Stroke::new(
                    1.5 * self.layout.scale,
                    Color32::from_rgba_unmultiplied(255, 68, 56, alpha),
                ),
                StrokeKind::Outside,
            );
        }
        let label = match (target, self.layout.wide) {
            (DistMode::Dist2, true) => "D2",
            (DistMode::Dist2, false) => "DIST 2",
            (DistMode::Dist3, true) => "D3",
            (DistMode::Dist3, false) => "DIST 3",
            _ => "",
        };
        let fg = if active {
            readable_on(&self.t, self.t.text, fill)
        } else {
            col(self.t.text)
        };
        let sz = if self.layout.wide { 8.5 } else { 10.0 } * self.layout.scale;
        if sz >= 5.5 {
            self.p.text(rect.center(), Align2::CENTER_CENTER, label, mono(sz), fg);
        }
        clicked
    }

    fn hp_btn(&self, ui: &mut Ui, id: egui::Id, param: &Param) -> bool {
        let rect = self.layout.mode_button(2);
        let resp = ui
            .interact(rect, id.with("hp"), Sense::click())
            .on_hover_text(MODE_TIPS[2]);
        let clicked = resp.clicked();
        if clicked {
            param.set(if param.get() >= 0.5 { 0.0 } else { 1.0 });
        }
        let on = param.get() >= 0.5;
        let fill = if on {
            col(self.t.cyan)
        } else if resp.hovered() {
            col(self.t.off)
        } else {
            col(self.t.panel)
        };
        let fg = if on {
            readable_on(&self.t, self.t.field, fill)
        } else {
            col(self.t.text)
        };
        self.p.rect_filled(rect, 2.0, fill);
        let sz = if self.layout.wide { 8.5 } else { 10.0 } * self.layout.scale;
        if sz >= 5.5 {
            self.p.text(rect.center(), Align2::CENTER_CENTER, "HP", mono(sz), fg);
        }
        clicked
    }
}

fn gauge_tip(i: usize, val: f32) -> String {
    match i {
        0 => "Input: turn up until it grabs.\nDrag up or down, Shift for fine steps, double-click to reset.".into(),
        1 => format!(
            "Attack: {:.2} ms (0 fastest, 10 slowest).\nDrag up or down, Shift for fine steps, double-click to reset.",
            attack_ms(val)
        ),
        2 => format!(
            "Release: {:.0} ms (0 fastest, 10 slowest).\nDrag up or down, Shift for fine steps, double-click to reset.",
            release_ms(val)
        ),
        3 => {
            "Output: make-up level (5.0 = 0 dB).\nDrag up or down, Shift for fine steps, double-click to reset.".into()
        }
        _ => {
            "Mix: blend in the untouched signal.\nDrag up or down, Shift for fine steps, double-click to reset.".into()
        }
    }
}

pub(super) fn dashboard(ui: &mut Ui, rect: Rect, dev: &DeviceRef) -> bool {
    let Some(comp) = dev.imp.as_any().downcast_ref::<Compressor>() else {
        return false;
    };
    let [input, attack, release, output, ratio, dist, hp, mix] = dev.imp.params() else {
        return false;
    };
    if !rect.is_positive() {
        return false;
    }
    let d = Display {
        p: ui.painter_at(rect),
        layout: Layout::new(rect),
        t: theme(),
    };
    let id = ui.scope_id().with(std::sync::Arc::as_ptr(dev));
    let radius = if d.layout.wide { 6.0 } else { 12.0 } * d.layout.scale;
    d.p.rect_filled(d.layout.area, radius, col(d.t.field));

    let mut changed = false;
    let labels = if d.layout.wide {
        ["IN", "ATK", "REL", "OUT", "MIX"]
    } else {
        ["INPUT", "ATTACK", "RELEASE", "OUTPUT", "MIX"]
    };
    for (i, param) in [input, attack, release, output, mix].into_iter().enumerate() {
        let area = d.layout.gauge(i);
        let old = param.get();
        let resp = ui
            .interact(area, id.with(("gauge", i)), Sense::click_and_drag())
            .on_hover_cursor(CursorIcon::ResizeVertical)
            .on_hover_text_at_pointer(gauge_tip(i, old));
        if resp.double_clicked() {
            param.set(param.default);
        } else if resp.dragged() {
            let dy = resp.drag_delta().y * ui.ctx().zoom_factor();
            param.set(drag(old, param.min, param.max, dy, ui.input(|inp| inp.modifiers.shift)));
        }
        let value = param.get();
        changed |= value != old;
        let active = resp.hovered() || resp.dragged();
        if i < 4 {
            d.round(area, value, labels[i], active);
        } else {
            d.mix_bar(area, value, active);
        }
    }

    for i in 0..RATIO_COUNT {
        changed |= d.ratio_btn(ui, id, i, ratio);
    }
    let (gr, glow) = comp.meters();
    changed |= d.dist_btn(ui, id, 0, DistMode::Dist2, dist, glow);
    changed |= d.dist_btn(ui, id, 1, DistMode::Dist3, dist, glow);
    changed |= d.hp_btn(ui, id, hp);
    d.meter(gr);

    if !d.layout.wide {
        let r_idx = (ratio.get().round().max(0.0) as usize).min(RATIO_COUNT - 1);
        let r_note = match r_idx {
            0 => "1:1 WARMTH",
            5 => "10:1 OPTO",
            7 => "NUKE LIMIT",
            _ => RATIO_LABELS[r_idx],
        };
        let d_note = match DistMode::from_param(dist.get()) {
            DistMode::Off => "CLEAN",
            DistMode::Dist2 => "TUBE",
            DistMode::Dist3 => "TAPE",
        };
        let status = if hp.get() >= 0.5 {
            format!("{r_note} · {d_note} · HP")
        } else {
            format!("{r_note} · {d_note}")
        };
        d.label(d.layout.at(562.0, 178.0), &status, 9.5 * d.layout.scale, d.t.dim);
    }

    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        device,
        model::{BUILTIN_8, PluginDesc},
    };
    use egui::{Event, pos2};

    #[test]
    fn layouts_fit_and_have_disjoint_targets() {
        for (w, h, wide) in [
            (660.0, 220.0, false),
            (990.0, 330.0, false),
            (540.0, 180.0, false),
            (460.0, 84.0, true),
            (460.0, 75.0, true),
            (920.0, 220.0, false),
        ] {
            let rect = Rect::from_min_size(pos2(12.0, 16.0), vec2(w, h));
            let layout = Layout::new(rect);
            assert_eq!(layout.wide, wide, "{w}x{h}");
            assert_eq!(layout.area.center(), rect.center());
            let targets: Vec<_> = (0..5)
                .map(|i| layout.gauge(i))
                .chain((0..RATIO_COUNT).map(|i| layout.ratio_button(i)))
                .chain((0..3).map(|i| layout.mode_button(i)))
                .collect();
            for (i, target) in targets.iter().enumerate() {
                assert!(
                    rect.contains_rect(*target),
                    "{w}x{h} target {i} out of bounds: {target:?}"
                );
                assert!(
                    targets[..i].iter().all(|other| !target.intersects(*other)),
                    "{w}x{h} target {i} overlaps earlier target"
                );
            }
        }
    }

    #[test]
    fn headless_drag_reset_ratio_and_dist_toggle() {
        for size in [vec2(460.0, 84.0), vec2(990.0, 330.0)] {
            let ctx = egui::Context::default();
            let dev = device::load(&PluginDesc::builtin(BUILTIN_8, "RL-8"), 48000.0, 128).unwrap();
            let rect = Rect::from_min_size(pos2(40.0, 80.0), size);
            let layout = Layout::new(rect);
            let mut t = 0.0;
            let mut frame = |events| {
                t += 0.025;
                let input = egui::RawInput {
                    time: Some(t),
                    events,
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1200.0, 600.0))),
                    ..Default::default()
                };
                let mut changed = false;
                ctx.run_ui(input, |ui| changed |= dashboard(ui, rect, &dev))
                    .textures_delta
                    .clear();
                changed
            };
            let press = |pos, pressed| Event::PointerButton {
                pos,
                pressed,
                button: egui::PointerButton::Primary,
                modifiers: Default::default(),
            };

            // Drag Input up by 24 px -> +1.0 (from 5.0 to 6.0).
            let centre = layout.gauge(0).center();
            let up = centre - vec2(0.0, 24.0);
            frame(vec![]);
            frame(vec![Event::PointerMoved(centre)]);
            frame(vec![press(centre, true)]);
            assert!(frame(vec![Event::PointerMoved(up)]));
            frame(vec![press(up, false)]);
            assert!((dev.imp.params()[0].get() - 6.0).abs() < 1e-4);

            // Double-click Input resets to default 5.0.
            frame(vec![Event::PointerMoved(centre)]);
            for _ in 0..2 {
                frame(vec![press(centre, true)]);
                frame(vec![press(centre, false)]);
            }
            assert_eq!(dev.imp.params()[0].get(), 5.0);

            // Click NUKE ratio button (index 7).
            let nuke = layout.ratio_button(7).center();
            frame(vec![Event::PointerMoved(nuke)]);
            frame(vec![press(nuke, true)]);
            assert!(frame(vec![press(nuke, false)]));
            assert_eq!(dev.imp.params()[4].get(), 7.0);

            // Click Dist 2 on, then click again to turn off; then Dist 3 on.
            let d2 = layout.mode_button(0).center();
            frame(vec![Event::PointerMoved(d2)]);
            frame(vec![press(d2, true)]);
            assert!(frame(vec![press(d2, false)]));
            assert_eq!(dev.imp.params()[5].get(), 1.0);
            frame(vec![press(d2, true)]);
            assert!(frame(vec![press(d2, false)]));
            assert_eq!(dev.imp.params()[5].get(), 0.0);

            let d3 = layout.mode_button(1).center();
            frame(vec![Event::PointerMoved(d3)]);
            frame(vec![press(d3, true)]);
            assert!(frame(vec![press(d3, false)]));
            assert_eq!(dev.imp.params()[5].get(), 2.0);
        }
    }
}
