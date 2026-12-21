//! The eframe window: toolbar, the section as a wgpu paint callback, axes,
//! zoom and pan, and the cursor readout. Plane reads run on a worker thread
//! so the window keeps drawing while a large section decodes.

use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

use eframe::egui::{self, Color32, Pos2, Rect, Sense, Stroke, Vec2};
use eframe::egui_wgpu;
use segyrs::ReadAt;
use segyrs_draw::{
    effective_clip, fmt_num, wiggle_displacement, Axis, Colormap, PlaneSpec, Polarity, Section,
    Source, Wiggle, WIGGLE_MIN_SPACING,
};

use crate::gpu::{uniforms, Grid, SectionCallback};
use crate::state::{NavKey, ViewState};

const MARGIN_L: f32 = 64.0;
const MARGIN_B: f32 = 36.0;
const MARGIN_T: f32 = 8.0;
const MARGIN_R: f32 = 12.0;

type Reply = (PlaneSpec, Result<Section, String>);

/// Reads planes off the UI thread. Only the newest request is served.
struct Worker {
    tx: Sender<PlaneSpec>,
    rx: Receiver<Reply>,
}

impl Worker {
    fn spawn<R: ReadAt + 'static>(source: Arc<Source<R>>, ctx: egui::Context) -> Self {
        let (tx, req) = channel::<PlaneSpec>();
        let (out, rx) = channel::<Reply>();
        std::thread::Builder::new()
            .name("segyrs-view-read".into())
            .spawn(move || {
                while let Ok(spec) = req.recv() {
                    let spec = req.try_iter().last().unwrap_or(spec);
                    let r = source.section(&spec).map_err(|e| e.to_string());
                    if out.send((spec, r)).is_err() {
                        break;
                    }
                    ctx.request_repaint();
                }
            })
            .expect("spawn reader thread");
        Self { tx, rx }
    }
}

pub struct SectionApp<R: ReadAt + 'static> {
    pub state: ViewState<R>,
    worker: Option<Worker>,
    requested: Option<PlaneSpec>,
    grid: Option<Arc<Grid>>,
    version: u64,
    pub max_texture: usize,
    pub linear: bool,
    clip_text: f32,
    pub readout: String,
    pub interrupt: Option<crate::Interrupt>,
}

impl<R: ReadAt + 'static> SectionApp<R> {
    /// `threaded`: read planes on a worker thread (the window) or inline (tests).
    pub fn new(state: ViewState<R>, ctx: Option<&egui::Context>, max_texture: usize) -> Self {
        let worker = ctx.map(|c| Worker::spawn(state.source.clone(), c.clone()));
        let clip_text = state
            .style
            .clip
            .filter(|c| c.is_finite() && *c > 0.0)
            .unwrap_or(1.0);
        Self {
            state,
            worker,
            requested: None,
            grid: None,
            version: 0,
            max_texture,
            linear: false,
            clip_text,
            readout: String::new(),
            interrupt: None,
        }
    }

    fn accept(&mut self, s: Section) {
        self.version += 1;
        self.grid = Some(Arc::new(Grid::from_section(&s, self.version)));
        if self.state.style.clip.is_none() {
            self.clip_text = effective_clip(&s, &self.state.style);
        }
        self.state.section = Some(Arc::new(s));
        self.state.error = None;
    }

    /// Ask for the plane at this plot size if it is not the one already asked for.
    fn request(&mut self, pixels: (usize, usize)) {
        let cap = self.max_texture.max(1);
        let spec = self.state.spec((pixels.0.min(cap), pixels.1.min(cap)));
        if self.requested.as_ref() == Some(&spec) {
            return;
        }
        self.requested = Some(spec.clone());
        match &self.worker {
            Some(w) => {
                let _ = w.tx.send(spec);
            }
            None => match self.state.source.section(&spec) {
                Ok(s) => self.accept(s),
                Err(e) => self.state.error = Some(e.to_string()),
            },
        }
    }

    fn poll(&mut self) {
        let Some(w) = &self.worker else { return };
        if let Some((spec, r)) = w.rx.try_iter().last() {
            if self.requested.as_ref() == Some(&spec) {
                match r {
                    Ok(s) => self.accept(s),
                    Err(e) => self.state.error = Some(e),
                }
            }
        }
    }

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            let mut plane = self.state.plane;
            egui::ComboBox::from_id_salt("plane")
                .selected_text(self.state.planes[plane].name())
                .show_ui(ui, |ui| {
                    for (i, p) in self.state.planes.iter().enumerate() {
                        ui.selectable_value(&mut plane, i, p.name());
                    }
                });
            self.state.set_plane(plane);

            for (dim, mut i) in self.state.fixed() {
                let max = self.state.len_of(dim).saturating_sub(1);
                ui.separator();
                ui.label(dim.as_str());
                if ui.small_button("<").clicked() {
                    i = i.saturating_sub(1);
                }
                ui.add(egui::DragValue::new(&mut i).range(0..=max));
                if ui.small_button(">").clicked() {
                    i += 1;
                }
                self.state.set_index(dim, i);
                if let Some(c) = self.state.source.coords(dim) {
                    ui.weak(format!("= {}", c[self.state.index_of(dim)]));
                }
            }

            ui.separator();
            let mut auto = self.state.style.clip.is_none();
            ui.checkbox(&mut auto, "clip p98");
            self.state.style.clip = (!auto).then(|| {
                let speed = self.clip_text.abs().max(1e-6) * 0.01;
                ui.add(
                    egui::DragValue::new(&mut self.clip_text)
                        .speed(speed)
                        .range(f32::MIN_POSITIVE..=f32::MAX),
                );
                self.clip_text
            });
            ui.label("gain");
            ui.add(
                egui::DragValue::new(&mut self.state.style.gain)
                    .speed(0.02)
                    .range(0.01..=1000.0),
            );
            let mut rev = self.state.style.polarity == Polarity::Reversed;
            if ui.checkbox(&mut rev, "reverse").changed() {
                self.state.flip_polarity();
            }
            egui::ComboBox::from_id_salt("cmap")
                .selected_text(self.state.style.colormap.as_str())
                .show_ui(ui, |ui| {
                    for c in Colormap::ALL {
                        ui.selectable_value(&mut self.state.style.colormap, c, c.as_str());
                    }
                });
            egui::ComboBox::from_id_salt("wiggle")
                .selected_text(wiggle_label(self.state.style.wiggle))
                .show_ui(ui, |ui| {
                    for w in [Wiggle::Off, Wiggle::Line, Wiggle::Area] {
                        ui.selectable_value(&mut self.state.style.wiggle, w, wiggle_label(w));
                    }
                });
            ui.checkbox(&mut self.linear, "linear");
            if ui.button("reset zoom").clicked() {
                self.state.zoom = Default::default();
            }
        });
    }

    fn keys(&mut self, ui: &egui::Ui) {
        const KEYS: [(egui::Key, NavKey); 4] = [
            (egui::Key::ArrowLeft, NavKey::Left),
            (egui::Key::ArrowRight, NavKey::Right),
            (egui::Key::PageDown, NavKey::PageDown),
            (egui::Key::PageUp, NavKey::PageUp),
        ];
        ui.input(|i| {
            for (k, nav) in KEYS {
                if i.key_pressed(k) {
                    self.state.step(nav as i64);
                }
            }
        });
    }

    /// The whole window for one frame. Testable with a bare `egui::Context`.
    pub fn frame_ui(&mut self, ui: &mut egui::Ui) {
        if let Some(stop) = &self.interrupt {
            if (stop.0)() {
                ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
            }
            ui.ctx().request_repaint_after(crate::INTERRUPT_POLL);
        }
        self.poll();
        self.keys(ui);
        egui::Panel::top("toolbar").show(ui, |ui| self.toolbar(ui));
        egui::Panel::bottom("status").show(ui, |ui| {
            ui.horizontal(|ui| match &self.state.error {
                Some(e) => ui.colored_label(Color32::RED, e),
                None => ui.label(&self.readout),
            });
        });
        egui::CentralPanel::default().show(ui, |ui| self.plot(ui));
    }

    fn plot(&mut self, ui: &mut egui::Ui) {
        let full = ui.available_rect_before_wrap();
        let rect = Rect::from_min_max(
            full.min + Vec2::new(MARGIN_L, MARGIN_T),
            full.max - Vec2::new(MARGIN_R, MARGIN_B),
        );
        if rect.width() < 4.0 || rect.height() < 4.0 {
            return;
        }
        let ppp = ui.ctx().pixels_per_point();
        self.request((
            (rect.width() * ppp).round() as usize,
            (rect.height() * ppp).round() as usize,
        ));
        let resp = ui.allocate_rect(rect, Sense::click_and_drag());

        // Zoom with the wheel around the cursor, pan by dragging, reset on double click.
        if let Some(p) = resp.hover_pos() {
            let f = ((p - rect.min) / rect.size()).clamp(Vec2::ZERO, Vec2::splat(1.0));
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll != 0.0 {
                self.state
                    .zoom
                    .zoom((-(scroll as f64) / 200.0).exp(), f.x as f64, f.y as f64);
            }
        }
        if resp.dragged() {
            let d = resp.drag_delta() / rect.size();
            self.state.zoom.pan(-d.x as f64, -d.y as f64);
        }
        if resp.double_clicked() {
            self.state.zoom = Default::default();
        }

        let Some(section) = self.state.section.clone() else {
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "reading...",
                egui::FontId::default(),
                ui.visuals().text_color(),
            );
            return;
        };
        let clip = effective_clip(&section, &self.state.style);
        if let Some(grid) = &self.grid {
            ui.painter().add(egui_wgpu::Callback::new_paint_callback(
                rect,
                SectionCallback {
                    grid: grid.clone(),
                    uniforms: uniforms(clip, &self.state.style, self.linear),
                },
            ));
        }
        self.wiggles(ui, rect, &section, clip);
        self.axes(ui, rect, &section);

        self.readout = match resp.hover_pos() {
            Some(p) => {
                let px = ((p.x - rect.min.x) / rect.width() * section.pixels.0 as f32) as usize;
                let py = ((p.y - rect.min.y) / rect.height() * section.pixels.1 as f32) as usize;
                self.state.readout(px, py).unwrap_or_default()
            }
            None => format!(
                "{}  clip ±{clip} ({})  grid {}x{}",
                section.title(),
                if self.state.style.clip.is_some() {
                    "set"
                } else {
                    "p98 of view"
                },
                section.width,
                section.height
            ),
        };
    }

    /// Wiggle lines with egui's painter when every trace has 3 points of room.
    fn wiggles(&self, ui: &egui::Ui, rect: Rect, s: &Section, clip: f32) {
        if self.state.style.wiggle == Wiggle::Off || s.width == 0 || s.height == 0 {
            return;
        }
        let Some(traces) = &s.column_traces else {
            return;
        };
        let spacing = rect.width() / s.width as f32;
        if spacing < WIGGLE_MIN_SPACING {
            return;
        }
        let exc = self.state.style.xcur * spacing;
        let flip = self.state.style.polarity == Polarity::Reversed;
        let row_h = rect.height() / s.height as f32;
        let painter = ui.painter();
        for (c, t) in traces.iter().enumerate().take(s.width) {
            if t.is_none() {
                continue;
            }
            let xc = rect.min.x + (c as f32 + 0.5) * spacing;
            let pts: Vec<Pos2> = (0..s.height)
                .map(|r| {
                    let dx = wiggle_displacement(s.value(c, r), clip, exc, flip);
                    Pos2::new(xc + dx, rect.min.y + (r as f32 + 0.5) * row_h)
                })
                .collect();
            if self.state.style.wiggle == Wiggle::Area {
                for p in pts.iter().filter(|p| p.x > xc) {
                    let r = Rect::from_min_max(
                        Pos2::new(xc, p.y - row_h * 0.5),
                        Pos2::new(p.x, p.y + row_h * 0.5),
                    );
                    painter.rect_filled(r, 0.0, Color32::BLACK);
                }
            }
            painter.add(egui::Shape::line(pts, Stroke::new(1.0, Color32::BLACK)));
        }
    }

    fn axes(&self, ui: &egui::Ui, rect: Rect, s: &Section) {
        let painter = ui.painter();
        let ink = ui.visuals().text_color();
        let stroke = Stroke::new(1.0, ink);
        let font = egui::FontId::monospace(11.0);
        let text = |pos, align, label: &str| painter.text(pos, align, label, font.clone(), ink);
        painter.rect_stroke(rect, 0.0, stroke, egui::StrokeKind::Outside);
        for (f, label) in ticks(&s.x, (rect.width() / 90.0) as usize) {
            let x = rect.min.x + f * rect.width();
            painter.line_segment(
                [Pos2::new(x, rect.max.y), Pos2::new(x, rect.max.y + 4.0)],
                stroke,
            );
            text(
                Pos2::new(x, rect.max.y + 5.0),
                egui::Align2::CENTER_TOP,
                &label,
            );
        }
        for (f, label) in ticks(&s.y, (rect.height() / 50.0) as usize) {
            let y = rect.min.y + f * rect.height();
            painter.line_segment(
                [Pos2::new(rect.min.x - 4.0, y), Pos2::new(rect.min.x, y)],
                stroke,
            );
            text(
                Pos2::new(rect.min.x - 6.0, y),
                egui::Align2::RIGHT_CENTER,
                &label,
            );
        }
        text(
            Pos2::new(rect.center().x, rect.max.y + 20.0),
            egui::Align2::CENTER_TOP,
            &s.x.name,
        );
        text(
            Pos2::new(rect.min.x - MARGIN_L + 2.0, rect.min.y - MARGIN_T),
            egui::Align2::LEFT_TOP,
            &s.y.name,
        );
    }
}

fn wiggle_label(w: Wiggle) -> &'static str {
    match w {
        Wiggle::Off => "no wiggle",
        Wiggle::Line => "wiggle",
        Wiggle::Area => "wiggle + area",
    }
}

fn ticks(a: &Axis, n: usize) -> impl Iterator<Item = (f32, String)> + '_ {
    let len = a.labels.len();
    let k = match len {
        0 => 0,
        1 => 1,
        _ => n.clamp(2, len),
    };
    (0..k).map(move |i| {
        let p = if k <= 1 { 0 } else { i * (len - 1) / (k - 1) };
        ((p as f32 + 0.5) / len as f32, fmt_num(a.labels[p]))
    })
}

impl<R: ReadAt + 'static> eframe::App for SectionApp<R> {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.frame_ui(ui);
    }
}
