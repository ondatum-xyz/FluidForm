//! egui side panel — mirrors the Python ControlsWindow tabs.
//!
//! `UiState` holds all mutable UI settings.  Call `UiState::panel()` once per
//! frame inside an `egui::Context::run` closure; the caller applies any changed
//! fields to the scene/renderer afterwards.

// ─────────────────────────────────────────────────────────────────────────────
//  QUALITY PRESET
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum QualityPreset {
    Low,
    Med,
    High,
}

impl QualityPreset {
    fn max_steps(self) -> u32 {
        match self {
            Self::Low  =>  64,
            Self::Med  => 256,
            Self::High => 512,
        }
    }

    fn shadow_steps(self) -> u32 {
        match self {
            Self::Low  =>  16,
            Self::Med  =>  64,
            Self::High => 128,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  SLICE STATE
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct SliceState {
    pub enabled:    bool,
    pub show_plane: bool,
    pub position:   f32,
    pub normal_x:   f32,
    pub normal_y:   f32,
    pub normal_z:   f32,
}

impl Default for SliceState {
    fn default() -> Self {
        Self {
            enabled:    false,
            show_plane: false,
            position:   0.0,
            normal_x:   0.0,
            normal_y:   1.0,
            normal_z:   0.0,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  UI STATE
// ─────────────────────────────────────────────────────────────────────────────

pub struct UiState {
    // Render quality
    pub quality:      QualityPreset,
    pub max_steps:    u32,
    pub over_relax:   f32,
    pub shadow_steps: u32,

    // Visibility
    pub show_ref_plane: bool,
    pub show_gizmo:     bool,

    // Slicing (currently display-only; wiring to shader is future work)
    pub slice: SliceState,

    // Export
    pub export_triggered: bool,
    pub export_path:      String,

    // Fluid sim (placeholder for future FluidSystem integration)
    pub fluid_playing: bool,
    pub fluid_step:    u64,

    // Diagnostics (set externally each frame)
    pub fps: f32,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            quality:      QualityPreset::Med,
            max_steps:    256,
            over_relax:   1.2,
            shadow_steps: 64,

            show_ref_plane: true,
            show_gizmo:     true,

            slice: SliceState::default(),

            export_triggered: false,
            export_path:      "output.stl".to_string(),

            fluid_playing: false,
            fluid_step:    0,

            fps: 0.0,
        }
    }
}

impl UiState {
    // ── Main panel ────────────────────────────────────────────────────────────

    /// Draw the side panel.  Call this inside `egui_ctx.run(input, |ctx| { … })`.
    pub fn panel(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("controls_panel")
            .default_width(230.0)
            .min_width(180.0)
            .show(ctx, |ui| {
                ui.heading("FluidForm");
                ui.label(
                    egui::RichText::new(format!("FPS: {:.1}", self.fps))
                        .small()
                        .color(egui::Color32::from_rgb(160, 200, 160)),
                );

                ui.add_space(4.0);

                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.controls_tab(ui);
                    ui.add_space(8.0);
                    egui::CollapsingHeader::new("Slicing")
                        .default_open(false)
                        .show(ui, |ui| self.slicing_tab(ui));
                    ui.add_space(8.0);
                    egui::CollapsingHeader::new("Export")
                        .default_open(true)
                        .show(ui, |ui| self.export_tab(ui));
                    ui.add_space(8.0);
                    egui::CollapsingHeader::new("Fluid Sim")
                        .default_open(false)
                        .show(ui, |ui| self.fluid_tab(ui));
                });
            });
    }

    // ── Controls tab ─────────────────────────────────────────────────────────

    fn controls_tab(&mut self, ui: &mut egui::Ui) {
        ui.label(egui::RichText::new("Render Quality").strong());
        ui.horizontal(|ui| {
            for (preset, label) in [
                (QualityPreset::Low,  "Low"),
                (QualityPreset::Med,  "Med"),
                (QualityPreset::High, "High"),
            ] {
                if ui.selectable_label(self.quality == preset, label).clicked() {
                    self.quality      = preset;
                    self.max_steps    = preset.max_steps();
                    self.shadow_steps = preset.shadow_steps();
                }
            }
        });

        ui.add_space(4.0);
        ui.label(egui::RichText::new("Render Settings").strong());

        ui.horizontal(|ui| {
            ui.label("Max Steps");
            ui.add(egui::Slider::new(&mut self.max_steps, 16..=1024));
        });
        ui.horizontal(|ui| {
            ui.label("Over-relax");
            ui.add(
                egui::Slider::new(&mut self.over_relax, 1.0..=1.5)
                    .step_by(0.05)
                    .fixed_decimals(2),
            );
        });
        ui.horizontal(|ui| {
            ui.label("Shadow Steps");
            ui.add(egui::Slider::new(&mut self.shadow_steps, 8..=256));
        });

        ui.add_space(4.0);
        ui.label(egui::RichText::new("Visibility").strong());
        ui.checkbox(&mut self.show_ref_plane, "Reference Plane");
        ui.checkbox(&mut self.show_gizmo, "Gizmo");
    }

    // ── Slicing tab ───────────────────────────────────────────────────────────

    fn slicing_tab(&mut self, ui: &mut egui::Ui) {
        ui.checkbox(&mut self.slice.enabled, "Enable Slice");
        ui.checkbox(&mut self.slice.show_plane, "Show Plane");

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label("Position");
            ui.add(egui::Slider::new(&mut self.slice.position, -100.0..=100.0));
        });

        ui.label("Normal");
        ui.horizontal(|ui| {
            ui.label("X");
            ui.add(egui::Slider::new(&mut self.slice.normal_x, -1.0..=1.0).fixed_decimals(2));
        });
        ui.horizontal(|ui| {
            ui.label("Y");
            ui.add(egui::Slider::new(&mut self.slice.normal_y, -1.0..=1.0).fixed_decimals(2));
        });
        ui.horizontal(|ui| {
            ui.label("Z");
            ui.add(egui::Slider::new(&mut self.slice.normal_z, -1.0..=1.0).fixed_decimals(2));
        });
    }

    // ── Export tab ────────────────────────────────────────────────────────────

    fn export_tab(&mut self, ui: &mut egui::Ui) {
        ui.label("Output path:");
        ui.text_edit_singleline(&mut self.export_path);

        ui.add_space(4.0);
        if ui
            .add(egui::Button::new("Export STL").min_size(egui::vec2(200.0, 28.0)))
            .clicked()
        {
            self.export_triggered = true;
        }

        if self.export_triggered {
            ui.label(
                egui::RichText::new("Exporting…")
                    .color(egui::Color32::YELLOW)
                    .small(),
            );
        }
    }

    // ── Fluid tab ─────────────────────────────────────────────────────────────

    fn fluid_tab(&mut self, ui: &mut egui::Ui) {
        ui.label(format!("Step: {}", self.fluid_step));
        ui.horizontal(|ui| {
            let label = if self.fluid_playing { "⏸ Pause" } else { "▶ Play" };
            if ui.button(label).clicked() {
                self.fluid_playing = !self.fluid_playing;
            }
            if ui.button("↺ Reset").clicked() {
                self.fluid_step = 0;
                self.fluid_playing = false;
            }
        });
    }
}
