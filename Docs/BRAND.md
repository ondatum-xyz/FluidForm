# FluidForm Brand Guide — Controls UI

**Status: implemented (issue #87), then redrawn (October 2026).** The panel
is no longer built from Taichi GGUI widgets. FluidForm draws it itself
(`fluidform/controls/panel.py` and `canvas.py`), so the levers this guide
originally listed as unavailable now exist: type (IBM Plex Sans and Mono,
bundled under `fluidform/Assets/Fonts`, OFL), spacing, rounded surfaces, and
motion. The tokens, glyph vocabulary, grammar and ordering rules below still
apply unchanged. §0 records how the medium changed.

Scope: the in-viewport controls panel (`fluidform/controls/`), the selection
HUD (`controls/hud.py`), and the boot/loading screen (`controls/loading.py`).
This is not a guide for rendered output: scene look is governed by
`fluidform/Assets/Themes.py`, a separate concern.

---

## 0. What the medium allows

Taichi GGUI's `sub_window` API (`text / checkbox / slider_int / slider_float /
color_edit_3 / button`) exposes no styling. ImGui is linked statically into
Taichi with no exported symbols, so even `GetStyle()` is unreachable. The
panel therefore renders its own primitives (SDF rounded rects, capsules,
colour ramps, and FreeType text from a string atlas) into an overlay layer
that is blended in during the display conversion. That adds:

- **Type.** Plex Sans for labels and titles, Plex Mono (tabular) for every
  numeric value. Styles are listed in `style.TEXT_STYLES`.
- **Surfaces.** A translucent panel (`PANEL_BG`) with one card per top-level
  section (`CARD_BG`). Controls are low-alpha white lifts on top
  (`CONTROL_BG`, `TRACK`, `SEG_PILL`). Hierarchy comes from lift, not hue.
- **Shape.** Panel radius 14, cards 10, and pill-shaped controls (buttons,
  segmented choices, toggles, slider tracks, the tab bar).
- **Motion.** Critically damped springs (`anim.py`) that run on wall time,
  never on frame count: 250 ms for layout (section expand, tab and segment
  pills, panel height), faster for state and hover. Nothing animates while
  idle, and nothing loops except the caret in a numeric field being edited.

Engineering-tool rules that override decoration:

- Every numeric value is visible and editable: click it to type, Return
  commits, Escape cancels. A unit sits beside the number wherever the
  renderer defines one (`mm`, `×`, `px`).
- A collapsed section shows its state as a one-line summary on its header,
  so collapsing a section never hides state.
- Uncoloured text is still not permitted (see §2). In the custom panel the
  colour also selects the line's treatment: `MUTED "Label: value"` becomes a
  two-column readout, `· ` lines become wrapped hints, `INK` becomes a
  heading, and `DANGER` tints the next button.

---

## 1. Identity

FluidForm is a precision instrument for implicit geometry, not a creative toy.
The panel should read like engineering equipment: dark, quiet, one signature
accent, colour used only where it carries meaning.

The name's two halves give the two brand colours:

- **Flux** — a cyan-teal. The *fluid* half. Signals interactivity and live state.
- **Form** — a warm amber. The *form* half. Signals a held selection or a
  control that is currently inert.

Everything else is a neutral grey ramp or a semantic status colour.

### The rule that matters most

The current panel assigns a different saturated hue to each of the eight tabs
(blue / amber / green / pink / mint / violet / orange / cyan). That is the single
biggest reason it reads as an unstyled debug menu rather than a product: eight
competing accents mean none of them is the brand, and colour stops carrying
information because every colour is already in use.

**One accent. Colour means state, never category.**

---

## 2. Colour tokens

All values are linear RGB float triples in `0..1`, the form `text()` accepts.
These become the complete set of constants in `controls/widgets.py`; no call site
should ever pass a literal tuple.

### Brand

| Token | Value | Meaning |
| --- | --- | --- |
| `FLUX` | `(0.24, 0.78, 0.82)` | The accent. Active tab, live/enabled state, in-progress work. |
| `FORM` | `(0.95, 0.68, 0.28)` | Held selection — the picked object, the selected slice. |

### Neutral ramp

| Token | Value | Meaning |
| --- | --- | --- |
| `INK` | `(0.93, 0.94, 0.95)` | Primary text: headings, the panel's own labels. |
| `MUTED` | `(0.62, 0.65, 0.68)` | Secondary text: readouts, counts, units, tier names. |
| `FAINT` | `(0.42, 0.45, 0.48)` | Tertiary: hints, prerequisite notes, rules, separators. |

### Semantic

| Token | Value | Meaning |
| --- | --- | --- |
| `POSITIVE` | `(0.45, 0.78, 0.54)` | Completed. Boot-log done lines. |
| `CAUTION` | `(0.95, 0.72, 0.34)` | The control is visible but currently has no effect. |
| `DANGER` | `(0.89, 0.42, 0.37)` | Precedes a destructive action (Reset, Clear). |

`CAUTION` and `FORM` are close by design — both mean "something is being held in
a non-default state" — but they are separate tokens so they can diverge later.

### Usage rules

- Uncoloured `text()` is not permitted. Every line picks a token, so the ramp
  stays deliberate and the panel has no accidental default-white.
- `FLUX` appears at most a few times per screen. If it is on more than a
  quarter of the lines, it has stopped being an accent.
- Never colour-code a category (tab, object type, primitive kind). Colour is
  reserved for state.
- `DANGER` colours the *label line above* a destructive button, never the
  button — `button()` takes no colour, so the warning has to sit adjacent.

### Retired

`TAB_COLORS`, `_DEFAULT_TAB_COLOR`, and `tab_color()` are deleted. `ACCENT`,
`DONE_GREEN` and `DIM_GREY` are renamed to `FLUX`, `POSITIVE` and `FAINT`
respectively; the loading screen in `SceneRenderer.py:3616` is updated with them.

---

## 3. Glyphs

The only hierarchy signal available. Fixed vocabulary — no others:

| Glyph | Use |
| --- | --- |
| `▾` / `▸` | Section expanded / collapsed. Already in use; kept. |
| `●` | Active tab. |
| `·` | Hint / prerequisite line prefix. |
| `✓` | Completed step (boot log). |
| `›` | In-progress step (boot log). |
| `─` | Horizontal rule. |

No emoji, no box-drawing beyond `─`, no ASCII art. The `[====   ]` boot progress
bar stays — it is a readout, not decoration.

---

## 4. Grammar

- **Section headers**: Title Case, one or two words. `Background`, `Key Light`.
- **Control labels**: Title Case. A label never repeats its section name.
  Inside `▾ Skylight`, the checkbox is `Enabled`, not `Skylight Enabled`;
  the slider is `Intensity`, not `Skylight Intensity`. This is both a brand rule
  and a legibility win — the current panel wastes horizontal space on
  redundancy in nearly every section.
- **Readouts**: `Label: value` in `MUTED`. `Tier: Ray Traced`, `Samples: 412`.
- **Hints**: `· ` prefix, sentence case, no wrapping parentheses, in `FAINT` —
  or `CAUTION` when the hint explains that a visible control is inert. The
  current style wraps every hint in literal parentheses, which is redundant once
  the line is dimmed and prefixed.
- **Buttons**: imperative verb phrase. `Reset Camera`, `Spawn Particles`.
- **Cycle buttons**: `Label: Current` — the existing `cycle_button` convention.

---

## 5. Layout & order

- The panel opens at `(0.02, 0.02)`.
- Tab nav is a pill bar under the header. A FLUX pill slides to the active
  tab, and the bar wraps to two rows when the tabs don't fit.
- The panel is 320 px wide at 720 lines (scaled with buffer height), grows to
  at most 90 % of the window height, then scrolls. It can be moved by its
  header and collapsed with its chevron.
- Within a tab, order sections by how often they are touched, not by pipeline
  position. Frequently-used sections default open; the rest default collapsed.
- Any tab with more than four sections gets an `▸ Advanced` group at the bottom,
  collapsed by default, holding everything a first-time user should not meet.

---

## 6. Lighting tab restructure (issue #87, goal 1)

Applying §5 to `lighting_tab.py`, which today presents seven peer sections
(Background, HDRI, Skylight, SSAO, God Rays, Theme, Lights) with no ranking.

**Basic — always visible:**

1. `Theme` (open) — cycle button. First because it is the one control that
   changes the entire look in a click.
2. `Background` (open) — Sky Gradient, Horizon Color, Zenith Color.
3. `Key Light` (open) — Light 0 only: Color, Intensity, Type.
4. `Ambient` (open) — skylight Enabled + Intensity.

**`▸ Advanced` — collapsed by default:**

5. `HDRI` — enable, exposure, load hint.
6. `SSAO` — enable, radius, strength.
7. `God Rays` — enable, colour, intensity, decay, weight, samples.
8. `Ambient Color` — the skylight colour picker.
9. `All Lights` — full per-light editing for every light including Light 0.

Behaviour is preserved exactly — no control is removed and no default changes.
Light 0 is reachable from both `Key Light` and `All Lights`; they read and write
the same `r.lights[0]`, so they stay consistent by construction.

Existing prerequisite hints (SSAO is Direct-only, God Rays are Ray-Traced-only
and need a directional Light 0, HDRI overrides Background) are kept and
re-coloured to `CAUTION`, since they are precisely the "visible but inert" case.

---

## 7. Rollout

The token and grammar rules apply to every `w.text()`/`gui.text()` call site
across the controls panel, the selection HUD, and the loading screen — not
just the tabs. Landed in this order: `widgets.py` tokens → `window.py` nav →
`lighting_tab.py` restructure → remaining eight tabs for label/hint
conformance → loading screen → (later pass) selection HUD + a handful of
uncoloured `text()` calls the first tab pass missed (`object_tab.py`'s empty
state, `reference_tab.py`'s empty state, `material_tab.py`'s "No object
selected" state and its "Color"/"Radiance" subheadings).

"Uncoloured `text()` is not permitted" (§2) is the rule most likely to
regress silently — a new call site compiles and renders fine in whatever
ImGui's own default text colour is, so nothing fails, it just quietly stops
being on-brand. `grep -n '\.text(' fluidform/controls/*.py | grep -v 'color='`
catches it in the tabs; the same pattern over `SceneRenderer.py` catches
other `sub_window` call sites like the selection HUD.
