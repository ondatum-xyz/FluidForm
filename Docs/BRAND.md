# FluidForm Brand Guide — Controls UI

**Status: implemented (issue #87).** A separate painted-chrome pass outside the
panel (rounded card, header wordmark, viewport vignette) was built, verified,
and then reverted — see the issue's comments. It made the panel materially
more invasive (more screen footprint, a dimmed viewport) for a tool whose
whole point is looking at the geometry, not the chrome. The technique
(`canvas.set_image` runs before the GUI, so pixels outside the panel are
freely paintable) is sound and left documented in the issue for reuse, but
this guide's scope stays inside the panel, where GGUI's four levers apply.

Scope: the in-viewport controls panel (`fluidform/controls/`), the selection
HUD (`SceneRenderer._draw_pick_hud`), and the boot/loading overlay
(`SceneRenderer.show_loading`). This is not a guide for rendered output —
scene look is governed by `fluidform/Assets/Themes.py`, which is a separate
concern and unchanged by this document.

---

## 0. What the medium allows

The controls panel is drawn with Taichi GGUI's `sub_window` immediate-mode API.
Confirmed against the installed Taichi 1.7.4, `ti.ui.Gui` exposes exactly:

```
begin  button  checkbox  color_edit_3  end  slider_float  slider_int  sub_window  text
```

`text(text, color=None)` is the **only** method that takes a colour. There is no
font selection, no size, no weight, no padding, no background, no border, no
alignment, no widget theming, no dropdown, no text input, and no image widget.
A prior tkinter-based panel was reverted over conflicts with the single-threaded
GPU render loop, so switching toolkits is out of scope.

Therefore this guide defines four levers, and only four:

1. **Colour** — applied to `text()` lines.
2. **Glyphs** — the Unicode markers that carry state and hierarchy.
3. **Grammar** — how labels, values and hints are worded and cased.
4. **Order** — what appears first, what is collapsed by default.

Anything a brand guide would normally say about type, spacing, or chrome is
unavailable and is deliberately omitted rather than aspirationally written down.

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

- Panel rect stays `(0.02, 0.02, 0.25, 0.6)`.
- Tab nav is one line per tab: `● Render` when active, `  Render` when not.
  This replaces the current button-plus-trailing-`^ active`-line pair, halving
  the vertical space nav consumes and removing a redundant `Current:` readout.
- One `─` rule only, directly under the nav block, in `FAINT`.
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
