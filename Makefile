# FluidForm — top-level Makefile
# Run from the repository root.  All Rust targets delegate to cargo inside rust/.
#
# Quick start:
#   make gui          → build (release) + launch interactive renderer
#   make test         → run full Rust test suite
#   make export       → export example scene as output.stl (128³)
#   make rocket       → rocket design pipeline on 1 kN reference engine

CARGO     := cd rust && cargo
RUST_LOG  ?= info

.PHONY: help gui gui-dev test export rocket clean fmt check

help:               ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	  | awk 'BEGIN{FS=":.*?## "}; {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}'

# ── Interactive renderer ────────────────────────────────────────────────────

gui:                ## Launch GUI — release build (full GPU performance)
	RUST_LOG=$(RUST_LOG) $(CARGO) run --release

gui-dev:            ## Launch GUI — debug build (fast compile, slower render)
	RUST_LOG=$(RUST_LOG) $(CARGO) run

# ── Export ──────────────────────────────────────────────────────────────────

export:             ## Marching-cubes STL export at 128³ → output.stl
	RUST_LOG=$(RUST_LOG) $(CARGO) run --release -- export \
	  --stl output.stl --resolution 128

# ── Rocket pipeline ─────────────────────────────────────────────────────────

rocket:             ## Rocket design + validation + STL export (1 kN reference)
	RUST_LOG=$(RUST_LOG) $(CARGO) run --release -- rocket design \
	  --params Examples/rocket_engine_1kn.json

# ── Development ─────────────────────────────────────────────────────────────

test:               ## Run Rust unit tests
	$(CARGO) test

check:              ## Fast type-check (no codegen)
	$(CARGO) check

fmt:                ## Auto-format all Rust source files
	$(CARGO) fmt

clean:              ## Remove build artefacts
	$(CARGO) clean

# ── macOS app bundle (optional) ─────────────────────────────────────────────

APP_NAME  := FluidForm
APP_DIR   := $(APP_NAME).app
BINARY    := rust/target/release/fluidform

bundle-macos: gui   ## Build release binary + wrap in a minimal .app bundle
	@echo "Bundling $(APP_DIR)..."
	@mkdir -p "$(APP_DIR)/Contents/MacOS"
	@mkdir -p "$(APP_DIR)/Contents/Resources"
	@cp "$(BINARY)" "$(APP_DIR)/Contents/MacOS/$(APP_NAME)"
	@printf '%s' '<?xml version="1.0" encoding="UTF-8"?>\n\
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n\
<plist version="1.0"><dict>\n\
  <key>CFBundleName</key><string>FluidForm</string>\n\
  <key>CFBundleExecutable</key><string>FluidForm</string>\n\
  <key>CFBundleIdentifier</key><string>com.fluidform.renderer</string>\n\
  <key>CFBundleVersion</key><string>0.1.0</string>\n\
  <key>CFBundlePackageType</key><string>APPL</string>\n\
  <key>NSHighResolutionCapable</key><true/>\n\
  <key>NSPrincipalClass</key><string>NSApplication</string>\n\
</dict></plist>' > "$(APP_DIR)/Contents/Info.plist"
	@echo "  → $(APP_DIR)/Contents/MacOS/$(APP_NAME)"
	@echo "Done. Open with: open $(APP_DIR)"
