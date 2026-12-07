# FluidForm — Roadmap to Public Release

Where FluidForm stands as a package, and what's left before anyone outside
this machine can `pip install fluidform` and rely on it. Ordered: each phase
assumes the ones before it. Sizes are S (an afternoon), M (a few days),
L (a week or more).

Written 2 October 2026, at version 0.1.0.

**Progress (16 October 2026):** Phases 1 and 2 done on branch
`release/phase1-2`, except reserving the PyPI name (needs the owner's PyPI
account). Decisions: Apache-2.0; public API is the top-level `fluidform`
package (`fluidform.api` kept as an alias); modules renamed to lowercase with
the CamelCase names kept as deprecated aliases. Phase 3 (CI) in progress on
`release/phase3-ci`.

**Update (22 November 2026, 0.4.0):** FluidForm no longer depends on Taichi
(`Docs/plans/after_0.2.0.md`). The Taichi-specific items below (`ti.init` on
import, SNode-tree limits, the Taichi pace risk) are resolved by removal; the
rest of this page is the record as written.

**Update (28 November 2026, 0.4.1 plus unreleased fixes):** what is left
before the repository is made public is in "Before the repository goes
public" below. Phases 1 to 3 are done; Phase 4 is done except the generated
API reference and an examples gallery; Phase 5 (PyPI) has not started. (Since done, apart from the owner's PyPI setup: see Phase 5.)

**Update (30 November 2026, 0.4.2):** `Scene.grid_detail` is merged and
0.4.2 is tagged. The history rewrite (author emails, the old orbit video) is
done. What is left before going public is the owner's GitHub settings below.

---

## Where it stands (0.1.0)

- **Installable from a git tag.** `setup.cfg` declares every runtime
  dependency with a minimum version, the version lives in one place
  (`fluidform/__init__.py`), and the wheel holds only the `fluidform` package
  plus its fonts. Verified by building the wheel, installing it into a clean
  venv and exporting a watertight STL from outside the repo.
- **Used by two local projects,** Lander and ColdFlow, both through editable
  installs that point at this checkout.
- **Not published anywhere.** There's no licence, no PyPI release, and CI
  runs 3 of the 61 test files (the pure-Python ones).
- **Tested on one platform:** macOS on Apple Silicon (Metal), Python 3.10,
  Taichi 1.7.4.

Install a tagged version from another project:

```bash
pip install "fluidform @ git+https://github.com/ondatum-xyz/FluidForm@v0.1.0"
```

---

## Phase 1 — Decisions only the owner can make (S, blocking)

Nothing below can be published until these are settled.

1. **Licence.** The repo has none, which legally means nobody else may use,
   copy or modify it. Permissive licences (MIT, BSD-3-Clause, Apache-2.0)
   are the norm for Python libraries and match the dependencies
   (Taichi is Apache-2.0; trimesh, scikit-image, rtree and imageio are
   MIT/BSD). Apache-2.0 adds an explicit patent grant. The bundled IBM Plex
   fonts are OFL, which already permits redistribution; keep `OFL.txt`
   beside them.
2. **Reserve the name.** `fluidform` is free on PyPI as of 2 October 2026.
   Upload a placeholder release (or the first real one) once the licence is
   in, before someone else takes it.
3. **The supported API.** `fluidform/api.py` is meant to be the one import
   surface, but the README Quickstart imports from internal modules
   (`fluidform.scene_renderer`, `fluidform.infills`,
   `fluidform.assets.library`) and `api.py` doesn't re-export `Box`, the
   infills or the materials library. Decide what's public, then make
   `api.py` (or `fluidform` itself) export exactly that.
4. **Module names.** The modules are CamelCase (`SceneRenderer`,
   `GeometryObject`), where Python convention is lowercase. Renaming is free
   now and a breaking change after 1.0. If you rename, keep the old names
   as deprecated aliases for a release or two (Lander and ColdFlow use them).

## Phase 2 — Behave like a library (M)

Things that are fine in an app but surprise someone importing the package.

1. **No `ti.init()` on import.** `SceneRenderer.py` calls
   `ti.init(arch=ti.gpu, offline_cache=True)` at import time if Taichi isn't
   initialised. A host application that initialises Taichi later, or wants
   a different backend, gets ours instead. Move it to first `Scene()`
   construction, or an explicit `fluidform.init()`, and document it.
2. **Logging, not print.** There are 153 `print()` calls in the package and
   no `logging`. Use `logging.getLogger("fluidform")` so hosts can silence
   or redirect them. Keep the user-facing console messages in examples.
3. **Errors as exceptions.** Several APIs print an error and return `None`
   (e.g. `MarchingCubes.export_sdf_to_stl` when there's no surface,
   `Scene.load_hdri` on a missing file). A library caller can't tell
   failure from success without checking. Raise documented exceptions, or
   at least document the `None` returns.
4. **Document the hard limits** a user can hit: 128 objects per scene
   (`obj_buffer`), the 16-deep BVH stack, and Taichi's 512 SNode trees per
   process (about two per `Scene`).

## Phase 3 — CI and a support matrix (M)

1. **Run the CPU suites on GitHub Actions.** 40 of the 61 test files
   already use `ti.init(arch=ti.cpu)`, so they can run on a hosted Linux
   runner without a GPU. Some compile slowly (`raytrace_mode` took ~15 min
   locally under load), so split a fast per-PR job from a nightly full run.
2. **Python versions.** Taichi 1.7.4 ships wheels for 3.9–3.13; only 3.10 is
   tested. Add 3.11–3.13 to the matrix and widen the classifiers to match
   what passes.
3. **Platforms.** Add Linux and Windows smoke jobs (import, build a scene
   headless, export an STL). GPU backends (CUDA, Vulkan) can't be tested on
   hosted runners; say so in the README rather than implying support.
4. **Minimum versions.** One job installs the lowest versions `setup.cfg`
   allows, so the lower bounds are tested, not guessed.
5. **Package check.** Build the sdist and wheel, run `twine check`, install
   the wheel in a clean venv and import it, on every PR. Check the sdist
   doesn't pull in `Renders/` or `Examples/` (about 9 MB together).

## Phase 4 — Documentation (M–L)

1. **README for outsiders:** install from PyPI, a GPU/backend note, the
   Quickstart rewritten against the public API from Phase 1, and links to
   the docs.
2. **API reference** generated from docstrings (Sphinx or MkDocs with
   mkdocstrings), published to GitHub Pages or Read the Docs. The `wiki/`
   and `Docs/` folders hold material to fold in.
3. **Examples gallery:** the `Examples/` scripts with their renders.
4. **Project files:** `LICENSE`, `CONTRIBUTING.md`, a code of conduct,
   issue and PR templates, and the changelog moved to the repo root (or
   linked from the README) in a Keep a Changelog style keyed by version.

## Phase 5 — Release mechanics (S)

**Status (6 December 2026):** the workflow is in `.github/workflows/release.yml`
(issue #316). A `vX.Y.Z` tag builds the sdist and wheel once, smoke-tests the
wheel on Linux, macOS and Windows (Python 3.11 and 3.14, no GPU), uploads to
TestPyPI, installs from there, uploads to PyPI behind the `pypi` environment and
creates the GitHub Release from the changelog section. Running it by hand is a
dry run that stops after TestPyPI and uploads a development release,
`X.Y.Z.devN` (N = run number x 100 + attempt), so TestPyPI never holds
`X.Y.Z` before the tag uploads it (it refuses a version it already has, and
PyPI waits for the TestPyPI install). The TestPyPI install downloads the wheel
back and checks its SHA-256 against the one built in the same run. PyPI and the
GitHub Release run only on a tag push, never on a manual run, even one started
on a tag; every action is pinned to a commit SHA. `Tests/ci_release.py` checks the tag against
`fluidform/__init__.py` and `Docs/CHANGELOG.md`; the `release` suite checks the
workflow. Both names, `fluidform` on pypi.org and on test.pypi.org, were free
on 6 December 2026.

One-off setup, by the owner (needs the PyPI accounts):

1. On pypi.org: Account → Publishing → add a pending publisher: PyPI project
   `fluidform`, owner `ondatum-xyz`, repository `FluidForm`, workflow
   `release.yml`, environment `pypi`. This reserves the name too.
2. The same on test.pypi.org (a separate account), with environment `testpypi`.
3. In the repository: Settings → Environments → create `testpypi` and `pypi`;
   give `pypi` a required reviewer and limit it to `v*` tags (leave `testpypi`
   open to main, where the dry run runs).

Each release:

1. Move "Unreleased" in `Docs/CHANGELOG.md` to `## X.Y.Z (date)` and set
   `__version__` in `fluidform/__init__.py`, in one pull request.
2. Optional dry run: Actions → Release → Run workflow on main. It uploads
   `X.Y.Z.devN` to TestPyPI, not `X.Y.Z`, so step 3 can still upload
   `X.Y.Z`; it never reaches PyPI. Repeat it as often as needed.
3. Tag the merge: `git tag vX.Y.Z && git push origin vX.Y.Z`, then approve
   the `pypi` deployment when the TestPyPI install has passed. If a job
   after the TestPyPI upload fails, use "Re-run failed jobs", not "Re-run
   all jobs": a full re-run rebuilds, and TestPyPI refuses `X.Y.Z` a second
   time.

The plan as written:

1. **Versioning:** semantic versioning; 0.x while the API can still change.
   Bump `fluidform/__init__.py`, add a changelog section, tag `vX.Y.Z`.
2. **Publish from CI** with PyPI trusted publishing: a workflow that runs
   on a version tag, builds, uploads to TestPyPI, then PyPI, and creates a
   GitHub Release from the changelog section. No API tokens on a laptop.
3. **Dry run** on TestPyPI first: install from it into a clean venv on
   macOS, Linux and Windows.

## Features to land before the public release

Added 28 November 2026.

1. **Adaptive SDF cache (`Scene.grid_detail`, PR #294, M).** With the SDF
   cache on, the surface is only as sharp as the 256³ grid's pitch.
   `grid_detail = f` adds bricks of samples at 1/f of that pitch in the
   cells the surface passes through, so memory grows with the surface's
   area instead of the cube of the refinement. Settled on the PR's branch:
   - **A grid edit after a detail bake** no longer corrupts the render:
     every grid edit marks the scene changed, and a `grid_store` check
     edits a baked detail grid and compares the live frame against
     `grid_detail=1`.
   - **Memory is bounded.** The detail bake stops with a warning once the
     bricks would pass `Scene.grid_detail_max_bytes` (2 GiB by default) or
     2^24 bricks, and the scene renders from the plain grid. It does not
     lower the factor by itself.
   - **The tap slot is split:** `SceneGrid.tap` is a voxel, `normal_tap`
     the brick's pitch.
   - **The limits are documented** (the `grid_detail` docstring; the wiki's
     Performance page for the first): fields that overstate distance can
     miss cells, and `grid_detail` is not written to scene files.
   - **The full suite and the goldens pass** on the branch.

   Still open: writing `grid_detail` to scene files, a controls-panel
   control, and the detail bake's time (150 s on a 13-object assembly).

## Before the repository goes public

Added 28 November 2026, brought up to date 30 November 2026. Making the
repository public is separate from, and comes before, the PyPI release in
Phase 6.

Done:

- Code review of the package, the examples and the wiki, with the fixes
  merged (#293, #295, #297). The wiki in `wiki/` describes 0.4.1.
- `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, issue templates and
  a pull request template.
- Fork pull requests no longer run on the self-hosted Mac (`ci.yml`).
- The documentation site: the manual and an API reference generated from
  the docstrings (MkDocs, mkdocstrings), built with `--strict` on every
  pull request that touches it (Phase 4, item 2).
- History checked for credentials and personal paths: none found.
- History rewritten on 28 November 2026: author and committer emails are
  `noreply@ondatum.xyz`, and the two old `Renders/cinematic_orbit.mp4` blobs
  are gone. The repository is about 74 MB on GitHub.
- Merged branches deleted; #202 closed (fixed in 92da3be).
- The Stanford Bunny sample is credited (`Examples/README.md`).
- 0.4.2 tagged, with `Scene.grid_detail`.

For the owner:

1. **The account's commit email for merges.** A pull request merged on
   GitHub (the site or `gh pr merge`) is authored with the account's primary
   email, which put a personal address on the merge commits of #300 and #301
   (rewritten to `noreply@ondatum.xyz` on 30 November 2026). Settings →
   Emails: keep the address private and use the noreply address for
   web-based operations, or merge locally and push.
2. **Pull request refs still hold the old history.** GitHub keeps
   `refs/pull/N/head` and `refs/pull/N/merge` for every pull request, read
   only, and they still point at the commits from before the 28 November
   rewrite: 165 of them reach a personal address and 153 the old
   `Renders/cinematic_orbit.mp4`. Anyone can fetch them once the repository
   is public. Only GitHub Support can remove them (ask them to purge the
   cached views and pull request refs after a history rewrite); the other
   way out is a new repository with only the clean branches and tags pushed,
   which loses the pull requests.
3. **Actions settings.** A public repository with a self-hosted runner
   depends on fork pull requests needing approval before they run
   (`Docs/TESTING.md`). GitHub only shows that setting on a public
   repository, and its default covers first-time contributors only, so:
   stop the runners on the Mac, make the repository public, set
   Settings → Actions → General → "Approval for running fork pull request
   workflows from contributors" to require approval for all outside
   collaborators, then start the runners again.
4. **Private vulnerability reporting.** Settings → Code security: turn it
   on; `SECURITY.md` sends reporters there.
5. **Turn on GitHub Pages.** Decided 2 December 2026: the manual and the
   API reference are an MkDocs site (`mkdocs.yml`, source in `wiki/`) that
   `docs.yml` publishes from main. Settings → Pages → Source: GitHub
   Actions. Pages on a private repository needs a paid plan, so this may
   have to wait until the repository is public.
6. **Description and topics** on the repository page.
7. **Open issues.** #114, #221: keep as the public roadmap or close.

## Phase 6 — Public release

1. **0.2.0 on PyPI (alpha):** Phases 1–5 done. Announce as alpha: API may
   change between minor versions.
2. **1.0.0:** once the public API has held through a few releases with
   outside users, freeze it; breaking changes after that need a major
   version and a deprecation period.

---

## Risks

- **Taichi's pace.** (Resolved in 0.4.0: Taichi is no longer a dependency.) The last Taichi release is 1.7.4 (31 July 2025), over a
  year ago. FluidForm is built on it end to end, and the controls panel
  also uses Taichi internals (`fluidform/controls/canvas.py` presents
  through the canvas's internal `set_image` path), which is why
  `setup.cfg` caps it below 1.8. If Taichi stalls for good, new Python
  versions and GPUs will eventually stop working. Worth watching, and worth
  keeping the internal-API use confined to that one module.
- **GPU-only behaviour can't be tested in CI.** Rendering and RT paths are
  covered locally on Metal only. Outside reports from CUDA and Vulkan users
  will be the first real coverage there.
- **Compile times.** First runs JIT-compile large kernels (tens of seconds
  for Ray Traced). New users will notice; document it and the offline cache.
