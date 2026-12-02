# Contributing to FluidForm

Thanks for taking an interest. FluidForm is alpha software maintained by one
person, so the most useful contributions right now are bug reports with a
script that reproduces the problem, and reports from platforms the project
can't test itself (Vulkan and Direct3D 12).

## Reporting a bug

Open an issue with:

- the FluidForm version (`python -c "import fluidform; print(fluidform.__version__)"`),
  Python version, operating system and GPU;
- the smallest script that shows the problem;
- what you expected and what happened (an image helps for rendering bugs:
  `scene.save_image("bug.png")` works headless).

Security problems go through a private report instead: see
[SECURITY.md](SECURITY.md).

## Setting up

```bash
git clone https://github.com/ondatum-xyz/FluidForm.git
cd FluidForm
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Python 3.10 to 3.14. Building geometry, evaluating it and exporting meshes
need only NumPy; the window and `Scene.render_image` need a GPU that
[wgpu](https://github.com/pygfx/wgpu-py) can drive.

## Running the tests

```bash
python Tests/run_tests.py                      # every suite
python Tests/run_tests.py scene_io             # suites whose name matches
python Tests/run_tests.py --exclude-tag slow --exclude-tag needs_gpu
python Tests/run_examples_headless.py          # every example builds and renders a frame
```

Each suite is a plain script (`python Tests/test_<name>.py`) that exits
non-zero on failure. A new suite has to be added to `SUITES` in
`Tests/run_tests.py`. [Docs/TESTING.md](Docs/TESTING.md) has the details,
including how to run the CI jobs locally.

## Making a change

1. Open an issue first for anything larger than a fix, so the approach can
   be agreed before you write it.
2. Branch from `main`. Keep one topic per pull request.
3. Add or update a test that fails without your change.
4. Add an entry under "Unreleased" in [Docs/CHANGELOG.md](Docs/CHANGELOG.md)
   for anything a user would notice.
5. Run the suites your change touches, and the examples if you changed a
   public API.

### Things worth knowing

- **The public API is the top-level `fluidform` package.** A new public
  name goes in `_EXPORTS` in `fluidform/__init__.py`.
- **Every shape has two implementations that must agree:** the WGSL the
  renderer runs and the NumPy evaluation used for meshing, baking and
  tests. A new primitive or operator needs both, and a test that compares
  them ([Docs/SDF_IR.md](Docs/SDF_IR.md)).
- **A distance function must never overstate the distance** to the
  surface, or the ray marcher steps through it. Understating is safe, only
  slower.
- **Docstrings, examples and the manual (`wiki/`) describe the code as it is.** If you
  change a signature or a default, change them in the same pull request.
- The project writes British English in documentation and user-facing
  text.

## Licence

FluidForm is under the [Apache License 2.0](LICENSE). By contributing you
agree that your contribution is licensed under the same terms.
