# Releasing FluidForm

Versions are semantic. Until 1.0 a minor version may change the API; the changelog says what changed, and
renamed things keep working with a `DeprecationWarning` until 1.0.

A `vX.Y.Z` tag runs `.github/workflows/release.yml`. It builds the sdist and wheel once, smoke-tests the wheel on
Linux, macOS and Windows, uploads to TestPyPI, installs from there and checks the SHA-256, uploads to PyPI behind
the `pypi` environment, and creates the GitHub Release from the changelog section. PyPI trusts the workflow itself
(trusted publishing), so there is no token. `Tests/ci_release.py` checks the tag against `fluidform/__init__.py`
and `Docs/CHANGELOG.md`.

## Each release

1. In one pull request, move "Unreleased" in `Docs/CHANGELOG.md` to `## X.Y.Z (date)` and set `__version__` in
   `fluidform/__init__.py`.
2. Optional dry run: Actions → Release → Run workflow on `main`. It stops after TestPyPI and uploads
   `X.Y.Z.devN`, so the tag can still upload `X.Y.Z`. Repeat it as often as needed.
3. Tag the merge: `git tag vX.Y.Z && git push origin vX.Y.Z`, then approve the `pypi` deployment when the
   TestPyPI install has passed.

If a job after the TestPyPI upload fails, use "Re-run failed jobs", not "Re-run all jobs": a full re-run rebuilds,
and TestPyPI refuses `X.Y.Z` a second time.

## The one-off setup

Done for 0.5.0; needed again only if the project or the repository moves.

- On pypi.org and test.pypi.org: a trusted publisher for project `fluidform`, owner `ondatum-xyz`, repository
  `FluidForm`, workflow `release.yml`, environment `pypi` (on TestPyPI, `testpypi`).
- In the repository, Settings → Environments: `pypi` with a required reviewer and limited to `v*` tags, and
  `testpypi` open to `main`.
