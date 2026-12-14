#!/usr/bin/env bash
# Run the CI jobs on this machine, without GitHub (Docs/TESTING.md, "Running CI
# locally"). Mirrors .github/workflows/ci.yml: the package build and checks,
# then the suites with CI's skip tags. Optional jobs
# add the minimum-versions run and the Metal suites and goldens
# (gpu-metal.yml).
#
#   Tests/ci_local.sh                # package + tests
#   Tests/ci_local.sh --min --gpu    # every job (--min runs on the oldest
#                                    # supported Python, 3.11: --min-python PATH
#                                    # or $FF_MIN_PYTHON, else found)
#   Tests/ci_local.sh --no-gpu       # also the suites with the GPU hidden
#                                    # (ci.yml's no-gpu job)
#   Tests/ci_local.sh --head         # test the last commit, not the working tree
#   Tests/ci_local.sh -- sdf_ir      # only suites matching sdf_ir
#
# Each job gets its own venv under $FF_CI_DIR (default ~/.cache/fluidform-ci/
# local), so nothing is installed into your own interpreter. Logs land in
# $FF_CI_DIR/logs/<job>.log; the exit code is non-zero if any job failed.
set -u

PY=/Library/Frameworks/Python.framework/Versions/3.14/bin/python3
# The minimum-versions job runs on the oldest supported Python, as ci.yml's
# does: the lower-bound pins (numpy 1.24, ...) have no wheels for 3.14.
# Empty: found from setup.cfg's python_requires (min_python below).
MIN_PY="${FF_MIN_PYTHON:-}"
JOBS="package tests"
HEAD=0
SUITES=()
usage() { sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
while [ $# -gt 0 ]; do
    case "$1" in
        --python) PY="$2"; shift ;;
        --min) JOBS="$JOBS min-versions" ;;
        --min-python) MIN_PY="$2"; shift ;;
        --gpu) JOBS="$JOBS metal" ;;
        --no-gpu) JOBS="$JOBS no-gpu" ;;
        --only) JOBS="$2"; shift ;;
        --head) HEAD=1 ;;
        -h|--help) usage ;;
        --) shift; SUITES=("$@"); break ;;
        *) echo "unknown option: $1" >&2; usage 2 ;;
    esac
    shift
done

REPO="$(cd "$(dirname "$0")/.." && pwd)"
CI_DIR="${FF_CI_DIR:-$HOME/.cache/fluidform-ci/local}"
LOGS="$CI_DIR/logs"
mkdir -p "$LOGS"
SKIP_TAGS=(--exclude-tag slow)
export PYTHONUNBUFFERED=1

# --head: a throwaway worktree of HEAD, so untracked and uncommitted files
# don't leak into the run (CI only sees what is committed).
SRC="$REPO"
if [ "$HEAD" = 1 ]; then
    SRC="$CI_DIR/worktree"
    git -C "$REPO" worktree remove --force "$SRC" 2>/dev/null
    rm -rf "$SRC"
    git -C "$REPO" worktree add --detach "$SRC" HEAD >/dev/null || exit 1
    trap 'git -C "$REPO" worktree remove --force "$SRC"' EXIT
fi
DIRTY=""
[ "$HEAD" = 1 ] || git -C "$SRC" diff --quiet HEAD || DIRTY=", with uncommitted changes"
echo "source: $SRC ($(git -C "$SRC" rev-parse --short HEAD)$DIRTY)"

# venv NAME [pip args...]: create or reuse $CI_DIR/venv-NAME and install the
# package into it (editable, from $SRC).
venv() {
    local dir="$CI_DIR/venv-$1"; shift
    [ -x "$dir/bin/python" ] || "$PY" -m venv "$dir" || return 1
    "$dir/bin/python" -m pip install -q --upgrade pip &&
        "$dir/bin/python" -m pip install -q "$@" -e "$SRC" "pytest<9.2" || return 1
    VPY="$dir/bin/python"
}

job_package() {
    local dir="$CI_DIR/venv-package" out="$CI_DIR/dist"
    [ -x "$dir/bin/python" ] || "$PY" -m venv "$dir" || return 1
    "$dir/bin/python" -m pip install -q build twine || return 1
    rm -rf "$out"
    "$dir/bin/python" -m build --outdir "$out" "$SRC" || return 1
    "$dir/bin/python" -m twine check --strict "$out"/* || return 1
    tar tzf "$out"/*.tar.gz > "$out/sdist.txt"
    if grep -E '/(Renders|Examples|Tests|CaseStudies|Library|wiki)/' "$out/sdist.txt"; then
        echo "error: sdist includes non-library folders"; return 1
    fi
    if grep -E '^[^/]+/fluidform/([^/]*[A-Z][^/]*\.py|[A-Z][^/]*/)' "$out/sdist.txt"; then
        echo "error: sdist has CamelCase module paths (stale egg-info?)"; return 1
    fi
}

job_tests() {
    venv tests || return 1
    (cd "$SRC" && "$VPY" Tests/run_tests.py "${SKIP_TAGS[@]}" ${SUITES[@]+"${SUITES[@]}"})
}

# ci.yml's no-gpu job: the same suites with every adapter hidden.
job_no_gpu() {
    venv tests || return 1
    (cd "$SRC" && FLUIDFORM_NO_GPU=1 "$VPY" Tests/run_tests.py "${SKIP_TAGS[@]}" --exclude-tag needs_gpu ${SUITES[@]+"${SUITES[@]}"})
}

# The oldest Python setup.cfg accepts (python_requires = >=X.Y), found as
# $MIN_PY, then the framework build, then pythonX.Y on PATH, then uv's.
min_python() {
    local want cand
    want=$(sed -n 's/^python_requires *= *>= *\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' "$SRC/setup.cfg")
    [ -n "$want" ] || { echo "error: no 'python_requires = >=X.Y' in setup.cfg" >&2; return 1; }
    for cand in "$MIN_PY" "/Library/Frameworks/Python.framework/Versions/$want/bin/python3" \
                "$(command -v "python$want" 2>/dev/null)" \
                "$(command -v uv >/dev/null 2>&1 && uv python find --no-project "$want" 2>/dev/null)"; do
        [ -n "$cand" ] && [ -x "$cand" ] || continue
        if [ "$("$cand" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null)" = "$want" ]; then
            echo "$cand"; return 0
        fi
        [ "$cand" = "$MIN_PY" ] && echo "warning: $MIN_PY isn't Python $want; looking further" >&2
    done
    echo "error: the minimum-versions job needs Python $want, setup.cfg's python_requires floor" \
         "(its lower-bound pins have no wheels for newer Pythons). Install it, e.g." \
         "'uv python install $want', or pass --min-python /path/to/python$want (or set FF_MIN_PYTHON)." >&2
    return 1
}

job_min_versions() {
    local pins="$CI_DIR/min-constraints.txt" py
    py=$(min_python) || return 1
    echo "python: $py ($("$py" --version 2>&1))"
    "$py" "$SRC/Tests/ci_min_constraints.py" > "$pins" || return 1
    cat "$pins"
    # Recreated each time: pins only take effect on a fresh install, and the
    # interpreter may have changed.
    rm -rf "$CI_DIR/venv-min"
    PY="$py" venv min -c "$pins" || return 1
    "$VPY" -m pip list
    (cd "$SRC" && "$VPY" Tests/run_tests.py "${SKIP_TAGS[@]}" ${SUITES[@]+"${SUITES[@]}"})
}

# gpu-metal.yml: the real GPU backend, with the wgpu extra for the WGSL suites.
job_metal() {
    venv metal "wgpu>=0.31" || return 1
    "$VPY" -c "import wgpu; a = wgpu.gpu.request_adapter_sync(power_preference='high-performance'); i = dict(a.info); print(i); assert i['backend_type'] == 'Metal', i" || return 1
    (cd "$SRC" && "$VPY" Tests/run_tests.py --tag gpu --tag needs_gpu ${SUITES[@]+"${SUITES[@]}"})
    local rc=$?
    (cd "$SRC" && "$VPY" -m pytest Tests/test_goldens.py -q) || rc=1
    return $rc
}

FAILED=0
SUMMARY=""
for job in $JOBS; do
    log="$LOGS/$job.log"
    echo "== $job (log: $log)"
    start=$(date +%s)
    fn="job_$(echo "$job" | tr - _)"
    "$fn" 2>&1 | tee "$log"
    rc=${PIPESTATUS[0]}
    secs=$(( $(date +%s) - start ))
    if [ "$rc" = 0 ]; then status=pass; else status=FAIL; FAILED=1; fi
    SUMMARY="$SUMMARY$(printf '  %-13s %-4s %5ss' "$job" "$status" "$secs")
"
done
echo
echo "== summary"
printf '%s' "$SUMMARY"
exit $FAILED
