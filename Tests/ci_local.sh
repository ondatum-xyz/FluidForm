#!/usr/bin/env bash
# Run the CI jobs on this machine, without GitHub (Docs/TESTING.md, "Running CI
# locally"). Mirrors .github/workflows/ci.yml: the package build and checks,
# then the suites with CI's skip tags on Taichi's CPU backend. Optional jobs
# add the minimum-versions run and the Metal suites and goldens
# (gpu-metal.yml).
#
#   Tests/ci_local.sh                # package + tests
#   Tests/ci_local.sh --min --gpu    # every job
#   Tests/ci_local.sh --head         # test the last commit, not the working tree
#   Tests/ci_local.sh -- sdf_ir      # only suites matching sdf_ir
#
# Each job gets its own venv under $FF_CI_DIR (default ~/.cache/fluidform-ci/
# local), so nothing is installed into your own interpreter. Logs land in
# $FF_CI_DIR/logs/<job>.log; the exit code is non-zero if any job failed.
set -u

PY=/Library/Frameworks/Python.framework/Versions/3.10/bin/python3
JOBS="package tests"
HEAD=0
SUITES=()
usage() { sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
while [ $# -gt 0 ]; do
    case "$1" in
        --python) PY="$2"; shift ;;
        --min) JOBS="$JOBS min-versions" ;;
        --gpu) JOBS="$JOBS metal" ;;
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
SKIP_TAGS=(--exclude-tag slow --exclude-tag needs_gpu --exclude-tag macos --exclude-tag timing)
export PYTHONUNBUFFERED=1
# A kernel cache of its own, as in gpu-metal.yml: Taichi's default one is
# capped at 100 MB and shared with your own runs, so it would keep evicting.
export TI_OFFLINE_CACHE_FILE_PATH="$CI_DIR/ticache"
export TI_OFFLINE_CACHE_MAX_SIZE_OF_FILES=2000000000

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

# Hosted runners have no GPU, so the suites run on Taichi's CPU backend there;
# TI_ARCH overrides whatever arch a suite passes to ti.init. It takes the CPU
# backend's own name (Taichi aborts on "cpu").
case "$(uname -m)" in
    arm64|aarch64) CPU_ARCH=arm64 ;;
    *) CPU_ARCH=x64 ;;
esac
job_tests() {
    venv tests || return 1
    (cd "$SRC" && TI_ARCH="$CPU_ARCH" "$VPY" Tests/run_tests.py "${SKIP_TAGS[@]}" ${SUITES[@]+"${SUITES[@]}"})
}

job_min_versions() {
    local pins="$CI_DIR/min-constraints.txt"
    "$PY" "$SRC/Tests/ci_min_constraints.py" > "$pins" || return 1
    cat "$pins"
    # Recreated each time: pins only take effect on a fresh install.
    rm -rf "$CI_DIR/venv-min"
    venv min -c "$pins" || return 1
    "$VPY" -m pip list
    (cd "$SRC" && TI_ARCH="$CPU_ARCH" "$VPY" Tests/run_tests.py "${SKIP_TAGS[@]}" ${SUITES[@]+"${SUITES[@]}"})
}

# gpu-metal.yml: the real GPU backend, with the wgpu extra for the WGSL suites.
job_metal() {
    venv metal "wgpu>=0.31" || return 1
    "$VPY" -c "import taichi as ti; ti.init(arch=ti.gpu); a = ti.lang.impl.current_cfg().arch; print(a); assert a == ti.metal, a" || return 1
    (cd "$SRC" && "$VPY" Tests/run_tests.py --tag gpu --tag needs_gpu --tag timing ${SUITES[@]+"${SUITES[@]}"})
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
