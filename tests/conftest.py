import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
BRANCH = ROOT.parent / "FluidForm/.claude/worktrees/rust-core"
# The library under test is the branch that uses the package; FLUIDFORM_PATH overrides it.
os.environ.setdefault("FLUIDFORM_PATH", str(BRANCH))
sys.path.insert(0, str(ROOT / "bench"))
