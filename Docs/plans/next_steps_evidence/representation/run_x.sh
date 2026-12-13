#!/bin/zsh
cd /Users/joshuagibbins/Documents/Coding/FluidForm/.claude/worktrees/next-steps/Docs/plans/next_steps_evidence/representation
/private/tmp/claude-501/s/741790559268/scratchpad/venv/bin/python exp_a.py hxwall 64 128 256 512
/private/tmp/claude-501/s/741790559268/scratchpad/venv/bin/python exp_b.py topo hxwall 128 256 512
/private/tmp/claude-501/s/741790559268/scratchpad/venv/bin/python exp_b.py topo gyroid 768
/private/tmp/claude-501/s/741790559268/scratchpad/venv/bin/python exp_d.py hxwall 256 512 1024
/private/tmp/claude-501/s/741790559268/scratchpad/venv/bin/python exp_c.py hxwall 256 2 4
