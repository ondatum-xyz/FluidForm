#!/bin/zsh
cd /Users/joshuagibbins/Documents/Coding/FluidForm/.claude/worktrees/next-steps/Docs/plans/next_steps_evidence/representation
for c in sphere bracket gyroid hx; do /private/tmp/claude-501/s/741790559268/scratchpad/venv/bin/python exp_c.py $c 256 2 4 8; /private/tmp/claude-501/s/741790559268/scratchpad/venv/bin/python exp_c.py $c 128 2 4; done
