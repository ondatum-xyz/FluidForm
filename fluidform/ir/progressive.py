"""The progressive-refinement schedule of the path tracer, with no GPU in it.

``Scene.render`` in Ray Trace mode restarts accumulation when the scene changes
or the camera moves, shows a quick two-sample frame while the camera moves, and
once it stops refines in passes: every 4th pixel for 4 frames, every 2nd for 4,
then every pixel, accumulating forever until each tile's variance settles. This
is that state machine, one :meth:`Progressive.plan` per displayed frame, so the
WGSL session (``wgsl_run.PathSession``) and the tests share it.
"""
from __future__ import annotations

from dataclasses import dataclass

FRAMES_PER_STRIDE = 4      # frames at each coarse stride before halving it
MOTION_SUPERSAMPLES = 2    # samples per frame while the camera moves
MARK_EVERY = 8             # frames between convergence scans at full resolution


@dataclass
class Step:
    """What to do for one frame.

    ``clear`` zeroes the accumulation first; ``samples`` path samples are added
    (0: nothing to do, the display already holds the final image), the first
    numbered ``first_sample``, each every ``stride``-th pixel; ``adaptive``
    lets them skip converged tiles; ``display`` is 'none', 'blocks' (coarse
    pixels repeated over their blocks) or 'full'; ``mark`` runs the
    convergence scan afterwards and reports back through :meth:`Progressive.scanned`.
    """
    clear: bool = False
    samples: int = 0
    first_sample: int = 0
    stride: int = 1
    adaptive: bool = False
    display: str = "none"
    mark: bool = False


class Progressive:
    def __init__(self, total_tiles: int):
        self.total_tiles = total_tiles
        self.anim_dirty_count = 0
        self.anim_mode = False
        self.restart()

    def restart(self) -> None:
        self.frame_count = 0
        self.stride = 4
        self.phase = 0
        self.fully_converged = False

    @property
    def settled(self) -> bool:
        """True when a frame would add nothing: full resolution, every tile converged."""
        return self.stride == 1 and self.fully_converged

    def plan(self, moving: bool = False, scene_dirty: bool = False, over_ui: bool = False) -> Step:
        clear = False
        if scene_dirty:
            # Two dirty frames in a row (a live fluid, an animated parameter): stay
            # coarse so every frame shows something.
            self.anim_dirty_count += 1
            self.anim_mode = self.anim_dirty_count >= 2
            self.restart()
            clear = True
        else:
            self.anim_dirty_count = 0
            self.anim_mode = False
        if moving:
            self.restart()
            self.frame_count = MOTION_SUPERSAMPLES
            return Step(clear=True, samples=MOTION_SUPERSAMPLES, first_sample=0, stride=1,
                        adaptive=False, display="full")
        if self.settled and not over_ui:
            return Step(clear=clear)
        step = Step(clear=clear, samples=1, first_sample=self.frame_count, stride=self.stride)
        self.frame_count += 1
        self.phase += 1
        if self.anim_mode:
            step.display = "blocks" if self.stride > 1 else "full"
        elif self.stride > 1:
            step.display = "blocks"
            if self.phase >= FRAMES_PER_STRIDE:
                self.stride //= 2
                self.phase = 0
        else:
            step.display = "full"
            step.adaptive = True
            step.mark = self.frame_count % MARK_EVERY == 0
        return step

    def scanned(self, converged_tiles: int) -> None:
        """Report the convergence scan a ``mark`` step asked for."""
        self.fully_converged = converged_tiles >= self.total_tiles
