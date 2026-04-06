"""
undo_stack.py — Pure-Python bounded undo/redo history.

No Taichi dependency; safe to import in any context.
"""


class UndoStack:
    """Bounded undo/redo history for Scene state snapshots.

    Each snapshot is a plain-Python list of per-object state dicts produced by
    ``Scene._snapshot_state()``.  The stack is capped at *max_depth* entries so
    memory usage is bounded regardless of session length.

    Usage (via the Scene helper methods)::

        scene.push_undo_state()   # call before any mutating operation
        scene.undo()              # step backwards (returns True if available)
        scene.redo()              # step forwards  (returns True if available)
    """

    def __init__(self, max_depth: int = 32):
        self._stack     = []   # list of state snapshots
        self._index     = -1   # index of the currently active snapshot
        self._max_depth = max_depth

    # ------------------------------------------------------------------
    def push(self, state) -> None:
        """Push *state* onto the stack, discarding any redo history."""
        # Truncate any future states (redo history is invalidated by new edits)
        self._stack = self._stack[:self._index + 1]
        self._stack.append(state)
        # Evict oldest entry when the cap is exceeded
        if len(self._stack) > self._max_depth:
            self._stack.pop(0)
        self._index = len(self._stack) - 1

    def undo(self):
        """Step back one state.  Returns the snapshot to restore, or None."""
        if self._index > 0:
            self._index -= 1
            return self._stack[self._index]
        return None

    def redo(self):
        """Step forward one state.  Returns the snapshot to restore, or None."""
        if self._index < len(self._stack) - 1:
            self._index += 1
            return self._stack[self._index]
        return None

    @property
    def can_undo(self) -> bool:
        return self._index > 0

    @property
    def can_redo(self) -> bool:
        return self._index < len(self._stack) - 1

    @property
    def depth(self) -> int:
        """Number of states currently stored in the stack."""
        return len(self._stack)
