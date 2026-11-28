"""
undo_stack.py — Pure-Python bounded undo/redo history.

No Taichi dependency; safe to import in any context.
"""

from collections import deque


class UndoStack:
    """Bounded undo/redo history for Scene state snapshots.

    Each snapshot is a plain-Python list of per-object state dicts produced by
    ``Scene._snapshot_state()``.  The stack is capped at *max_depth* entries so
    memory usage is bounded regardless of session length.

    Usage (via the Scene helper methods)::

        scene.push_undo_state()   # call after each mutating operation
        scene.undo()              # step backwards (returns True if available)
        scene.redo()              # step forwards  (returns True if available)
    """

    def __init__(self, max_depth: int = 32):
        self._max_depth = max_depth
        self._stack     = deque(maxlen=max_depth)  # bounded; O(1) left-eviction
        self._index     = -1   # index of the currently active snapshot

    # ------------------------------------------------------------------
    def push(self, state) -> None:
        """Push *state* onto the stack, discarding any redo history."""
        # Truncate any future states (redo history is invalidated by new edits).
        # deque does not support slicing, so pop from the right until only the
        # current history remains.
        while len(self._stack) > self._index + 1:
            self._stack.pop()
        # Append new state; deque auto-evicts the oldest entry when maxlen is
        # reached — O(1), no manual cap/evict logic needed.
        self._stack.append(state)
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
    def current_index(self) -> int:
        """Index of the currently active snapshot (0-based)."""
        return self._index

    @property
    def depth(self) -> int:
        """Number of states currently stored in the stack."""
        return len(self._stack)
