#!/usr/bin/env python3
"""
test_undo_stack.py — Unit tests for the UndoStack class.

Pure Python; no Taichi initialisation required.
"""

import sys
import unittest
from pathlib import Path

# Ensure the repo root is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fluidform.undo_stack import UndoStack


class TestUndoStackDepth(unittest.TestCase):

    def test_push_grows_depth(self):
        """Push up to max_depth — depth grows correctly."""
        stack = UndoStack(max_depth=5)
        for i in range(5):
            stack.push({"v": i})
            self.assertEqual(stack.depth, i + 1)

    def test_push_over_limit_evicts_oldest(self):
        """Pushing beyond max_depth evicts the oldest state, not the newest."""
        stack = UndoStack(max_depth=3)
        stack.push({"v": 0})
        stack.push({"v": 1})
        stack.push({"v": 2})
        stack.push({"v": 3})   # oldest (v=0) should be evicted
        self.assertEqual(stack.depth, 3)
        # Navigate to oldest surviving entry
        stack.undo()  # back to v=2
        stack.undo()  # back to v=1
        oldest = stack.undo()  # can't go further — returns None (at index 0)
        # The oldest entry in the stack after eviction should be v=1
        # (v=0 was evicted, so index-0 is now v=1)
        # After two undos from index 2 we're at index 0 which holds v=1
        self.assertIsNone(oldest)
        # Confirm current state is v=1 (first remaining state)
        state = stack.redo()
        self.assertEqual(state["v"], 2)

    def test_depth_after_eviction(self):
        """Depth is capped at max_depth after eviction."""
        stack = UndoStack(max_depth=4)
        for i in range(10):
            stack.push({"v": i})
        self.assertEqual(stack.depth, 4)


class TestUndoStackUndoRedo(unittest.TestCase):

    def test_undo_on_single_entry_returns_none(self):
        """undo() on a stack with only the seed state returns None."""
        stack = UndoStack(max_depth=10)
        stack.push({"v": 0})
        result = stack.undo()
        self.assertIsNone(result)

    def test_undo_step_back_redo_step_forward(self):
        """undo() steps back, redo() steps forward; values match what was pushed."""
        stack = UndoStack(max_depth=10)
        stack.push({"v": 0})
        stack.push({"v": 1})
        stack.push({"v": 2})

        state = stack.undo()
        self.assertEqual(state["v"], 1)

        state = stack.redo()
        self.assertEqual(state["v"], 2)

    def test_push_after_undo_truncates_redo_history(self):
        """Pushing after an undo discards the redo branch."""
        stack = UndoStack(max_depth=10)
        stack.push({"v": 0})
        stack.push({"v": 1})
        stack.push({"v": 2})
        stack.undo()            # back to v=1
        stack.push({"v": 99})  # new branch — v=2 is gone
        self.assertFalse(stack.can_redo)
        self.assertEqual(stack.depth, 3)  # [v=0, v=1, v=99]

    def test_full_undo_redo_sequence(self):
        """Round-trip: push A, B, C → undo → undo → redo → redo gives correct states."""
        stack = UndoStack(max_depth=10)
        stack.push({"v": "A"})
        stack.push({"v": "B"})
        stack.push({"v": "C"})

        self.assertEqual(stack.undo()["v"], "B")
        self.assertEqual(stack.undo()["v"], "A")
        self.assertIsNone(stack.undo())       # exhausted

        self.assertEqual(stack.redo()["v"], "B")
        self.assertEqual(stack.redo()["v"], "C")
        self.assertIsNone(stack.redo())       # exhausted


class TestUndoStackCanUndoRedo(unittest.TestCase):

    def test_can_undo_false_at_bottom(self):
        """can_undo is False when the index is at 0."""
        stack = UndoStack(max_depth=10)
        stack.push({"v": 0})
        self.assertFalse(stack.can_undo)

    def test_can_undo_true_after_second_push(self):
        """can_undo becomes True once there is a previous state."""
        stack = UndoStack(max_depth=10)
        stack.push({"v": 0})
        stack.push({"v": 1})
        self.assertTrue(stack.can_undo)

    def test_can_redo_false_at_top(self):
        """can_redo is False when the index points to the latest entry."""
        stack = UndoStack(max_depth=10)
        stack.push({"v": 0})
        stack.push({"v": 1})
        self.assertFalse(stack.can_redo)

    def test_can_redo_true_after_undo(self):
        """can_redo becomes True after an undo."""
        stack = UndoStack(max_depth=10)
        stack.push({"v": 0})
        stack.push({"v": 1})
        stack.undo()
        self.assertTrue(stack.can_redo)

    def test_can_redo_false_after_new_push(self):
        """can_redo is False after a new push invalidates the redo branch."""
        stack = UndoStack(max_depth=10)
        stack.push({"v": 0})
        stack.push({"v": 1})
        stack.undo()
        stack.push({"v": 2})
        self.assertFalse(stack.can_redo)

    def test_border_case_single_entry(self):
        """Single entry: can_undo False, can_redo False."""
        stack = UndoStack(max_depth=10)
        stack.push({"v": 0})
        self.assertFalse(stack.can_undo)
        self.assertFalse(stack.can_redo)

    def test_border_case_at_max(self):
        """At max_depth entries, can_undo True, can_redo False at top."""
        stack = UndoStack(max_depth=4)
        for i in range(4):
            stack.push({"v": i})
        self.assertTrue(stack.can_undo)
        self.assertFalse(stack.can_redo)


if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite  = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestUndoStackDepth))
    suite.addTests(loader.loadTestsFromTestCase(TestUndoStackUndoRedo))
    suite.addTests(loader.loadTestsFromTestCase(TestUndoStackCanUndoRedo))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
