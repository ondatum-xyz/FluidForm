#!/usr/bin/env python3
"""
test_pipe_network.py — PipeNetworkBuilder unit tests.

Pure Python — no Taichi initialisation required.
Tests the geometry spec layer (_compute_specs) and the _direction_to_quat
helper.  Taichi object construction (build()) is thin delegation and is
covered by other test suites that already exercise Pipe/Sphere creation.

Covers fluidform/pipe_network.py:
  - add_node returns sequential indices
  - node_count / edge_count properties
  - _compute_specs: 2-node 1-edge → 1 segment spec, 0 joint specs
  - _compute_specs: 3-node chain → 2 segments, 1 joint at shared node
  - _compute_specs: triangle → 3 segments, 3 joints
  - segment height == distance between endpoint nodes
  - segment center == midpoint of endpoint nodes
  - segment mean_radius == outer_radius - wall_thickness/2
  - segment orientation quaternion correctly maps Y to edge direction
  - joint radius == outer_radius
  - joint center == node position
  - clear() resets node/edge lists
  - Error: out-of-range node index → IndexError
  - Error: self-loop edge → ValueError
  - Error: wall_thickness >= outer_radius → ValueError
  - Error: wall_thickness <= 0 → ValueError
  - Error: wrong-dimension position → ValueError
  - _direction_to_quat: Y-aligned → identity
  - _direction_to_quat: Y-anti-aligned → 180° X rotation
  - _direction_to_quat: +X, +Z, diagonal directions map correctly
  - _direction_to_quat: unnormalised input works
  - _direction_to_quat: output is a unit quaternion

Usage
-----
    python Tests/test_pipe_network.py
    python -m pytest Tests/test_pipe_network.py -v
"""

from __future__ import annotations

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from fluidform.pipe_network import PipeNetworkBuilder, _direction_to_quat


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _quat_rotate(q: list, v: list) -> np.ndarray:
    """Rotate vector v by quaternion q = [x, y, z, w] (Taichi convention)."""
    qx, qy, qz, qw = q
    q_xyz = np.array([qx, qy, qz])
    vec = np.array(v, dtype=float)
    uv = np.cross(q_xyz, vec)
    uuv = np.cross(q_xyz, uv)
    return vec + 2.0 * (qw * uv + uuv)


# ---------------------------------------------------------------------------
# 1. Builder state management
# ---------------------------------------------------------------------------

class TestBuilderState(unittest.TestCase):

    def test_add_node_returns_sequential_indices(self):
        net = PipeNetworkBuilder()
        self.assertEqual(net.add_node([0, 0, 0]), 0)
        self.assertEqual(net.add_node([1, 0, 0]), 1)
        self.assertEqual(net.add_node([2, 0, 0]), 2)

    def test_node_count_increments(self):
        net = PipeNetworkBuilder()
        self.assertEqual(net.node_count, 0)
        net.add_node([0, 0, 0])
        self.assertEqual(net.node_count, 1)
        net.add_node([1, 0, 0])
        self.assertEqual(net.node_count, 2)

    def test_edge_count_increments(self):
        net = PipeNetworkBuilder()
        net.add_node([0, 0, 0])
        net.add_node([1, 0, 0])
        self.assertEqual(net.edge_count, 0)
        net.add_edge(0, 1)
        self.assertEqual(net.edge_count, 1)

    def test_clear_resets_counts_to_zero(self):
        net = PipeNetworkBuilder()
        net.add_node([0, 0, 0])
        net.add_node([1, 0, 0])
        net.add_edge(0, 1)
        net.clear()
        self.assertEqual(net.node_count, 0)
        self.assertEqual(net.edge_count, 0)


# ---------------------------------------------------------------------------
# 2. Error paths
# ---------------------------------------------------------------------------

class TestErrorPaths(unittest.TestCase):

    def test_wall_thickness_zero_raises(self):
        with self.assertRaises(ValueError):
            PipeNetworkBuilder(outer_radius=0.1, wall_thickness=0.0)

    def test_wall_thickness_negative_raises(self):
        with self.assertRaises(ValueError):
            PipeNetworkBuilder(outer_radius=0.1, wall_thickness=-0.01)

    def test_wall_thickness_equals_outer_radius_raises(self):
        with self.assertRaises(ValueError):
            PipeNetworkBuilder(outer_radius=0.1, wall_thickness=0.1)

    def test_wall_thickness_exceeds_outer_radius_raises(self):
        with self.assertRaises(ValueError):
            PipeNetworkBuilder(outer_radius=0.1, wall_thickness=0.2)

    def test_out_of_range_edge_raises_index_error(self):
        net = PipeNetworkBuilder()
        net.add_node([0, 0, 0])
        with self.assertRaises(IndexError):
            net.add_edge(0, 1)  # node 1 does not exist

    def test_self_loop_raises_value_error(self):
        net = PipeNetworkBuilder()
        net.add_node([0, 0, 0])
        with self.assertRaises(ValueError):
            net.add_edge(0, 0)

    def test_2d_position_raises_value_error(self):
        net = PipeNetworkBuilder()
        with self.assertRaises(ValueError):
            net.add_node([0, 0])

    def test_4d_position_raises_value_error(self):
        net = PipeNetworkBuilder()
        with self.assertRaises(ValueError):
            net.add_node([0, 0, 0, 0])


# ---------------------------------------------------------------------------
# 3. Single segment (2 nodes, 1 edge)
# ---------------------------------------------------------------------------

class TestSingleSegment(unittest.TestCase):

    def setUp(self):
        net = PipeNetworkBuilder(outer_radius=0.1, wall_thickness=0.02)
        net.add_node([0.0, 0.0, 0.0])
        net.add_node([2.0, 0.0, 0.0])
        net.add_edge(0, 1)
        self.segs, self.joints = net._compute_specs()
        self.outer_r = 0.1
        self.thickness = 0.02

    def test_one_segment_spec(self):
        self.assertEqual(len(self.segs), 1)

    def test_no_joints_for_degree_one_nodes(self):
        self.assertEqual(len(self.joints), 0)

    def test_segment_height_equals_edge_length(self):
        self.assertAlmostEqual(self.segs[0]["height"], 2.0, places=12)

    def test_segment_center_is_midpoint(self):
        c = self.segs[0]["center"]
        self.assertAlmostEqual(c[0], 1.0, places=12)
        self.assertAlmostEqual(c[1], 0.0, places=12)
        self.assertAlmostEqual(c[2], 0.0, places=12)

    def test_segment_mean_radius(self):
        expected = self.outer_r - self.thickness / 2.0  # 0.09
        self.assertAlmostEqual(self.segs[0]["mean_radius"], expected, places=12)

    def test_segment_thickness(self):
        self.assertAlmostEqual(self.segs[0]["thickness"], self.thickness, places=12)

    def test_segment_orientation_maps_y_to_plus_x(self):
        q = self.segs[0]["orientation"]
        y_world = _quat_rotate(q, [0.0, 1.0, 0.0])
        np.testing.assert_allclose(y_world, [1.0, 0.0, 0.0], atol=1e-8)


# ---------------------------------------------------------------------------
# 4. Three-node chain (2 segments, 1 joint)
# ---------------------------------------------------------------------------

class TestChainThreeNodes(unittest.TestCase):

    def setUp(self):
        net = PipeNetworkBuilder(outer_radius=0.05, wall_thickness=0.01)
        n0 = net.add_node([0.0, 0.0, 0.0])
        n1 = net.add_node([1.0, 0.0, 0.0])
        n2 = net.add_node([1.0, 1.0, 0.0])
        net.add_edge(n0, n1)
        net.add_edge(n1, n2)
        self.segs, self.joints = net._compute_specs()
        self.outer_r = 0.05

    def test_two_segment_specs(self):
        self.assertEqual(len(self.segs), 2)

    def test_one_joint_at_shared_node(self):
        self.assertEqual(len(self.joints), 1)

    def test_joint_center_at_node1(self):
        c = self.joints[0]["center"]
        self.assertAlmostEqual(c[0], 1.0, places=12)
        self.assertAlmostEqual(c[1], 0.0, places=12)
        self.assertAlmostEqual(c[2], 0.0, places=12)

    def test_joint_radius_equals_outer_radius(self):
        self.assertAlmostEqual(self.joints[0]["radius"], self.outer_r, places=12)

    def test_first_segment_height(self):
        self.assertAlmostEqual(self.segs[0]["height"], 1.0, places=12)

    def test_second_segment_height(self):
        self.assertAlmostEqual(self.segs[1]["height"], 1.0, places=12)

    def test_second_segment_orientation_maps_y_to_plus_y(self):
        # Edge n1→n2 goes along +Y; pipe Y should map to world +Y
        q = self.segs[1]["orientation"]
        y_world = _quat_rotate(q, [0.0, 1.0, 0.0])
        np.testing.assert_allclose(y_world, [0.0, 1.0, 0.0], atol=1e-8)


# ---------------------------------------------------------------------------
# 5. Triangle (3 nodes, 3 edges, 3 joints)
# ---------------------------------------------------------------------------

class TestTriangle(unittest.TestCase):

    def setUp(self):
        self.nodes = [
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 0.0, 0.0]),
            np.array([0.5, 1.0, 0.0]),
        ]
        net = PipeNetworkBuilder(outer_radius=0.1, wall_thickness=0.02)
        for p in self.nodes:
            net.add_node(p.tolist())
        net.add_edge(0, 1)
        net.add_edge(1, 2)
        net.add_edge(2, 0)
        self.segs, self.joints = net._compute_specs()

    def test_three_segment_specs(self):
        self.assertEqual(len(self.segs), 3)

    def test_three_joints(self):
        self.assertEqual(len(self.joints), 3)

    def test_segment_heights_match_distances(self):
        edges = [(0, 1), (1, 2), (2, 0)]
        for i, (a, b) in enumerate(edges):
            expected = float(np.linalg.norm(self.nodes[b] - self.nodes[a]))
            self.assertAlmostEqual(
                self.segs[i]["height"], expected, places=12,
                msg=f"segment {i} height mismatch"
            )

    def test_segment_centers_are_midpoints(self):
        edges = [(0, 1), (1, 2), (2, 0)]
        for i, (a, b) in enumerate(edges):
            expected = ((self.nodes[a] + self.nodes[b]) / 2.0).tolist()
            for k in range(3):
                self.assertAlmostEqual(
                    self.segs[i]["center"][k], expected[k], places=12,
                    msg=f"segment {i} center[{k}] mismatch"
                )


# ---------------------------------------------------------------------------
# 6. _direction_to_quat
# ---------------------------------------------------------------------------

class TestDirectionToQuat(unittest.TestCase):

    def _rotate(self, q, v):
        return _quat_rotate(q, v)

    def test_y_aligned_gives_identity(self):
        q = _direction_to_quat(np.array([0.0, 1.0, 0.0]))
        self.assertAlmostEqual(q[3], 1.0, places=8)
        self.assertAlmostEqual(q[0], 0.0, places=8)
        self.assertAlmostEqual(q[1], 0.0, places=8)
        self.assertAlmostEqual(q[2], 0.0, places=8)

    def test_neg_y_rotates_y_to_neg_y(self):
        q = _direction_to_quat(np.array([0.0, -1.0, 0.0]))
        result = self._rotate(q, [0.0, 1.0, 0.0])
        np.testing.assert_allclose(result, [0.0, -1.0, 0.0], atol=1e-8)

    def test_plus_x_direction(self):
        q = _direction_to_quat(np.array([1.0, 0.0, 0.0]))
        result = self._rotate(q, [0.0, 1.0, 0.0])
        np.testing.assert_allclose(result, [1.0, 0.0, 0.0], atol=1e-8)

    def test_plus_z_direction(self):
        q = _direction_to_quat(np.array([0.0, 0.0, 1.0]))
        result = self._rotate(q, [0.0, 1.0, 0.0])
        np.testing.assert_allclose(result, [0.0, 0.0, 1.0], atol=1e-8)

    def test_arbitrary_diagonal_direction(self):
        d = np.array([1.0, 1.0, 1.0])
        d = d / np.linalg.norm(d)
        q = _direction_to_quat(d)
        result = self._rotate(q, [0.0, 1.0, 0.0])
        np.testing.assert_allclose(result, d, atol=1e-8)

    def test_unnormalised_direction_works(self):
        q = _direction_to_quat(np.array([5.0, 0.0, 0.0]))
        result = self._rotate(q, [0.0, 1.0, 0.0])
        np.testing.assert_allclose(result, [1.0, 0.0, 0.0], atol=1e-8)

    def test_output_is_unit_quaternion(self):
        for d in [[1, 0, 0], [0, 0, 1], [1, 1, 0], [1, 1, 1], [0, -1, 0]]:
            q = _direction_to_quat(np.array(d, dtype=float))
            norm = math.sqrt(sum(x * x for x in q))
            self.assertAlmostEqual(
                norm, 1.0, places=8,
                msg=f"quaternion not unit for d={d}: norm={norm}"
            )

    def test_near_zero_direction_raises(self):
        with self.assertRaises(ValueError):
            _direction_to_quat(np.array([0.0, 0.0, 0.0]))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
