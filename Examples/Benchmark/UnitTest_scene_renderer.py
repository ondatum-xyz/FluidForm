import unittest
import taichi as ti
import sys
import os
from unittest.mock import MagicMock, patch

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidform.SceneRenderer import Scene, BuildVolume, Camera
from fluidform.GeometryObject import GeometryObject, Material
from fluidform.Primitives import Box

# Initialize Taichi on CPU to avoid GPU requirement for tests
ti.init(arch=ti.cpu)

class TestBuildVolume(unittest.TestCase):
    def test_init(self):
        center = [0.0, 10.0, 0.0]
        size = [20.0, 20.0, 20.0]
        bv = BuildVolume(center, size, shape='box')
        
        # Check values
        # ti.Vector comparison returns element-wise result
        self.assertTrue(all(bv.center_val == ti.Vector(center)))
        self.assertTrue(all(bv.size_val == ti.Vector(size)))
        self.assertEqual(bv.shape_id, 0)

    def test_cylinder_shape(self):
        bv = BuildVolume([0,0,0], [10,10,10], shape='cylinder')
        self.assertEqual(bv.shape_id, 1)

class TestCamera(unittest.TestCase):
    def setUp(self):
        # Patch ti.ui.Camera since we might not have a window context
        self.patcher = patch('taichi.ui.Camera')
        self.MockTiCamera = self.patcher.start()

    def tearDown(self):
        self.patcher.stop()

    def test_init(self):
        pos = (10, 10, 10)
        target = (0, 0, 0)
        cam = Camera(pos=pos, target=target)
        
        self.assertIsNotNone(cam.cam)
        self.assertFalse(cam.orbit_mode)
        
        # Verify calls to the mock
        self.MockTiCamera.return_value.position.assert_called_with(*pos)
        self.MockTiCamera.return_value.lookat.assert_called_with(*target)

    def test_reset(self):
        cam = Camera(pos=(5, 5, 5), target=(0, 0, 0))
        cam.reset_camera()
        
        self.MockTiCamera.return_value.position.assert_called_with(5.0, 5.0, 5.0)
        self.MockTiCamera.return_value.lookat.assert_called_with(0.0, 0.0, 0.0)

class TestScene(unittest.TestCase):
    def setUp(self):
        # Use headless mode to avoid creating a window
        self.scene = Scene(name="Test Scene", res=(100, 100), headless=True)

    def test_init(self):
        self.assertTrue(self.scene.headless)
        self.assertEqual(self.scene.res, (100, 100))
        self.assertIsNotNone(self.scene.camera)
        # Check default render-quality tier (0 = Reflections, raster mode)
        self.assertEqual(self.scene.render_mode[None], 0)

    def test_add_objects_and_sync(self):
        # Create a dummy object
        box = Box(center=ti.Vector([0.0, 0.0, 0.0]), bounds=ti.Vector([1.0, 1.0, 1.0]))
        box.material = Material(color=ti.Vector([1.0, 0.0, 0.0]))
        
        scene = Scene(objects=[box], headless=True)
        
        # Verify object count
        self.assertEqual(len(scene.objects), 1)
        
        # Sync to GPU (CPU in this test env)
        scene.sync_objects_to_gpu()
        
        # Check buffer
        obj_data = scene.obj_buffer[0]
        self.assertEqual(obj_data.type_id, 0) # Box ID
        self.assertAlmostEqual(obj_data.params.x, 1.0) # Bounds X
        self.assertAlmostEqual(obj_data.material.color.x, 1.0) # Red channel

    def test_layout_generation(self):
        layout = self.scene._get_layout()
        self.assertIn('controls', layout)
        self.assertIn('slicing', layout)
        self.assertNotIn('field', layout)
        
        # Test with field
        scene_field = Scene(field=MagicMock(), headless=True)
        layout_field = scene_field._get_layout()
        self.assertIn('field', layout_field)

    def test_set_theme(self):
        # Assuming 'Classic' theme exists in the imported themes
        self.scene.set_theme('Classic')
        self.assertEqual(self.scene.current_theme, 'Classic')
        
    def test_bvh_construction(self):
        # Add a few objects
        b1 = Box(center=ti.Vector([0,0,0]), bounds=ti.Vector([1,1,1]))
        b2 = Box(center=ti.Vector([10,0,0]), bounds=ti.Vector([1,1,1]))
        
        scene = Scene(objects=[b1, b2], headless=True)
        
        # BVH should be built in init
        self.assertGreater(scene.num_bvh_nodes, 0)
        self.assertNotEqual(scene.root_idx[None], -1)

if __name__ == '__main__':
    unittest.main()