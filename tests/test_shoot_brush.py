import unittest

import numpy as np

from rice_root_atlas_assistant import shoot_brush as brush


class BrushGeometryTests(unittest.TestCase):
    def test_atlas_footprints_are_owned_by_joint_model(self):
        from rice_root_atlas_assistant.brush_map import fuse
        regions = np.array([[[-1,0,1,2,2,2,3]]],np.int8)
        sub = np.array([[[2,2,2,0,1,2,2]]],np.uint8)
        grid = lambda a:(a,np.zeros(3),1.)
        self.assertIsNone(fuse(None,grid(sub)))
        np.testing.assert_array_equal(fuse(grid(regions),None)[0],[[[0,4,5,1,1,1,3]]])
        np.testing.assert_array_equal(fuse(grid(regions),grid(sub))[0],[[[0,4,5,1,1,2,3]]])

    def test_root_boundary_fade_is_one_sided_and_leaves_classes_untouched(self):
        from rice_root_atlas_assistant.brush_map import root_edge_weight
        labels = np.full((7,8,12),2,np.uint8)
        labels[:,:,:4] = 5
        original = labels.copy()
        weight = root_edge_weight(labels)
        np.testing.assert_equal(weight[3,4], [0,0,0,0,0,40,128,215,255,255,255,255])
        np.testing.assert_array_equal(labels,original)

    def test_junction_tiller_mix_is_gradual_and_does_not_cross_gaps(self):
        from rice_root_atlas_assistant.brush_map import transition_weight
        labels = np.zeros((8,10,40),np.uint8)
        labels[1:6,1:4,2:20] = 1
        labels[1:6,1:4,20:37] = 2
        labels[1:6,5:7,2:37] = 1
        before = labels.copy()
        weight,start = transition_weight(labels)
        np.testing.assert_array_equal(start,[1,1,2])
        line = weight[2,1].astype(int)
        self.assertTrue((np.diff(line)>=0).all())
        self.assertGreater(np.count_nonzero((line>10)&(line<245)),3)
        self.assertEqual((line[0],line[-1]),(0,255))
        self.assertFalse(weight[2,4:].any())
        np.testing.assert_array_equal(labels,before)

    def test_training_grid_keeps_thin_disks_and_unknown_erasure(self):
        from rice_root_atlas_assistant.brush_segmentation import raster,smooth
        marks = [dict(center=[3,4,4],radius=3,axis=0,label=2),
                 dict(center=[4,4,4],radius=1,axis=-1,label=0)]
        y = raster(marks,(5,5,5),np.zeros(3),2)
        self.assertEqual(y[2,2,2],0)
        self.assertEqual(y[2,2,1],2)
        self.assertFalse(y[1].any())
        tissue = np.ones_like(y,bool)
        tissue[2] = False
        scores = np.ones_like(y,float)
        scores[:2] = 0
        result = smooth(scores,tissue)
        self.assertTrue((result[2]==0).all())
        self.assertTrue((result[:2]==1).all())
        self.assertTrue((result[3:]==2).all())

    def test_slices_agree_on_exact_disk_ball_and_erased_voxels(self):
        coords = np.indices((9,10,11))
        distance = ((coords-np.array([1,4,7])[:,None,None,None])**2).sum(0)
        for axis in (-1,0,1,2):
            stamps = [dict(center=[1,4,7],radius=3,axis=axis,label=2),
                      dict(center=[1,4,7],radius=1,axis=-1,label=0)]
            brush.validate(stamps, distance.shape)
            expected = 2*((distance<=9) & (distance>1))
            if axis >= 0:
                expected *= coords[axis] == stamps[0]["center"][axis]
            for view in range(3):
                slices = np.moveaxis(expected,view,0)
                for z,plane in enumerate(slices):
                    got = brush.plane_labels(stamps,view,z,[1,2],plane[1:,2:].shape)
                    np.testing.assert_array_equal(got,plane[1:,2:])
