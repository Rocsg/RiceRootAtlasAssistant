import unittest
from tempfile import TemporaryDirectory
import numpy as np
import tifffile

from rice_root_atlas_assistant.tiller_capture import export_patch, sparse_target


class CaptureTests(unittest.TestCase):
    def test_roundtrip_aligned_scores_unknowns_and_conflicts(self):
        coords = np.indices((5,3,3)).transpose(1,2,3,0)
        ct = coords[...,0].astype(np.float32)/4
        tissue = np.ones_like(ct,bool)
        tissue[0,1,1] = False
        imgs = np.stack((ct,tissue,np.ones_like(ct)))
        points = [[2,1,1],[1,2,2],[3,2,2],[20,1,0]]
        with TemporaryDirectory() as root:
            folder = export_patch(imgs,coords,ct,points=points,voxel=200,pitch=200,source="s",tiller=2,
                                  anchor=[2,1,1],t0=[0,0,0],checkpoint="m",root=root)
            a,b,c,d = [tifffile.imread(p) for p in sorted(folder.glob("*.tif"))]
            self.assertTrue(all(x.dtype==np.float32 and x.shape==ct.shape for x in (a,b,c,d)))
            np.testing.assert_equal(a,ct)
            np.testing.assert_equal(b[:,1,1],[np.nan,0,.5,1,1])
            self.assertEqual(np.isfinite(b).sum(),4)
            np.testing.assert_equal(c,np.where(tissue,ct,np.nan))
            np.testing.assert_equal(d,tissue)
            self.assertTrue(np.isnan(sparse_target(coords,tissue,tissue,[],1)).all())
