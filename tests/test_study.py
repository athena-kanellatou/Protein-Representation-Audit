import unittest
import numpy as np
import pandas as pd
from study import pool_numpy, composition, perturb, check_splits, groups, eligible, LOCS

class StudyTests(unittest.TestCase):
    def test_pool_excludes_special_and_pad(self):
        h=np.array([[[999.,999.],[2.,4.],[4.,6.],[999.,999.],[999.,999.]]])
        np.testing.assert_array_equal(pool_numpy(h,[[1,1,1,1,0]],[[1,0,0,1,1]]),[[3,5]])
    def test_composition(self):
        a=composition(['AACD']); self.assertEqual(a[0,0],4); self.assertAlmostEqual(a[0,1:].sum(),1)
    def test_targeted_zero_projection_and_matched_displacement(self):
        z=np.array([[3.,4.],[-1.,2.]]); u=np.array([1.,0.]); v=np.array([0.,1.])
        t=perturb(z,u,u,1); r=perturb(z,u,v,1)
        np.testing.assert_allclose(t@u,[0,0]); np.testing.assert_allclose(np.linalg.norm(t-z,axis=1),np.linalg.norm(r-z,axis=1))
        np.testing.assert_array_equal(perturb(z,u,u,0),z)
    def test_audit_identical_components(self):
        a='ACDEFGHIKLMNPQRSTVWY'*3
        b='W'*60
        g,e=groups([a,a,b]); self.assertEqual(g[0],g[1]); self.assertNotEqual(g[0],g[2]); self.assertEqual(len(e),1)
    def test_split_leakage_fails(self):
        a=pd.DataFrame({'ACC':['a','b'],'Sequence':['AA','CC'],'group':[1,1],'grouped_split':['train','test'],'random_split':['train','test'],'label':[0,1]})
        with self.assertRaises(AssertionError): check_splits(a)
    def test_conflicts_and_invalid_sequences(self):
        def row(id,s,label):
            v={x:0 for x in LOCS}; v.update({'ACC':id,'Sequence':s,'Partition':0,'Nucleus':label,'Cytoplasm':1-label}); return v
        a=pd.DataFrame([row('a','A'*60,0),row('b','A'*60,1),row('c','C'*60,0),row('d','X'*60,0)])
        out,c=eligible(a); self.assertEqual(out.ACC.tolist(),['c']); self.assertEqual(c['conflicting_sequences'],2); self.assertEqual(c['noncanonical'],1)

if __name__=='__main__': unittest.main()
