"""One model-sorted Lab menu; node APIs and registration remain unchanged."""
import importlib
import unittest

from .release_scope import RELEASE_030, LTX_FACEID
from .. import NODE_CLASS_MAPPINGS, _NODE_CATEGORIES, _make_unavailable_node

SUITE_LABS={
    'SDMLXFlux2LabRuntimePlan':'FLUX.2',
    'SDMLXFlux2LabKSampler':'FLUX.2',
    'SDMLXMSRPrompt':'LTX 2.3',
    'SDMLXLiconMSRPrepare':'LTX 2.3',
    'SDMLXLTX2MSRReferenceLab':'LTX 2.3',
    'SDMLXLTX2BestFaceIDReferenceLab':'LTX 2.3',
}


class LabCategoryTests(unittest.TestCase):
    def test_exact_suite_lab_inventory_and_model_categories(self):
        actual={name:cls.CATEGORY for name,cls in NODE_CLASS_MAPPINGS.items()
                if cls.CATEGORY.startswith('SDMLX Lab/')}
        expected = {} if RELEASE_030 else {name: 'SDMLX Lab/'+family for name,family in SUITE_LABS.items()}
        self.assertEqual(actual, expected)

    def test_no_split_lab_or_experimental_folders(self):
        for name,cls in NODE_CLASS_MAPPINGS.items():
            category=cls.CATEGORY
            if 'Lab' in category or 'Experimental' in category:
                self.assertTrue(category.startswith('SDMLX Lab/'),(name,category))
                self.assertEqual(len(category.split('/')),2,(name,category))

    def test_public_faceid_and_shared_ltx_nodes_stay_public(self):
        expected_faceid = set() if RELEASE_030 else LTX_FACEID
        self.assertEqual(LTX_FACEID & NODE_CLASS_MAPPINGS.keys(), expected_faceid)
        for name in (*expected_faceid, 'SDMLX_LTX2Conditioning',
                     'SDMLXLTX2Sampler','SDMLXRIFEFrameInterpolate'):
            self.assertTrue(NODE_CLASS_MAPPINGS[name].CATEGORY.startswith('SDMLX/'),name)
            self.assertNotIn(name,SUITE_LABS)

    def test_registry_fallback_uses_same_categories(self):
        for name in SUITE_LABS:
            self.assertNotIn(name,_NODE_CATEGORIES)
        for name in ('SDMLXTextEncodeKrea2OstrisEdit','SDMLXKrea2OstrisEditModelPatch',
                     'SDMLXKrea2EditGroundedEncode','SDMLXKrea2EditModelPatch'):
            expected='SDMLX/Conditioning'
            self.assertEqual(_NODE_CATEGORIES[name],expected)
            self.assertEqual(_make_unavailable_node(name).CATEGORY,expected)

    def test_direct_msr_modules_and_optional_registration_agree(self):
        package=__package__.rsplit('.',1)[0]
        if RELEASE_030:
            self.assertIsNone(importlib.util.find_spec(package+'.ltx2_lab_nodes'))
            self.assertTrue(SUITE_LABS.keys().isdisjoint(NODE_CLASS_MAPPINGS))
            return
        labs=importlib.import_module(package+'.ltx2_lab_nodes')
        for name,cls in labs.NODE_CLASS_MAPPINGS.items():
            self.assertIs(cls,NODE_CLASS_MAPPINGS[name])
            self.assertEqual(cls.CATEGORY,'SDMLX Lab/LTX 2.3')


if __name__=='__main__':unittest.main()
