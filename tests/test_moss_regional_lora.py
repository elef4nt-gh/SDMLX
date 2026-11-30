"""Local CPU coverage for MOSS geometry-bound adapters and their workflow."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import mlx.core as mx
import numpy as np

from .release_scope import RELEASE_030
from .. import NODE_CLASS_MAPPINGS
from ..moss_native.contract import Config, identity
from ..moss_native.model import Transformer, rotary, time_features
from ..moss_native.regional import attach_regional, image_masks, region_spec
from ..moss_native.comfy_inputs import EXECUTION_CONTRACT
from ..moss_native import worker

mx.set_default_device(mx.cpu)
ROOT = Path(__file__).resolve().parents[1]
PACKAGE = __package__.rsplit('.', 1)[0]
BOXES = [{'bbox': [0, 0, 1000, 500]}, {'bbox': [0, 500, 1000, 1000]}]
NODE = 'SDMLX_MOSSRegionalLoraLoader'
CFG = Config(dim=16, ffn_dim=32, num_heads=2, num_layers=1, text_dim=8, latent_channels=4)


class RegionalTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        mx.random.seed(42)

    def entry(self, name, box, tensors, strength=1.):
        path = self.root / (name + '.safetensors')
        mx.save_safetensors(str(path), tensors)
        return dict(path=str(path), identity=identity(path), strength_model=strength,
                    region=region_spec(BOXES, box, 0., 0.))

    def two(self, name='layers.0.proj.q', out=16):
        return [self.entry(str(i), i, {
            name+'.lora_A.weight': mx.ones((1, 16)),
            name+'.lora_B.weight': mx.full((out, 1), float(i))}) for i in (1, 2)]

    def test_masks_overlap_and_subtoken_box(self):
        boxes = [{'bbox': [0, 250, 1000, 750]}, {'bbox': [0, 0, 1000, 1000]},
                 {'bbox': [1, 1, 2, 2]}]
        entries = [dict(region=region_spec(boxes, n, 0., 0.)) for n in (3, 2, 1)]
        masks = image_masks(entries, (2, 4))
        np.testing.assert_equal(np.array(masks[1]).reshape(2, 4), [[0,1,1,0]]*2)
        np.testing.assert_equal(np.array(masks[2]+masks[1]), np.ones((1,8,1)))
        self.assertEqual(mx.sum(image_masks(entries[:1], (2,4))[3]).item(), 1)
        with self.assertRaisesRegex(ValueError, 'box 4'):
            region_spec(boxes, 4, .1, 0.)

    def test_two_projections_text_isolation_and_reference_kv(self):
        for dtype in (mx.float32, mx.bfloat16):
            model = Transformer(CFG)
            model.set_dtype(dtype)
            entries = self.two('layers.0.proj.k')
            original = model.layers[0].proj['k']
            x = mx.ones((1, 6, 16), dtype=dtype)
            latent = mx.ones((1, 4, 1, 4))
            rope = rotary(1,4,0,8)
            expected_kv = model.reference_keys_values(latent, rope)
            runner = attach_regional(model, entries, (1, 4))
            token = runner.active.set(True)
            try:
                base = original(x)
                layer = model.layers[0].proj['k']
                expected = mx.concatenate((base[:,:2] + 16, base[:,2:4] + 32, base[:,4:]), axis=1)
                self.assertTrue(mx.array_equal(layer(x), expected).item())
            finally:
                runner.active.reset(token)
            for a, b in zip(expected_kv[0], runner.reference_keys_values(latent, rope)[0]):
                self.assertTrue(mx.array_equal(a, b).item())

    def test_fused_lokr_against_explicit_kronecker(self):
        # Fused offsets 16 and 32 cut inside groups of six output rows.
        w1 = mx.arange(8*4, dtype=mx.float32).reshape(8,4)
        left = mx.arange(12, dtype=mx.float32).reshape(6,2)
        right = mx.ones((2,4))
        name = 'layers.0.proj.qkv'
        entry = self.entry('kron', 1, {name+'.lokr_w1':w1, name+'.lokr_w2_a':left,
            name+'.lokr_w2_b':right, name+'.alpha':mx.array(4.)}, strength=.25)
        model = Transformer(CFG)
        initial = dict(model.layers[0].proj)
        runner = attach_regional(model, [entry], (1,4))
        x = mx.arange(6*16,dtype=mx.float32).reshape(1,6,16)
        dense = np.kron(np.array(w1), np.array(left@right))
        token = runner.active.set(True)
        try:
            for i, name in enumerate(('q','k','v')):
                delta = np.array(x) @ dense[i*16:i*16+16].T * .5
                delta[:,2:] = 0.
                np.testing.assert_allclose(np.array(model.layers[0].proj[name](x)),
                    np.array(initial[name](x)) + delta, rtol=1e-6)
        finally:
            runner.active.reset(token)

    def test_worker_cfg_swaps_character_outputs(self):
        entries = self.two('final_linear_video', 4)
        global_entry = self.entry('style', 1, {'final_linear_video.lora_A.weight':mx.ones((1,16)),
                                   'final_linear_video.lora_B.weight':mx.ones((4,1))}, .2)
        del global_entry['region']
        # Identical spatial input and rotary for each pixel makes the expected swap exact.
        arrays = dict(noise=np.ones((1,4,1,4), np.float32),
            positive=np.ones((1,2,8), np.float32), negative=-np.ones((1,1,8),np.float32),
            positive_mask=np.ones((1,2),bool), negative_mask=np.ones((1,1),bool),
            curve=np.array([1.,0.],np.float32), timestep_features=np.array(time_features([1000.],256))[None])
        for name,t in [('positive',2),('negative',1)]:
            arrays[name+'_rotary_sin_cos']=np.zeros((1,4+t,8), np.float32)
            arrays[name+'_rotary_sin_cos'][...,4:]=1
        np.savez(self.root/'input.npz', **arrays)
        req = dict(action='sample', path='fixture', steps=1, precision='fp32', cfg=2.,
                   execution_contract=EXECUTION_CONTRACT, lora_temporary_dtype='float32')
        def run(selected):
            (self.root/'request.json').write_text(json.dumps(dict(req,loras=selected)))
            mx.random.seed(42)
            with mock.patch.object(worker,'version',side_effect={'mlx':'0.32.2','mlx-vlm':'0.7.4','transformers':'5.14.0'}.__getitem__), mock.patch(
                    PACKAGE+'.moss_native.model.load_transformer', return_value=Transformer(CFG)):
                worker.main(self.root)
            with np.load(self.root/'result.npz') as data:
                return data['latent']
        original = run([global_entry, *entries])
        swapped = run([global_entry, dict(entries[0],region=entries[1]['region']),
                        dict(entries[1],region=entries[0]['region'])])
        self.assertGreater(np.max(np.abs(original-swapped)), .01)
        np.testing.assert_allclose(original, swapped[:,:,:,::-1], atol=2e-5)
        self.assertGreater(np.max(np.abs(original-run(entries))), .01)

    @unittest.skipIf(RELEASE_030, "Two-character demo belongs to the development examples")
    def test_two_character_workflow(self):
        f = ROOT/'resources/workflows/moss_image/SDMLX_MOSS_Regional_2_Characters.json'
        graph=json.loads(f.read_text())
        nodes={n['id']:n for n in graph['nodes']}
        for key,source,output,dest,slot,kind in graph['links']:
            self.assertIn(key, nodes[source]['outputs'][output]['links'])
            self.assertEqual(nodes[dest]['inputs'][slot]['link'],key)
        for i in (29,30):
            self.assertEqual(nodes[i]['type'], NODE)
            self.assertEqual(nodes[i]['widgets_values'][0],i-28)
            self.assertIn(nodes[i]['inputs'][1]['link'],nodes[25]['outputs'][2]['links'])

    def test_regional_node(self):
        node = NODE_CLASS_MAPPINGS[NODE]()
        self.assertIn('lora_name',node.INPUT_TYPES()['required'])
        self.assertEqual(node.apply({'loras':[]}, BOXES, 1, '', 1., .1, 0.), ({'loras':[]},))
        # Normal loader entry point with a real admitted (one-target) adapter.
        name='diffusion_model.layers.0.proj.q'
        entry=self.entry('normal',1,{name+'.lora_down.weight':mx.ones((1,3072)),
                                      name+'.lora_up.weight':mx.ones((3072,1))})
        base={'loras':[]}
        with mock.patch(PACKAGE+'.moss_nodes.verify'), mock.patch(PACKAGE+'.nodes.resolve_lora_path_or_raise',return_value=entry['path']):
            (result,)=node.apply(base,BOXES,2,'normal',.8,.1,0.)
        self.assertEqual(base,{'loras':[]})
        self.assertEqual(result['loras'][0]['region']['bbox'],BOXES[1]['bbox'])
