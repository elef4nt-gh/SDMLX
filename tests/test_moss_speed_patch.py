"""CPU-only speed patch routing, curve, and actual solver steps."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import torch

from .release_scope import MOSS_SCHEDULER
from .. import moss_nodes, nodes
from ..moss_native import backend, comfy_inputs, sampling
from ..moss_speed_patch import COMFY_FILE, LABEL, PLAIN_FILE, apply_speed_patch

mx.set_default_device(mx.cpu)


class MossSpeedPatchTest(unittest.TestCase):
    def setUp(self):
        import folder_paths
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        tmp = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.name = 'nested/' + COMFY_FILE
        self.files = [PLAIN_FILE, self.name]
        self.stack.enter_context(patch.object(folder_paths, 'get_filename_list', return_value=self.files))
        self.stack.enter_context(patch.object(nodes, 'resolve_lora_path_or_raise', side_effect=lambda name:str(tmp/Path(name).name)))
        self.stack.enter_context(patch.object(moss_nodes, 'verify'))
        key = 'diffusion_model.layers.0.proj.q'
        mx.save_safetensors(str(tmp/COMFY_FILE), {key+'.alpha':mx.array(71.68),
            key+'.lora_down.weight':mx.ones((64,3072)),key+'.lora_up.weight':mx.ones((3072,64))})
        self.model = {'path':'fixture', 'loras':[]}

    def test_file_choice_strength_and_order(self):
        before = {'path':'character-before'}
        after = {'path':'style-after'}
        regional = {'path':COMFY_FILE, 'region':{'number':1}}
        stack = [before, {'path':PLAIN_FILE}, after, {'path':COMFY_FILE}, regional]
        model = {**self.model, 'loras':stack}
        result = apply_speed_patch(model, LABEL, .65)['loras']
        self.assertEqual([result[0], *result[2:]], [before,after,regional])
        self.assertEqual((result[1]['name'], result[1]['strength_model']), (self.name,.65))
        self.assertEqual(len(stack),5)
        self.assertEqual(apply_speed_patch(model,LABEL,0)['loras'], [before,after,regional])
        self.assertIs(apply_speed_patch(model,'None',1),model)
        self.files.remove(self.name)
        with self.assertRaisesRegex(ValueError, COMFY_FILE):
            apply_speed_patch(model,LABEL,1)

    def test_sampler_to_solver(self):
        import comfy.model_management as mm
        import comfy.supported_models as supported
        if not hasattr(supported, 'MOSSImage'):
            fixture = Path(__file__).parent/'fixtures/moss_er_sde_native.json'
            settings = json.loads(fixture.read_text())['moss_sampling_settings']
            self.stack.enter_context(patch.object(supported, 'MOSSImage',
                SimpleNamespace(sampling_settings=settings), create=True))
        self.stack.enter_context(patch.object(mm,'unload_all_models'))
        self.stack.enter_context(patch.object(moss_nodes,'release_memory'))
        self.stack.enter_context(patch.object(moss_nodes,'resolve_vae'))
        self.stack.enter_context(patch.object(comfy_inputs,'model_precision',return_value='bf16'))
        context = (mx.ones((1,1,1)),np.ones((1,1),bool))
        self.stack.enter_context(patch.object(moss_nodes,'encode_conditions',
            side_effect=lambda cond,*args:[context for _ in cond]))
        self.stack.enter_context(patch.object(comfy_inputs,'derived_inputs',return_value=({},'float16')))
        self.stack.enter_context(patch.object(moss_nodes,'seeded_noise',
            side_effect=lambda shape,*args:mx.ones(shape)))
        canvas={'samples':torch.zeros(1,4,4,4)}
        for steps,cfg,scheduler,denoise in ((1,1,MOSS_SCHEDULER,1),(4,1,MOSS_SCHEDULER,1),(6,1,MOSS_SCHEDULER,1),
                                           (8,1,MOSS_SCHEDULER,1),(7,2,'simple',1),(3,1,MOSS_SCHEDULER,.5)):
            with self.subTest(steps=steps,cfg=cfg,scheduler=scheduler,denoise=denoise):
                calls=[]
                def predict(x,*args,**kwargs):
                    calls.append(1)
                    return x*.125
                def run(req,arrays,*args,**kwargs):
                    self.assertEqual((req['steps'],req['cfg']),(steps,cfg))
                    self.assertEqual(req['loras'][0]['strength_model'],.8)
                    self.assertEqual('negative' in arrays,cfg!=1)
                    expected = (np.array([1,.91,.717,.024,0],np.float32) if steps==4 else
                                comfy_inputs.sampling_curve(scheduler,int(steps/denoise))[-steps-1:])
                    np.testing.assert_array_equal(arrays['curve'],expected)
                    result=sampling.sample(predict,mx.array(arrays['noise']),context,context,
                        sampling.Recipe(steps=steps,cfg=cfg), curve=arrays['curve'],
                        execution_contract=comfy_inputs.EXECUTION_CONTRACT,
                        timestep_features=np.zeros((steps,1,256),np.float32),
                        positive_rotary=0,negative_rotary=0, sampler_name=req['sampler_name'],
                        source=mx.array(arrays['source']) if 'source' in arrays else None,
                        initial_sigma=float(arrays['initial_sigma']) if 'initial_sigma' in arrays else None)
                    return {'latent':np.array(result)}
                with patch.object(backend,'run',side_effect=run):
                    moss_nodes.sample(self.model,None,{},{},canvas,42,steps,cfg,'euler',scheduler,
                        denoise=denoise,speed_patch=LABEL,patch_strength=.8,decode=False)
                self.assertEqual(len(calls),steps*(1 if cfg==1 else 2))
