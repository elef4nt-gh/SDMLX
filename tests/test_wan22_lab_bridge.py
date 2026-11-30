import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from .. import nodes


class WanLabBridgeTests(unittest.TestCase):
    def test_single_multi_clip_passthrough_and_roles(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'fixture.safetensors'; path.touch()
            model = {'model_family':'wan22-lab','wan_handle_version':1,
                     'root':directory,'role':'high','loras':[]}
            clip = object()
            with patch.object(nodes,'resolve_lora_path_or_raise',return_value=str(path)):
                single, returned = nodes.SDMLX_LoraLoader().load_lora(model,'fixture',-.5,mlx_clip=clip)
                self.assertIs(returned,clip)
                self.assertEqual(single['loras'][0]['role'],'high')
                self.assertEqual(single['loras'][0]['strength'],-.5)
                multi, returned = nodes.SDMLX_MultiLoraLoader().load_loras(
                    single,mlx_clip=clip,slot_count=4,lora_1='first',strength_1=.75,
                    lora_2='disabled',enabled_2=False,lora_3='zero',strength_3=0,
                    lora_4=nodes.MULTI_LORA_NONE)
                self.assertEqual([i['strength'] for i in multi['loras']],[-.5,.75])
                self.assertIs(returned,clip)
                self.assertEqual(model['loras'],[])
                self.assertIs(nodes.SDMLX_LoraLoader().load_lora(model,'fixture',enabled=False)[0],model)
                with self.assertRaisesRegex(ValueError,'Scheduler'):
                    nodes.SDMLX_LoraLoader().load_lora(model,'fixture',lora_scheduler={})

    def test_no_suite_sampler_promotion_or_conflicting_family(self):
        model={'model_family':'wan22-lab'}
        self.assertEqual(nodes.sdmlx_runtime_family(model),'wan22-lab')
        with self.assertRaises(RuntimeError):
            nodes.require_sdmlx_family(model,{'sdxl','qwen','krea2'},'Suite sampler')
        with self.assertRaises(RuntimeError):
            nodes.sdmlx_runtime_family({**model,'type':'qwen'})
