"""Weight-free Comfy preparation and MLX generation boundary checks."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import torch

from .. import gemma3_prompt as gemma
from ..qwen21_prompt import SDMLXTextGenerateQwen21
from ..qwen21_prompt_worker import reference_sampler

SOURCE = Path(__file__).resolve().parents[2] / "ltx2_lab/external_refs/mlx-vlm-0.7.4"


class GemmaPromptTests(unittest.TestCase):
    def test_comfy_tokens_and_image_pixels(self):
        from comfy.text_encoders.lt import Gemma3_12BTokenizer
        from comfy.clip_model import clip_preprocess
        reference = Gemma3_12BTokenizer(tokenizer_data={"spiece_model": (SOURCE/"tokenizer.model").read_bytes()})
        for count in (0, 1, 2):
            image = torch.linspace(0, 1, max(1,count)*47*83*4).reshape(max(1,count),47,83,4) if count else None
            for raw in (False, True):
                prompt = "A person walks." if not raw else "<start_of_turn>user\n<image_soft_token>Describe.<end_of_turn>\n<start_of_turn>model\n"
                tokenizer, ids, spans, pixels = gemma.prepare_inputs(SOURCE, prompt, image)
                tokens = reference.tokenize_with_weights(prompt, image=image, skip_template=False, min_length=1)[0]
                expected, position = [], None
                for token, weight in tokens:
                    if isinstance(token, dict):
                        position = len(expected)
                        expected.extend([0]*(256*count))
                        np.testing.assert_array_equal(pixels, clip_preprocess(token['data'], size=896,
                            mean=[.5]*3,std=[.5]*3,crop=True).numpy())
                    else:
                        expected.append(token)
                self.assertEqual(ids, expected)
                self.assertEqual(spans, [] if not count else [[position, 256*count]])
                self.assertEqual(len(ids), 1024 + (256*count-1 if count else 0))
                self.assertEqual(tokenizer.decode([106]), reference.decode([106]))

    def test_raw_template_and_system_prompt_authority(self):
        raw = '<start_of_turn>user\nraw<end_of_turn>\n<start_of_turn>model\n'
        for template in (False, True):
            self.assertEqual(gemma.prepare_inputs(SOURCE,raw,use_default_template=template)[1],
                             gemma.prepare_inputs(SOURCE,raw,use_default_template=template,system_prompt='ignored {x}')[1])
        off = gemma.prepare_inputs(SOURCE,'Describe.',use_default_template=False)[1]
        self.assertEqual(off,gemma.prepare_inputs(SOURCE,'Describe.',use_default_template=False,system_prompt='ignored')[1])
        self.assertNotEqual(off,gemma.prepare_inputs(SOURCE,'Describe.',system_prompt='Custom {literal}')[1])

    def test_embeddings_match_comfy_scaled_text_and_unscaled_image(self):
        from comfy.sd1_clip import SDClipModel
        weights=np.arange(32,dtype=np.float32).reshape(8,4)/31
        features=np.array([[[.1,.2,.3,.4],[.5,.6,.7,.8]]],np.float32)
        fake=SimpleNamespace(special_tokens={'pad':0},transformer=SimpleNamespace(
            get_input_embeddings=lambda:lambda ids,**kw:torch.tensor(weights)[ids]*2.,
            preprocess_embed=lambda value,**kw:(torch.tensor(features),None)))
        expected=SDClipModel.process_tokens(fake,[[2,{'type':'image','data':None},3]],'cpu')[0]
        lang=SimpleNamespace(model=SimpleNamespace(embed_tokens=lambda ids:mx.array(weights)[ids]))
        actual=gemma.merge_embeddings(lang,mx.array([[2,0,0,3]]),[[1,2]],mx.array(features))
        np.testing.assert_array_equal(np.asarray(actual.astype(mx.float32)),expected.to(torch.bfloat16).float().numpy())

    def test_penalties_match_full_history_and_greedy(self):
        values=np.array([[2.,-2.,1.,-1.]],np.float32)
        options={'sampling_mode':'on','repetition_penalty':1.05,'presence_penalty':.2}
        history=[0,1,0]
        actual=gemma.penalize(mx.array(values),history,options)
        expected=values.copy();expected[0,0]=2/1.05-.2;expected[0,1]=-2*1.05-.2
        np.testing.assert_allclose(np.asarray(actual),expected,rtol=1e-6)
        np.testing.assert_array_equal(np.asarray(gemma.penalize(mx.array(values),history,dict(options,sampling_mode='off'))),values)

    def test_generation_budget_stop_and_unmasked_causal_entry(self):
        for budget, desired in ((8,[1,106]),(1,[1])):
            seen=[]
            class Language:
                model=SimpleNamespace(scale_inputs_embeds=True,embed_tokens=lambda ids:mx.ones((*ids.shape,4)))
                def make_cache(self): return ['request-local']
                def __call__(self,**kw):
                    seen.append(kw)
                    logits=mx.full((1,1,110),-10.)
                    logits[:,:,1 if len(seen)==1 else 106]=10.
                    return SimpleNamespace(logits=logits)
            lang=Language()
            model=SimpleNamespace(language_model=lang)
            opts={'sampling_mode':'off'}
            tokens=gemma.generate_tokens(model,[0,2,3],[],None,opts,budget,reference_sampler(opts))
            self.assertEqual(tokens,desired)
            self.assertFalse(lang.model.scale_inputs_embeds)
            self.assertTrue(all(item['mask'] is None for item in seen))
            self.assertTrue(all(item['inputs_embeds'].dtype==mx.bfloat16 for item in seen))
            self.assertEqual(seen[0]['inputs'].tolist(),[[0,2,3]])  # preserve Comfy pad behavior

    def test_existing_node_dispatch_and_no_new_schema(self):
        with patch.object(gemma,'execute',return_value=('description','')) as run:
            SDMLXTextGenerateQwen21.execute({'type':'ltx2'},'p',10,{'sampling_mode':'off'})
            run.assert_called_once()
        with self.assertRaisesRegex(ValueError,'audio/video'):
            SDMLXTextGenerateQwen21.execute({'type':'ltx2'},'p',10,{},video=object())
        with self.assertRaisesRegex(ValueError,'Gemma4'):
            gemma.execute({'type':'ltx2','model_version':'2.5'},'p',10,{},None,True,'')
        self.assertEqual(SDMLXTextGenerateQwen21.define_schema().node_id,'SDMLXTextGenerateQwen21')


if __name__=='__main__': unittest.main()
