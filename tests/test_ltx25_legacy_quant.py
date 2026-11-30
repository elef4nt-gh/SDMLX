"""Comfy global descriptor normalization; same tensors, decoder and affine Q8."""
import json
from pathlib import Path
import tempfile
import unittest
import mlx.core as mx
import numpy as np
import torch
from safetensors.torch import save_file
from ..ltx25_source import CommunitySource
from ..ltx25_quant import decode
from . import test_ltx25_source as fixtures


class LegacyQuantTests(unittest.TestCase):
    def fixture(self,fmt='asym_w4a8_int8'):
        helper=fixtures.LTX25CommunitySourceTests();helper.setUp();self.addCleanup(helper.temp.cleanup)
        inline,data=helper.source(fmt)
        name=helper.prefix.removeprefix('model.diffusion_model.').removesuffix('.')
        conf=json.loads(bytes(data['comfy_quant'].tolist()))
        if fmt=='asym_w4a8_int8':
            conf.update(symmetric=True,scale_dtype='fp8_e4m3fn',codebook=True,
                        stochastic_rounding=True,stochastic_rounding_seed=42)
        weights={name+'.'+k:v for k,v in data.items() if k!='comfy_quant'}
        metadata=dict(model_version='2.5.0',config='{"transformer":{"ff_bias":false}}',
            _quantization_metadata=json.dumps(dict(format_version='1.0',layers={name:conf})))
        path=helper.root/'legacy.safetensors';save_file(weights,str(path),metadata=metadata)
        return inline,CommunitySource(path),weights,metadata

    def test_actual_comfy_normalizes_descriptors_without_touching_stored_weights(self):
        from comfy.utils import convert_old_quants
        _,legacy,weights,metadata=self.fixture()
        canonical,_=convert_old_quants(dict(weights),metadata=metadata)
        expected=json.loads(metadata['_quantization_metadata'])['layers']
        for key,config in expected.items():
            self.assertEqual(json.loads(bytes(canonical[key+'.comfy_quant'].tolist())),config)
        for key,value in weights.items():self.assertIs(canonical[key],value)
        self.assertEqual(legacy.formats,{'asym_w4a8_int8':1})

    def test_global_and_inline_learned_mapping_decode_and_q8_bytes_are_identical(self):
        for fmt in ('asym_w4a8_int8','int8_tensorwise'):
            with self.subTest(fmt=fmt):
                inline,legacy,_,_=self.fixture(fmt)
                self.assertEqual(inline.plan.keys(),legacy.plan.keys())
                self.assertEqual(inline.formats,legacy.formats)
                for key in inline.plan:
                    a,b=inline.plan[key],legacy.plan[key]
                    self.assertEqual(a['shape'],b['shape']);self.assertEqual(a['layer']['config'],b['layer']['config'])
                    x,y=decode(a),decode(b);mx.eval(x,y)
                    self.assertEqual(np.asarray(x.view(mx.uint8)).tobytes(),np.asarray(y.view(mx.uint8)).tobytes())
                    for u,v in zip(mx.quantize(x,group_size=64,bits=8),mx.quantize(y,group_size=64,bits=8)):
                        self.assertEqual(np.asarray(u.view(mx.uint8)).tobytes(),np.asarray(v.view(mx.uint8)).tobytes())

    def test_malformed_duplicate_unknown_and_contradictory_legacy_metadata_fail(self):
        _,legacy,weights,metadata=self.fixture();path=legacy.path
        raw=json.loads(metadata['_quantization_metadata']);name=next(iter(raw['layers']))
        bad=[]
        for field,value in [('private_algorithm',True),('codebook',False),('symmetric',False),
                            ('stochastic_rounding_seed',True),('scale_dtype','unknown')]:
            item=json.loads(json.dumps(raw));item['layers'][name][field]=value;bad.append(item)
        bad.extend([{'format_version':'2.0','layers':raw['layers']},{'format_version':'1.0','layers':{}},
                    {'format_version':'1.0','layers':{'missing':raw['layers'][name]}}])
        for item in bad:
            save_file(weights,str(path),metadata=metadata|{'_quantization_metadata':json.dumps(item)})
            with self.assertRaises(ValueError):CommunitySource(path)
        duplicate=dict(weights);duplicate[name+'.comfy_quant']=torch.tensor(list(json.dumps(raw['layers'][name]).encode()),dtype=torch.uint8)
        save_file(duplicate,str(path),metadata=metadata)
        with self.assertRaisesRegex(ValueError,'Duplicate'):CommunitySource(path)
        save_file(weights,str(path),metadata={k:v for k,v in metadata.items() if k!='_quantization_metadata'})
        with self.assertRaisesRegex(ValueError,'prefix'):CommunitySource(path)

    def test_full_donor_coverage_is_still_required_for_legacy(self):
        _,source,_,_=self.fixture()
        root=source.path.parent
        (root/'embedded_config.json').write_text('{"transformer":{"ff_bias":false}}')
        save_file({'transformer.transformer_blocks.0.attn1.to_q.weight':torch.ones(4,256)},str(root/'transformer-distilled.safetensors'))
        save_file({'connector.missing.weight':torch.ones(4,256)},str(root/'connector.safetensors'))
        with self.assertRaisesRegex(ValueError,'missing=.*connector'):source.validate_against(root)
