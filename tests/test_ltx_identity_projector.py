"""Small source-referenced ArcFace gates. No video/recognition models loaded."""
import ast
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import mlx.core as mx
import numpy as np
import torch
from safetensors.torch import save_file

from .. import ltx2_identity_projector as projector
from .. import ltx2_identity as identity
from .. import ltx2_identity_session as sessions
from ..ltx2_runtime_bootstrap import activate_vendored_ltx2_runtime

ROOT = Path(__file__).resolve().parents[2]
VENDOR = Path(projector.__file__).parent / "_vendor/ltx2_mlx"


def load_functions(path, names, namespace):
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


class ProjectorTests(unittest.TestCase):
    def test_mlp_matches_torch_two_and_three_layers(self):
        rng = np.random.default_rng(42)
        for depth in (2,3):
            dims = [512,11] + ([13] if depth == 3 else []) + [24]
            weights = {}
            for j, (a,b) in enumerate(zip(dims,dims[1:])):
                weights[f"proj.{j*2}.weight"] = torch.from_numpy(rng.normal(0,.05,(b,a)).astype(np.float32))
                weights[f"proj.{j*2}.bias"] = torch.from_numpy(rng.normal(0,.1,b).astype(np.float32))
            weights.update({"norm.weight": torch.linspace(.7,1.3,6), "norm.bias": torch.linspace(-.1,.1,6)})
            with tempfile.TemporaryDirectory() as temp:
                path=Path(temp)/"projector.safetensors";save_file(weights,str(path))
                schema=projector.projector_schema(path)
                emb=torch.from_numpy(rng.normal(0,.1,(2,512)).astype(np.float32));emb[1]=0
                expected=emb
                for j in range(depth):
                    expected=torch.nn.functional.linear(expected,weights[f"proj.{j*2}.weight"],weights[f"proj.{j*2}.bias"])
                    if j<depth-1:expected=torch.nn.functional.gelu(expected)
                expected=torch.nn.functional.layer_norm(expected.reshape(2,4,6),(6,),weights["norm.weight"],weights["norm.bias"],1e-5)
                # Production evaluates face and zero-embedding separately.
                # Batching both on M5 selects reduced-precision GEMM, unlike
                # the single-face GEMV path; do not change global TF32 policy.
                actual=mx.concatenate([projector.project(mx.load(str(path)),schema,mx.array(e[None].numpy())) for e in emb])
                np.testing.assert_allclose(np.array(actual),expected.numpy(),atol=2e-6,rtol=2e-5)
                self.assertGreater(float(np.max(np.abs(np.array(actual)[1]))),.01)
                with self.assertRaisesRegex(ValueError,"one 512D"):
                    projector.project(mx.load(str(path)),schema,mx.array(emb.numpy()))
                wrong=Path(temp)/"lora.safetensors";save_file({"lora_A.weight":torch.zeros(2,512)},str(wrong))
                with self.assertRaisesRegex(ValueError,"Not a BFS"):projector.projector_schema(wrong)

    def test_preconnector_tokens_and_registers_match_comfy_sequence(self):
        import math
        namespace=load_functions(VENDOR/"ltx_core_mlx/text_encoders/gemma/feature_extractor.py",
                                 {"append_identity_tokens"},{"mx":mx,"math":math})
        append=namespace["append_identity_tokens"]
        fill=load_functions(VENDOR/"ltx_core_mlx/text_encoders/gemma/embeddings_connector.py",
                            {"_replace_padding_with_registers"},{"mx":mx})["_replace_padding_with_registers"]
        # Covers normal prompts and the overflow boundary beyond 1024 tokens.
        for count in (0,7,1023,1024):
            for dim in (3,6,8):  # BFS pad/truncate to video4+audio2
                v=mx.arange(1024*4,dtype=mx.float32).reshape(1,1024,4)
                a=mx.arange(1024*2,dtype=mx.float32).reshape(1,1024,2)
                mask=(mx.arange(1024)[None]>=1024-count)
                tokens=mx.arange(4*dim,dtype=mx.float32).reshape(1,4,dim)/9
                vv,aa,mm=append(v,a,mask,tokens)
                registers=mx.arange(128*6,dtype=mx.float32).reshape(1,128,6)/7
                actual=fill(mx.concatenate((vv,aa),axis=-1),mm,registers)
                valid=np.concatenate((np.array(v)[:,1024-count:],np.array(a)[:,1024-count:]),axis=-1)
                tt=np.array(tokens)
                tt=np.pad(tt,((0,0),(0,0),(0,max(0,6-dim))))[:,:,:6]
                valid=np.concatenate((valid,tt),axis=1)
                length=math.ceil(max(1024,count+4)/128)*128
                rr=np.tile(np.array(registers),(1,length//128,1))
                expected=np.concatenate((valid,rr[:,count+4:]),axis=1)
                np.testing.assert_array_equal(np.array(actual),expected)
        with self.assertRaisesRegex(ValueError,"left-padded"):
            append(v,a,mx.array([[1,0]*512]),tokens)

    def test_none_disable_and_sheet_scope(self):
        with patch.object(projector,"recognition_assets",side_effect=AssertionError("no load")):
            self.assertIsNone(projector.describe("None",1.,"auto_adjust","portrait"))
            self.assertIsNone(projector.describe("missing",1.,"disable","portrait"))
            with self.assertRaisesRegex(ValueError,"Character Sheet"):
                projector.describe("selected",1.,"as_is","character sheet")
        pipeline=SimpleNamespace(_load_text_encoder=Mock(),_encode_text=Mock(return_value=(1,2)),
                                 _encode_text_with_negative=Mock(return_value=(1,2,3,4)))
        self.assertEqual(projector.encode_contexts(pipeline,"p","n",{},needs_negative=False),(1,2,None,None))
        self.assertEqual(projector.encode_contexts(pipeline,"p","n",{},needs_negative=True),(1,2,3,4))

    def test_projection_positive_strength_and_negative_zero_input(self):
        descriptor=dict(path="unused",schema={},strength=2.5,recognition_assets=[])
        recipe=dict(projector=descriptor,arcface_reference="original")
        with patch.object(projector,"verify_descriptor"), patch.object(projector,"face_embedding",return_value=np.ones(512,dtype=np.float32)), \
             patch.object(mx,"load",return_value={}), patch.object(projector,"project",side_effect=lambda w,s,e: e[:,:2,None]+3):
            pos,neg=projector.prepare_tokens(recipe)
        np.testing.assert_array_equal(np.array(pos),np.full((1,2,1),10.))
        np.testing.assert_array_equal(np.array(neg),np.full((1,2,1),3.))

    def test_tokens_pass_before_connector_positive_and_negative(self):
        pos=mx.ones((1,4,6));neg=mx.full((1,4,6),2.)
        encode=Mock(side_effect=[(mx.ones((1,8,4)),mx.ones((1,8,2))),
                                 (mx.zeros((1,8,4)),mx.zeros((1,8,2)))])
        pipeline=SimpleNamespace(_load_text_encoder=Mock(),prompt_encoder=SimpleNamespace(encode=encode))
        with patch.object(projector,"prepare_tokens",return_value=(pos,neg)):
            projector.encode_contexts(pipeline,"positive","negative",{},needs_negative=True)
        self.assertIs(encode.call_args_list[0].kwargs["extra_tokens"],pos)
        self.assertIs(encode.call_args_list[1].kwargs["extra_tokens"],neg)

    def test_node_new_widgets_append_and_original_image_preserved(self):
        model=dict(model_family="ltx2",pipeline_contract="dev_cfg",model_dir="fixture")
        text=dict(model_family="ltx2",text="ref_t2v: portrait")
        latent=dict(model_family="ltx2",frames=9,width=64,height=128,frame_rate=24.)
        image=torch.ones(1,96,128,3)
        with patch.object(projector,"describe",return_value={"fixture":True}):
            result=identity.SDMLXLTX2BestFaceIDReferenceLab().configure(model,text,text,latent,model,image,
                       identity.CONDITIONING_ONLY,"unused",42,identity_projector="projector")
        recipe=result[3]["best_faceid"]
        self.assertEqual(recipe["arcface_reference"].shape,image.shape)
        image.zero_();self.assertEqual(recipe["arcface_reference"].min(),1)
        with patch("folder_paths.get_filename_list",return_value=[]):
            keys=list(identity.SDMLXLTX2BestFaceIDReferenceLab.INPUT_TYPES()["optional"])
        self.assertEqual(keys,["spatial_upscaler","identity_projector","id_strength","arcface_mode","reference_image_2"])

    def test_session_tracks_projector_options_original_image_and_assets(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/"model").mkdir();(root/"gemma").mkdir()
            files=[root/k for k in ("projector","detector","recognizer","model/dit")]
            for p in files:p.write_bytes(b"fixture")
            descriptor=dict(path=str(files[0]),identity=identity.identity(files[0]),strength=1.,mode="as_is",
                            recognition_assets=[dict(path=str(p),identity=identity.identity(p)) for p in files[1:3]])
            recipe=dict(profile=identity.CONDITIONING_ONLY,reference=torch.ones(1,8,8,3),projector=descriptor,
                        arcface_reference=torch.ones(1,16,16,3))
            model=dict(model_dir=str(root/"model"),transformer=str(files[3]))
            def key():return sessions.session_key(model,str(root/"gemma"),recipe,"p","n",64,128,24.)
            original=key();self.assertEqual(original,key())
            # Same key mechanism protects the explicit MSR+FaceID hybrid;
            # removing the projector must return exactly to the no-ARC key.
            hybrid=recipe|dict(profile='MSR + FaceID single person (experimental)',
                               faceid_reference=recipe['arcface_reference'])
            def hybrid_key(r):return sessions.session_key(model,str(root/'gemma'),r,'p','n',64,128,24.)
            on=hybrid_key(hybrid)
            off={k:v for k,v in hybrid.items() if k not in ('projector','arcface_reference')}
            self.assertNotEqual(on,hybrid_key(off))
            self.assertEqual(hybrid_key(off),hybrid_key(off.copy()))
            self.assertNotEqual(on,hybrid_key(hybrid|dict(projector=descriptor|dict(strength=2.))))
            for field,value in (("strength",2.),("mode","auto_adjust")):
                old=descriptor[field];descriptor[field]=value;self.assertNotEqual(original,key());descriptor[field]=old
            recipe["arcface_reference"].zero_();self.assertNotEqual(original,key())
            for i in range(3):
                before=key();files[i].write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError,"changed after"):key()
                entry=descriptor if i==0 else descriptor["recognition_assets"][i-1]
                entry["identity"]=identity.identity(files[i]);self.assertNotEqual(before,key())

    @unittest.skipUnless(importlib.util.find_spec("mlx_arsenal"), "native Gemma dependency")
    def test_materialization_only_uses_metal_memory_size(self):
        activate_vendored_ltx2_runtime()
        from ltx_core_mlx.text_encoders.gemma.feature_extractor import _materialize
        for device, gib, expected in ((mx.cpu, None, False), (mx.gpu, 16, True),
                                      (mx.gpu, 48, True), (mx.gpu, 64, False)):
            with self.subTest(device=device, gib=gib), patch.object(mx, "default_device", return_value=device), \
                    patch.object(mx, "device_info", return_value={"memory_size": gib * 1024**3} if gib else {}) as info, \
                    patch.object(mx, "eval") as evaluate:
                _materialize("first", "second")
                self.assertEqual(info.called, device == mx.gpu)
                if expected:
                    evaluate.assert_called_once_with("first", "second")
                else:
                    evaluate.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("mlx_arsenal"), "native dependency available on M5")
    def test_feature_extractor_none_exact_and_optional_changes_context(self):
        activate_vendored_ltx2_runtime()
        from ltx_core_mlx.text_encoders.gemma.feature_extractor import GemmaFeaturesExtractorV2
        tiny=GemmaFeaturesExtractorV2(caption_channels=4,num_gemma_layers=2,video_dim=4,audio_dim=2,
                num_heads=1,video_head_dim=4,audio_head_dim=2,num_connector_layers=1,num_registers=128)
        hidden=[mx.ones((1,1024,4))*.2,mx.ones((1,1024,4))*.3]
        mask=mx.arange(1024)[None]>=1017
        before=tiny(hidden,mask)
        same=tiny(hidden,mask,extra_tokens=None)
        for x,y in zip(before,same):np.testing.assert_array_equal(np.array(x),np.array(y))
        after=tiny(hidden,mask,extra_tokens=mx.ones((1,4,4)))
        self.assertEqual(after[0].shape,before[0].shape)
        self.assertFalse(np.array_equal(np.array(before[0]),np.array(after[0])))
