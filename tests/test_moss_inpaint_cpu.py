"""Small CPU contracts for the MOSS SFT and registered-reference workflows."""
import unittest
from types import SimpleNamespace
import numpy as np
import torch
import mlx.core as mx
from mlx.utils import tree_flatten
from ..moss_native import comfy_inputs, model, sampling, vae
from ..moss_native.contract import Config
from ..moss_native.anypaint import helpers


class InpaintCPU(unittest.TestCase):
    def setUp(self):
        mx.set_default_device(mx.cpu)
        mx.random.seed(17)
        self.rng = np.random.default_rng(1024)

    def test_small_encoder_matches_comfy_flux2_posterior_and_bn(self):
        from comfy.ldm.models.autoencoder import AutoencoderKL
        from comfy.diffusers_convert import convert_vae_state_dict
        enc = vae.SmallEncoder(widths=(32,)*4, channels=2, groups=32, layers=1)
        enc.bn['running_mean'] = mx.array(self.rng.normal(0, .2, 8), dtype=mx.float32)
        enc.bn['running_var'] = mx.array(self.rng.uniform(.5, 2, 8), dtype=mx.float32)
        config = dict(ch=32, out_ch=3, ch_mult=(1,)*4, num_res_blocks=1,
                      attn_resolutions=[], dropout=0., in_channels=3, resolution=32,
                      z_channels=2, double_z=True, batch_norm_latent=True)
        ref = AutoencoderKL(ddconfig=config, embed_dim=2).eval()
        state = {}
        for name, value in tree_flatten(enc.parameters()):
            a = np.array(value)
            if a.ndim == 4:
                a = a.transpose(0, 3, 1, 2)
            state[name] = torch.from_numpy(a.copy())
        missing, extra = ref.load_state_dict(convert_vae_state_dict(state), strict=False)
        self.assertFalse(extra)
        self.assertTrue(all(k.startswith(('decoder.', 'post_quant_conv.')) for k in missing), missing)
        pixels = self.rng.random((1, 32, 48, 3), dtype=np.float32)
        with torch.inference_mode():
            expected = ref.encode(torch.from_numpy(pixels).movedim(-1, 1) * 2 - 1)
        actual = np.array(enc(mx.array(pixels)))
        self.assertEqual(actual.shape, (1, 8, 2, 3))
        np.testing.assert_allclose(actual, expected.numpy(), atol=8e-6, rtol=2e-5)

    def test_masked_solvers_against_native_comfy(self):
        from comfy.samplers import KSamplerX0Inpaint
        from comfy.k_diffusion import sampling as kdiff
        from comfy.model_sampling import CONST
        from comfy_extras.nodes_differential_diffusion import DifferentialDiffusion
        from comfy.model_sampling import ModelSamplingDiscreteFlow
        class Flow(ModelSamplingDiscreteFlow, CONST):
            pass
        flow = Flow(SimpleNamespace(sampling_settings={'shift': 5., 'multiplier': 1.}))
        class Oracle:
            model_patcher = SimpleNamespace(get_model_object=lambda name: flow)
            inner_model = SimpleNamespace(model_sampling=flow,
                scale_latent_inpaint=lambda **kw: flow.noise_scaling(kw['sigma'], kw['noise'], kw['latent_image']))
            def __call__(self, x, sigma, **kwargs):
                return x - sigma * (.15 * x + .25)
        values = self.rng.normal(size=(1, 2, 2, 3)).astype(np.float32)
        source = torch.tensor(values)
        noise = torch.tensor(values[..., ::-1].copy())
        mask = torch.tensor([[[[0., .4, 1.], [1., .7, 0.]]]])
        for solver in ('euler', 'heun', 'er_sde'):
            for strength in (None, .4, 1.):
                with self.subTest(solver=solver, strength=strength):
                    sig = torch.tensor([1. if solver == 'er_sde' else .8, .55, .2, 0.])
                    curve = sig.numpy()
                    torch_options, mlx_options = {}, {}
                    if solver == 'er_sde':
                        from ..native_samplers.host import prepare_plan
                        plan = prepare_plan(solver, curve, flow, device='cpu')
                        curve = plan['sigmas']
                        draws = self.rng.normal(size=(2, *noise.shape)).astype(np.float32)
                        it = iter(draws)
                        torch_options['noise_sampler'] = lambda *args: torch.from_numpy(next(it))
                        mlx_options.update(er_sde_coefficients=plan['coefficients'], er_sde_noise=draws)
                    native = KSamplerX0Inpaint(Oracle(), sig)
                    native.noise, native.latent_image = noise, source
                    opts = {}
                    thresholds = None
                    if strength is not None:
                        opts['denoise_mask_function'] = lambda *a, **kw: DifferentialDiffusion.forward(*a, **kw, strength=strength)
                        from unittest.mock import patch
                        import comfy.supported_models
                        with patch.object(comfy.supported_models, 'MOSSImage', SimpleNamespace(
                                sampling_settings={'shift':5., 'multiplier':1.}), create=True):
                            thresholds = comfy_inputs.differential_thresholds(curve, sig[0].item())
                    start = flow.noise_scaling(sig[:1], noise, source)
                    expected = getattr(kdiff, 'sample_'+solver)(native, start, sig,
                        extra_args={'denoise_mask': mask, 'model_options': opts}, disable=True, **torch_options)
                    actual = sampling.sample(lambda x,*a,**kw: .15*x+.25, mx.array(noise.numpy()),
                        (0, None), None, sampling.Recipe(cfg=1), curve=curve,
                        sampler_name=solver, execution_contract=comfy_inputs.EXECUTION_CONTRACT,
                        timestep_features=np.zeros((3,1,256), np.float32), positive_rotary=True,
                        source=mx.array(source.numpy()), initial_sigma=sig[0].item(), noise_mask=mx.array(mask.numpy()),
                        mask_thresholds=None if thresholds is None else mx.array(thresholds),
                        mask_strength=strength, **mlx_options)
                    np.testing.assert_allclose(np.array(actual), expected.numpy(), atol=1e-6)

    def test_registered_kv_matches_dense_attention_and_changes_generation(self):
        c = Config(dim=32, num_heads=2, num_layers=2, text_dim=16, freq_dim=16, ffn_dim=32, latent_channels=8)
        net = model.Transformer(c)
        ref = mx.array(self.rng.normal(size=(1,8,2,3)), dtype=mx.float32)
        rope = model.rotary(2,3,1,16)[:, :6]
        cache = net.reference_keys_values(ref, rope)
        self.assertEqual(len(cache), 2)
        q,k,v = [mx.array(self.rng.normal(size=(1,4,32)),dtype=mx.float32) for _ in range(3)]
        identity = mx.concatenate([mx.zeros((1,4,8)), mx.ones((1,4,8))], axis=-1)
        actual = model.attention(q,k,v,identity,2,reference=cache[0])
        def heads(x):
            return torch.from_numpy(np.array(x)).reshape(1,4,2,16).transpose(1,2)
        keys, values = [torch.tensor(np.array(a)) for a in cache[0]]
        expected = torch.nn.functional.scaled_dot_product_attention(heads(q),
            torch.cat([heads(k),keys],2), torch.cat([heads(v),values],2)).transpose(1,2).reshape(1,4,32)
        np.testing.assert_allclose(np.array(actual),expected.numpy(),atol=6e-7)
        text = mx.ones((1,2,16))
        def run(kv):
            return np.array(net(ref, [500.], text, reference_kv=kv))
        predicted = run(cache)
        np.testing.assert_array_equal(predicted,run(net.reference_keys_values(ref,rope)))
        self.assertGreater(np.max(np.abs(predicted-run(None))), 1e-6)
        self.assertGreater(np.max(np.abs(predicted-run(net.reference_keys_values(-ref,rope)))), 1e-6)

    def test_anypaint_canvas_and_mask_alignment(self):
        image = torch.zeros(1,32,48,3)
        mask = torch.zeros(1,32,48)
        mask[:,0:16,16:32] = 1
        ref, known, generated, keep, w, h = helpers.prepare_canvas(image, mask, left=16, top=0,
            right=0,bottom=0,reference_max_edge=384,seam_px=0)
        self.assertEqual((w,h),(64,32))
        self.assertEqual(ref.shape, known.shape)
        self.assertTrue(torch.all(generated[:,:,0:16] == 1))
        tokens = helpers.token_aligned_noise_mask(keep,2,4)
        torch.testing.assert_close(tokens,torch.tensor([[[[1.,0.,1.,0.],[1.,0.,0.,0.]]]]))

    def test_public_detailer_preserves_masked_geometry_and_forwards_settings(self):
        from unittest.mock import patch
        from .. import nodes, moss_nodes, moss_assets
        image = torch.rand((2, 79, 103, 3))
        mask = torch.zeros((2, 79, 103))
        mask[0, 3:16, 4:19] = 1
        mask[1, 25:39, 31:47] = 1
        family = {'type':'moss-image','model_family':'moss-image'}
        def encode(vae_handle, pixels, encode=False):
            self.assertTrue(encode)
            batch,h,w,_ = pixels.shape
            self.assertEqual((w % 16,h % 16), (0,0))
            return {'samples':torch.zeros(batch,128,h//16,w//16)}
        def sample(model, vae_handle, pos, neg, latent, seed, steps, cfg, solver, schedule,
                   denoise, force_no_cfg, **options):
            self.assertEqual((seed, steps, solver, schedule, denoise), (42,25,'er_sde','simple',.7))
            self.assertEqual(model['differential_mask_strength'], .8)
            b,_,h,w = latent['noise_mask'].shape
            self.assertEqual((h,w), tuple(16*k for k in latent['samples'].shape[-2:]))
            return torch.ones(b,h,w,3), latent
        def detail(mask, denoise):
            return nodes.SDMLX_InpaintDetailer().detail(family,family,family,family,
                image,mask,2.,80.,True,132.,'bilinear',3,.8,0,denoise,42,25,2.5,
                'er_sde','simple',False,'None',1.,'off',2.,False)[0]
        with patch.object(moss_assets,'resolve_vae',return_value='test'), patch.object(moss_nodes,'vae_execute',side_effect=encode) as encoder, \
             patch.object(moss_nodes,'sample',side_effect=sample):
            result = detail(mask,.7)
            self.assertEqual(result.shape,image.shape)
            self.assertTrue(torch.equal(result[mask==0],image[mask==0]))
            self.assertTrue(torch.all(result[mask==1]>.9999))
            self.assertTrue(torch.equal(detail(mask,0.),image))
            self.assertTrue(torch.equal(detail(torch.zeros_like(mask),.7),image))
            self.assertEqual(encoder.call_count,1)
