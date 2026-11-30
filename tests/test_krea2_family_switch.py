"""Krea 2 residency on family switch; tiny MLX arrays, no model weights."""
from types import SimpleNamespace
from unittest import mock
import contextlib
import io
import sys
import unittest

import mlx.core as mx

from .. import nodes, flux_nodes
from .. import krea2_nodes as suite
from ..krea2_native import loader


class Toy:
    def parameters(self):
        return {"weight": mx.ones((4, 4))}


SDXL_MODEL = {"weights": {}, "cache_key": "sdxl.safetensors"}
SDXL_VAE = {"type": "sdxl", "weights": {}, "cache_key": "sdxl_vae.safetensors"}
QWEN_MODEL = {"model_family": "qwen-image-edit"}
QWEN_VAE = {"type": "qwen-image-edit", "component": "vae"}
KREA_MODEL = {"type": "krea2", "model_family": "krea2", "component": "model"}
KREA_CLIP = {"type": "krea2", "model_family": "krea2", "component": "clip"}
KREA_VAE = {"type": "krea2", "model_family": "krea2", "component": "vae"}


class Krea2FamilySwitchTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(loader.clear_components)
        self.addCleanup(suite._CONDITIONING_CACHE.clear)
        loader._transformer = Toy()
        loader._transformer_key = ("toy-transformer",)
        loader._wrappers = ["toy-wrapper"]
        loader._text = SimpleNamespace(model=Toy(), vision=None)
        loader._text_key = ("toy-text",)
        loader._vae = Toy()
        loader._vae_key = ("toy-vae",)
        suite._CONDITIONING_CACHE["toy"] = (mx.ones((1, 1, 3, 32)), mx.ones((1, 1), dtype=mx.bool_))

    def release(self, **handles):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            result = nodes.release_krea2_for_family_switch(**handles)
        return result, output.getvalue()

    def assert_krea_core_released(self):
        self.assertIsNone(loader._transformer)
        self.assertIsNone(loader._transformer_key)
        self.assertEqual(loader._wrappers, [])
        self.assertIsNone(loader._text)
        self.assertIsNone(loader._text_key)
        self.assertFalse(suite._CONDITIONING_CACHE)

    def assert_krea_untouched(self):
        self.assertIsNotNone(loader._transformer)
        self.assertEqual(loader._wrappers, ["toy-wrapper"])
        self.assertIsNotNone(loader._text)
        self.assertIsNotNone(loader._vae)
        self.assertTrue(suite._CONDITIONING_CACHE)

    def test_other_family_releases_all_krea_components(self):
        for handles in (
            {"model": SDXL_MODEL},
            {"clip": {"type": "sdxl"}},
            {"vae": SDXL_VAE},
            {"model": {"model_family": "flux2-klein"}},
            {"model": {"type": "flux1"}},
            {"vae": {"type": "flux", "flux_vae": None}},
            {"model": {"model_family": "ltx2"}},
            {"model": {"model_family": "qwen21"}},
        ):
            with self.subTest(handles=handles):
                self.setUp()
                (removed, freed), output = self.release(**handles)
                self.assert_krea_core_released()
                self.assertIsNone(loader._vae)
                self.assertEqual(removed["unet"], 1)
                self.assertEqual(removed["vae"], 1)
                self.assertGreater(freed, 0)
                self.assertIn("SDMLX: Krea 2 released", output)

    def test_qwen_image_keeps_shared_vae(self):
        (removed, _), output = self.release(model=QWEN_MODEL, clip={"model_family": "qwen-image-edit"}, vae=QWEN_VAE)
        self.assert_krea_core_released()
        self.assertIsNotNone(loader._vae)
        self.assertEqual(loader._vae_key, ("toy-vae",))
        self.assertEqual(removed["vae"], 0)
        self.assertIn("kept vae=True", output)

    def test_qwen_vae_alone_is_no_family_switch(self):
        result, output = self.release(vae=QWEN_VAE)
        self.assertIsNone(result)
        self.assertEqual(output, "")
        self.assert_krea_untouched()

    def test_krea_after_krea_stays_loaded(self):
        result, output = self.release(model=KREA_MODEL, clip=KREA_CLIP, vae=KREA_VAE)
        self.assertIsNone(result)
        self.assertEqual(output, "")
        self.assert_krea_untouched()
        result, _ = self.release(model=KREA_MODEL, vae=QWEN_VAE)
        self.assertIsNone(result)
        self.assert_krea_untouched()

    def test_unknown_or_contradictory_handles_do_nothing(self):
        for handles in ({"model": None}, {"model": {}}, {"model": {"type": "sdxl", "model_family": "krea2"}}):
            with self.subTest(handles=handles):
                result, _ = self.release(**handles)
                self.assertIsNone(result)
                self.assert_krea_untouched()

    def test_loader_decorator_uses_output_slots(self):
        class Loader:
            @nodes.releases_krea2_on_family_switch("model", "clip", "vae")
            def load(self, name):
                return (SDXL_MODEL, {"type": "sdxl"}, SDXL_VAE)

        with contextlib.redirect_stdout(io.StringIO()):
            result = Loader().load(name="toy")
        self.assertEqual(result, (SDXL_MODEL, {"type": "sdxl"}, SDXL_VAE))
        self.assertEqual(Loader.load.__name__, "load")
        self.assert_krea_core_released()
        self.assertIsNone(loader._vae)

    def test_public_loaders_are_wired(self):
        for cls, name in (
            (nodes.SDMLX_LoaderUniversal, "load_ckpt"),
            (nodes.SDMLX_Loader, "load_package"),
            (nodes.SDMLX_CLIPLoader, "load_clip"),
            (nodes.SDMLX_DualCLIPLoader, "load_clip"),
            (nodes.SDMLX_VAELoader, "load_vae"),
        ):
            with self.subTest(loader=cls.__name__):
                self.assertTrue(hasattr(getattr(cls, name), "__wrapped__"))

    def test_diffusion_model_loader_releases_for_flux_not_krea(self):
        node = flux_nodes.SDMLXFluxNativeLoader()
        with mock.patch.object(node, "_load", return_value=(KREA_MODEL,)):
            self.assertEqual(node.load("krea.safetensors"), (KREA_MODEL,))
        self.assert_krea_untouched()
        with mock.patch.object(node, "_load", return_value=({"model_family": "flux2-klein"},)), \
                contextlib.redirect_stdout(io.StringIO()):
            node.load("klein.safetensors")
        self.assert_krea_core_released()
        self.assertIsNone(loader._vae)

    def test_suite_cache_clear_still_releases_krea(self):
        removed, freed = nodes.clear_sdmlx_model_cache(kinds={"clip"})
        self.assertIsNone(loader._text)
        self.assertFalse(suite._CONDITIONING_CACHE)
        self.assertIsNotNone(loader._transformer)
        self.assertIsNotNone(loader._vae)
        self.assertEqual(removed["clip"], 1)

    def test_unavailable_krea_modules_do_not_break_other_loaders(self):
        with mock.patch.dict(sys.modules, {loader.__name__: None, suite.__name__: None}), \
                mock.patch.object(mx, "clear_cache") as clear:
            (removed, freed), _ = self.release(model=SDXL_MODEL)
        self.assertEqual(sum(removed.values()), 0)
        self.assertEqual(freed, 0)
        clear.assert_not_called()

    def test_empty_krea_state_does_not_flush_other_family_mlx_cache(self):
        loader.clear_components()
        suite._CONDITIONING_CACHE.clear()
        with mock.patch.object(mx, "clear_cache") as clear:
            (removed, freed), _ = self.release(model=SDXL_MODEL)
        self.assertEqual(sum(removed.values()), 0)
        self.assertEqual(freed, 0)
        clear.assert_not_called()

    def test_shared_vae_only_does_not_flush_cache_on_qwen_load(self):
        loader.clear_components({"unet", "clip"})
        suite._CONDITIONING_CACHE.clear()
        with mock.patch.object(mx, "clear_cache") as clear:
            (removed, freed), _ = self.release(model=QWEN_MODEL)
        self.assertIsNotNone(loader._vae)
        self.assertEqual(sum(removed.values()), 0)
        self.assertEqual(freed, 0)
        clear.assert_not_called()

    def test_loaded_krea_components_release_without_reference_nodes_module(self):
        with mock.patch.dict(sys.modules, {suite.__name__: None}):
            (removed, _), _ = self.release(model=SDXL_MODEL)
        self.assertEqual(removed["unet"], 1)
        self.assertEqual(removed["clip"], 1)
        self.assertEqual(removed["vae"], 1)
        self.assertIsNone(loader._transformer)
        self.assertIsNone(loader._text)
        self.assertIsNone(loader._vae)


if __name__ == "__main__":
    unittest.main()
