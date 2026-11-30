from __future__ import annotations

import unittest

from .. import NODE_CLASS_MAPPINGS, nodes


def _handle(family: str) -> dict:
    if family == "sdxl":
        return {"model_family": "sdxl", "type": "sdxl", "weights": {}, "cache_key": "sdxl"}
    if family == "qwen":
        return {"model_family": "qwen-image-edit", "type": "qwen-image-edit"}
    if family == "flux1":
        return {"model_family": "flux1", "type": "flux1"}
    if family == "ltx2":
        return {"model_family": "ltx2", "type": "ltx2"}
    if family == "qwen21-lab":
        return {"model_family": "qwen21-lab", "family": "qwen-image-2.1-lab", "source": "unused"}
    return {"model_family": "flux2-klein", "type": "flux2-klein"}


def _conditioning(family: str) -> dict:
    if family == "sdxl":
        return {"model_family": "sdxl", "cond": object(), "pooled": object()}
    return {"model_family": "qwen-image-edit" if family == "qwen" else family}


class RuntimeFamilyResolverTests(unittest.TestCase):
    def test_public_node_registry_contains_promoted_ltx2_conditioning(self):
        # Registry growth is intentional. Test registration/display-name parity,
        # not a stale total that rejects unrelated new model-family nodes.
        from .. import NODE_DISPLAY_NAME_MAPPINGS
        self.assertEqual(set(NODE_CLASS_MAPPINGS),set(NODE_DISPLAY_NAME_MAPPINGS))
        self.assertIn("SDMLXQwen21Conditioning", NODE_CLASS_MAPPINGS)
        self.assertIn("SDMLX_LTX2Conditioning", NODE_CLASS_MAPPINGS)
        self.assertIn("SDMLXLTX2KeyframeConditioning", NODE_CLASS_MAPPINGS)
        self.assertIn("SDMLXLTX2Sampler", NODE_CLASS_MAPPINGS)
        self.assertNotIn("SDMLXLTX2DistilledSampler", NODE_CLASS_MAPPINGS)
        self.assertNotIn("SDMLXLTX2DevSampler", NODE_CLASS_MAPPINGS)
        self.assertIn("SDMLXRIFEFrameInterpolate", NODE_CLASS_MAPPINGS)

    def test_all_supported_families_resolve(self):
        self.assertEqual(nodes.sdmlx_runtime_family(_handle("sdxl")), "sdxl")
        self.assertEqual(nodes.sdmlx_runtime_family(_handle("qwen")), "qwen")
        self.assertEqual(nodes.sdmlx_runtime_family(_handle("flux1")), "flux1")
        self.assertEqual(nodes.sdmlx_runtime_family(_handle("flux2-klein")), "flux2-klein")
        self.assertEqual(nodes.sdmlx_runtime_family(_handle("ltx2")), "ltx2")
        self.assertEqual(nodes.sdmlx_runtime_family(_handle("qwen21-lab")), "qwen21-lab")

    def test_contradictory_markers_fail(self):
        with self.assertRaisesRegex(RuntimeError, "contradictory runtime family"):
            nodes.sdmlx_runtime_family({"model_family": "qwen-image-edit", "type": "sdxl"})

    def test_standard_sampler_pairings_accept_sdxl_and_qwen(self):
        for family in ("sdxl", "qwen"):
            with self.subTest(family=family):
                result = nodes.require_sdmlx_runtime_pairing(
                    "test",
                    _handle(family),
                    allowed={"sdxl", "qwen"},
                    vae=_handle(family),
                    positive=_conditioning(family),
                    negative=_conditioning(family),
                )
                self.assertEqual(result, family)

    def test_cross_family_vae_and_conditioning_fail(self):
        with self.assertRaisesRegex(RuntimeError, "expected VAE family sdxl"):
            nodes.require_sdmlx_runtime_pairing(
                "test",
                _handle("sdxl"),
                allowed={"sdxl", "qwen"},
                vae=_handle("qwen"),
            )
        with self.assertRaisesRegex(RuntimeError, "positive conditioning family sdxl"):
            nodes.require_sdmlx_runtime_pairing(
                "test",
                _handle("sdxl"),
                allowed={"sdxl", "qwen"},
                positive=_conditioning("qwen"),
            )

    def test_standard_sampler_rejects_flux_families_before_sampling(self):
        sampler = nodes.SDMLX_KSampler()
        for family in ("flux1", "flux2-klein", "ltx2", "qwen21-lab"):
            with self.subTest(family=family), self.assertRaisesRegex(RuntimeError, "expected model family"):
                sampler.sample(
                    _handle(family),
                    _handle(family),
                    _conditioning(family),
                    _conditioning(family),
                    {"samples": object()},
                    0,
                    4,
                    1.0,
                    "euler",
                    "simple",
                    False,
                    1.0,
                    "none",
                    1.0,
                    "off",
                    False,
                )

    def test_inpaint_conditioning_rejects_qwen(self):
        with self.assertRaisesRegex(RuntimeError, "expected VAE family sdxl"):
            nodes.SDMLX_InpaintConditioning().encode(
                _conditioning("qwen"),
                _conditioning("qwen"),
                object(),
                _handle("qwen"),
                object(),
            )


if __name__ == "__main__":
    unittest.main()
