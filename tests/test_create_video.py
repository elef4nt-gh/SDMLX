import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from fractions import Fraction

import torch
from comfy_api.latest import io
from comfy_extras.nodes_video import CreateVideo
from comfy_extras.nodes_upscale_model import ImageUpscaleWithModel, UpscaleModelLoader
from nodes import ImageScaleBy

from ..video_nodes import SDMLXCreateVideo


class CreateVideoTests(unittest.TestCase):
    def setUp(self):
        self.node = SDMLXCreateVideo()
        self.images = torch.linspace(0, 1, 3*8*12*3).reshape(3, 8, 12, 3)
        self.audio = {"waveform": torch.zeros(1, 2, 6000), "sample_rate": 48000}

    def test_native_schema_kept_and_registered(self):
        from .. import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
        native = CreateVideo.INPUT_TYPES()
        schema = self.node.INPUT_TYPES()
        for group, entries in native.items():
            self.assertEqual([k for k in schema[group] if k in entries], list(entries))
            for name, spec in entries.items():
                actual = schema[group][name]
                if name == "audio":
                    self.assertTrue(actual[1]["lazy"])
                    actual = (actual[0], {k: v for k, v in actual[1].items() if k != "lazy"})
                elif name not in ("images", "fps"):
                    self.assertTrue(actual[1]["advanced"])
                    actual = (actual[0], {**actual[1], "advanced": spec[1]["advanced"]}) if "advanced" in spec[1] else (actual[0], {k: v for k, v in actual[1].items() if k != "advanced"})
                self.assertEqual(actual, spec)
        self.assertNotIn("lazy", native["optional"]["audio"][1])
        self.assertNotIn("upscale_model", schema["optional"])
        import folder_paths
        self.assertEqual(schema["optional"]["upscale_model_name"][0], ["None", *folder_paths.get_filename_list("upscale_models")])
        for group in schema.values():
            for name, spec in group.items():
                if name not in ("images", "audio"):
                    self.assertEqual(bool(spec[1].get("advanced")), name not in ("fps", "audio_enabled", "upscale_enabled"))
        self.assertIs(NODE_CLASS_MAPPINGS["SDMLXCreateVideo"], SDMLXCreateVideo)
        self.assertEqual(NODE_DISPLAY_NAME_MAPPINGS["SDMLXCreateVideo"], "🍏 SDMLX Create Video")

    def test_passthrough_audio_and_off(self):
        for enabled in (True, False):
            video = self.node.create(self.images, 23.976, audio=self.audio, audio_enabled=enabled,
                                     upscale_model_name="not-loaded.safetensors", upscale_enabled=False)[0]
            parts = video.get_components()
            self.assertIs(parts.images, self.images)
            self.assertIs(parts.audio, self.audio if enabled else None)
            self.assertEqual(parts.frame_rate, Fraction(23.976))
            self.assertEqual(video.get_dimensions(), (12, 8))
        self.assertIsNone(self.node.create(self.images, 24)[0].get_components().audio)

    def test_resize_exact_core_parity(self):
        for method in ImageScaleBy.upscale_methods:
            expected = ImageScaleBy().upscale(self.images, method, 1.5)[0]
            actual = self.node.create(self.images, 24, upscale_enabled=True,
                        upscale_by=1.5, upscale_method=method, audio=self.audio)[0].get_components()
            torch.testing.assert_close(actual.images, expected, rtol=0, atol=0)
            self.assertEqual(tuple(actual.images.shape), (3, 12, 18, 3))
            self.assertIs(actual.audio, self.audio)
            self.assertEqual(actual.frame_rate, Fraction(24))

    def test_model_precedence_no_fallback(self):
        model = object()
        upscaled = torch.zeros(3, 16, 24, 3)
        with patch.object(self.node, "_load_upscaler", return_value=model) as load, \
                patch.object(ImageUpscaleWithModel, "execute", return_value=io.NodeOutput(upscaled)) as run, \
                patch.object(ImageScaleBy, "upscale", side_effect=AssertionError("resize must be bypassed")):
            result = self.node.create(self.images, 24, upscale_enabled=True,
                       upscale_model_name="fixture.pth", upscale_by=8)[0].get_components()
            load.assert_called_once_with("fixture.pth")
            run.assert_called_once_with(model, self.images)
            self.assertIs(result.images, upscaled)
        with patch.object(self.node, "_load_upscaler", return_value=model), \
                patch.object(ImageUpscaleWithModel, "execute", side_effect=ValueError("unsupported fixture")):
            with self.assertRaisesRegex(ValueError, "unsupported fixture"):
                self.node.create(self.images, 24, upscale_enabled=True, upscale_model_name="fixture.pth")

    def test_core_loader_reuse_and_invalidation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.pth"
            path.write_bytes(b"fake")
            first, second = object(), object()
            with patch("folder_paths.get_full_path_or_raise", return_value=str(path)), \
                    patch.object(UpscaleModelLoader, "execute", side_effect=[io.NodeOutput(first), io.NodeOutput(second), ValueError("bad model")]) as load:
                self.assertIs(self.node._load_upscaler("fixture.pth"), first)
                self.assertIs(self.node._load_upscaler("fixture.pth"), first)
                load.assert_called_once_with("fixture.pth")
                path.write_bytes(b"changed fixture")
                self.assertIs(self.node._load_upscaler("fixture.pth"), second)
                path.write_bytes(b"broken")
                with self.assertRaisesRegex(ValueError, "bad model"):
                    self.node._load_upscaler("fixture.pth")
                self.assertIsNone(self.node._upscaler)
                self.assertIsNone(self.node._upscaler_key)

    def test_off_does_not_load_selected_model(self):
        with patch.object(self.node, "_load_upscaler", side_effect=AssertionError("must not load")):
            self.node.create(self.images, 24, upscale_model_name="fixture.pth", upscale_enabled=False)

    def test_lazy_only_connected_needed_branches(self):
        self.assertEqual(self.node.check_lazy_status(), [])
        self.assertEqual(self.node.check_lazy_status(upscale_enabled=True), [])
        self.assertEqual(self.node.check_lazy_status(audio_enabled=False, upscale_enabled=False,
                         audio=None, upscale_model=None), [])
        self.assertEqual(self.node.check_lazy_status(audio=None), ["audio"])
        self.assertEqual(self.node.check_lazy_status(upscale_enabled=True), [])
        self.assertEqual(self.node.check_lazy_status(upscale_enabled=True, audio=None,
                         upscale_model_name="fixture.pth"), ["audio"])
        self.assertEqual(self.node.check_lazy_status(upscale_enabled=True, audio=self.audio,
                         upscale_model=object()), [])

    def test_all_native_extra_options_forwarded(self):
        extra = {"bit_depth": 10, "color_space": "HDR PQ", "codec": "auto"}
        sentinel = object()
        with patch.object(CreateVideo, "execute", return_value=io.NodeOutput(sentinel)) as create:
            self.assertIs(self.node.create(self.images, 24, audio=self.audio, **extra)[0], sentinel)
            create.assert_called_once_with(images=self.images, fps=24, audio=self.audio, **extra)

    def test_installed_native_defaults_parity(self):
        schema = CreateVideo.INPUT_TYPES()
        extra = {name: spec[1]["default"] for group in schema.values() for name, spec in group.items()
                 if name not in ("images", "fps", "audio") and len(spec) > 1 and "default" in spec[1]}
        expected = CreateVideo.execute(self.images, 24, self.audio, **extra)[0].get_components()
        actual = self.node.create(self.images, 24, audio=self.audio, **extra)[0].get_components()
        self.assertIs(actual.images, expected.images)
        self.assertIs(actual.audio, expected.audio)
        self.assertEqual(actual.frame_rate, expected.frame_rate)


if __name__ == "__main__":
    unittest.main()
