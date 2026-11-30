import json
import sys
import types
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image, PngImagePlugin
import torch

PACKAGE = types.ModuleType("png_prompt_fixture")
PACKAGE.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[PACKAGE.__name__] = PACKAGE
from png_prompt_fixture.png_prompt import POSITIVE_PROMPT_KEY, image_with_prompt, register_save_image, sampler_outputs
from png_prompt_fixture.prompt_image import image_prompts


class PngPromptTests(unittest.TestCase):
    def test_each_result_owns_its_text_and_shares_pixel_storage(self):
        pixels = torch.zeros((1, 2, 2, 3))
        latent = {"samples": pixels}
        for positive, expected in [({"text": "first"}, "first"), ({"prompt": "second"}, "second")]:
            tagged, result = sampler_outputs((pixels, latent), positive)
            self.assertEqual(tagged.data_ptr(), pixels.data_ptr())
            self.assertEqual(getattr(tagged, POSITIVE_PROMPT_KEY), expected)
            self.assertEqual(result[POSITIVE_PROMPT_KEY], expected)
            self.assertIs(result["samples"], latent["samples"])
        self.assertNotIn(POSITIVE_PROMPT_KEY, latent)
        self.assertFalse(hasattr(pixels, POSITIVE_PROMPT_KEY))
        self.assertIsNone(sampler_outputs((None, latent), {"text": ""})[0])

    def test_writer_composes_and_preserves_other_saves(self):
        calls = []
        class Writer:
            def save_images(self, images, filename_prefix, prompt, extra_pnginfo=None):
                calls.append((self, images, filename_prefix, prompt, extra_pnginfo))
                return "original writer result"

        text = "  Grün\n夜  "
        extra = {"workflow": {"nodes": []}, "custom": 17}
        pixels = torch.zeros((1, 2, 2, 3))
        graph = {"2":{"class_type":"Helper","inputs":{"prompt":"other"}}}
        tagged = image_with_prompt(pixels, text)
        class Derived(Writer):
            pass
        with patch.dict(sys.modules, {"nodes": types.SimpleNamespace(SaveImage=Writer)}):
            register_save_image()
            installed = Writer.save_images
            register_save_image()
            self.assertIs(Writer.save_images, installed)
            for obj, image, expected in [(Writer(), tagged, text), (Writer(), pixels, None), (Derived(), tagged, None)]:
                self.assertEqual(obj.save_images(image, "test", graph, extra), "original writer result")
                instance, actual_image, prefix, prompt, metadata = calls[-1]
                self.assertIs(instance, obj)
                self.assertIs(actual_image, image)
                self.assertEqual(prefix, "test")
                self.assertIs(prompt, graph)
                self.assertEqual(metadata, extra if expected is None else {**extra, POSITIVE_PROMPT_KEY: expected})
            Writer().save_images(tagged, "test", graph, extra_pnginfo=extra)
            self.assertEqual(calls[-1][-1][POSITIVE_PROMPT_KEY], text)
        self.assertEqual(len(calls), 4)
        self.assertNotIn(POSITIVE_PROMPT_KEY, extra)

    def test_embedded_precedes_graph_and_sidecars_even_without_workflow(self):
        for stored, graph, expected in [
            (json.dumps("final"), True, ["final", "instruction"]),
            ('""', False, ["", "final"]),
            ("{}", True, ["final", "instruction"]),
            ("malformed", True, ["final", "instruction"]),
        ]:
            metadata = PngImagePlugin.PngInfo()
            metadata.add_text(POSITIVE_PROMPT_KEY, stored)
            if graph:
                metadata.add_text("prompt", json.dumps({"1":{"class_type":"Generator","inputs":{"prompt":"instruction"}}}))
            saved = [{"text":"final", "label":"Saved with image", "path":"run.txt"}]
            with BytesIO() as buf:
                Image.new("RGB", (1, 1)).save(buf, "PNG", pnginfo=metadata)
                buf.seek(0)
                choices = image_prompts(buf, saved)["choices"]
            self.assertEqual([c["text"] for c in choices], expected)
            if stored == json.dumps("final"):
                self.assertEqual(choices[0]["label"], "Positive · Embedded in PNG")
