"""0.3.0 examples: saved sockets, portable model choices, sampling and media outputs."""
import json
from pathlib import Path
import unittest

from .release_scope import RELEASE_030

EXAMPLES = Path(__file__).resolve().parents[1] / "example_workflows"
LOADER = "SDMLX_CheckpointLoader"
ENCODE = "SDMLX_CLIPTextEncode"
SAMPLER = "SDMLX_KSampler"
VIDEO = "SDMLXLTX2Sampler"
COND = "SDMLX_LTX2Conditioning"
LORA = "SDMLX_LoraLoader"
DECODE = "SDMLX_VAEDecode"

QWEN = "diffusion_models/qwen_image_2.1_bf16.safetensors"
MOSS = "diffusion_models/moss_image_sft_bf16.safetensors"
IMAGES = {
    "Z_Image_Turbo_Standard": ("diffusion_models/z_image_turbo_bf16.safetensors", 8, 1, "res_multistep", "simple", "None"),
    "Krea_2_Turbo_Standard": ("diffusion_models/krea2/Krea-2-Turbo/turbo.safetensors", 8, 1, "euler", "simple", "None"),
    "MOSS_SFT_BF16_Standard": (MOSS, 25, 2.5, "er_sde", "simple", "None"),
    "MOSS_DMD8_BF16_Standard": (MOSS, 8, 1, "euler", "MOSSImageScheduler", "None"),
    "Qwen_Image_2_1_Standard": (QWEN, 25, 1, "euler", "simple", "None"),
    "Qwen_Image_2_1_Turbo_r128_8_Step": (QWEN, 8, 1, "euler", "simple", "Qwen Image 2.1 / Qwen Turbo r128 / 8-step"),
    "Qwen_Image_2_1_Pruna_v0_2_6_Step": (QWEN, 6, 1, "euler", "simple", "Qwen Image 2.1 / Pruna v0.2 / 6-step"),
    "Qwen_Image_2_1_Pruna_v0_2_Upsampled_6_Step": (QWEN, 6, 1, "euler", "simple", "Qwen Image 2.1 / Pruna v0.2 upsampled / 6-step"),
}
DEV = "diffusion_models/ltx-2.3-22b-dev.safetensors"
DISTILLED = "sdmlx/LTX-2.3/ltx-2.3-mlx-q8.sdmlx"
NATIVE = "sdmlx/LTX-2.5/ltx-2.5-distilled-mlx-q8-lab.sdmlx"
VIDEOS = {
    "LTX_2_3_dev": (DEV, "dev"), "LTX_2_3_custom_dev": (DEV, "custom dev"),
    "LTX_2_3_distilled": (DISTILLED, "distilled"), "LTX_2_3_custom_distilled": (DISTILLED, "custom distilled"),
    "LTX_2_5_Native_Distilled_Standard": (NATIVE, "distilled"),
}


@unittest.skipUnless(RELEASE_030, "0.3.0 example workflows")
class ReleaseWorkflowTests(unittest.TestCase):
    def read_graph(self, name):
        graph = json.loads((EXAMPLES / (name + ".json")).read_text())
        nodes = {node["id"]: node for node in graph["nodes"]}
        self.assertEqual(len(nodes), len(graph["nodes"]))
        labels, widgets = {}, {}
        for key, node in nodes.items():
            label = node["type"]
            values = node.get("widgets_values", [])
            if label == ENCODE:
                label = "positive" if values[0].strip() else "negative"
            if label != "MarkdownNote":
                self.assertNotIn(label, widgets)
                widgets[label] = values
            labels[key] = label
        edges, ids = {}, set()
        for link, src, out, dst, inp, dtype in graph["links"]:
            target = nodes[dst]["inputs"][inp]
            source = nodes[src]["outputs"][out]
            self.assertNotIn(link, ids)
            ids.add(link)
            self.assertIn(link, source["links"])
            self.assertEqual(target["link"], link)
            self.assertEqual(source["type"], dtype)
            self.assertIn(dtype, target["type"].split(","))
            dest = labels[dst], target["name"]
            self.assertNotIn(dest, edges)
            edges[dest] = (labels[src], out)
        input_links = [slot["link"] for node in nodes.values() for slot in node.get("inputs", [])
                       if slot.get("link") is not None]
        output_links = [link for node in nodes.values() for slot in node.get("outputs", [])
                        for link in (slot.get("links") or [])]
        self.assertCountEqual(input_links, ids)
        self.assertCountEqual(output_links, ids)
        return widgets, edges

    def test_image_recipes_and_connections(self):
        for name, (model, steps, cfg, solver, scheduler, patch) in IMAGES.items():
            with self.subTest(template=name):
                w, edges = self.read_graph(name)
                dmd = name == "MOSS_DMD8_BF16_Standard"
                krea = name == "Krea_2_Turbo_Standard"
                self.assertEqual(w[LOADER], [model, "auto", "Krea 2 Turbo" if krea else "auto"])
                self.assertEqual(w["EmptyLatentImage"], [1024, 1024, 1])
                self.assertEqual(w[SAMPLER][:10], [42, "fixed", steps, cfg, solver, scheduler, False, 1, patch, 1])
                source = LORA if dmd else LOADER
                expected = {
                    ("positive", "mlx_clip"): (source, 1), ("negative", "mlx_clip"): (source, 1),
                    (SAMPLER, "sdmlx_model"): (source, 0), (SAMPLER, "mlx_vae"): (LOADER, 2),
                    (SAMPLER, "positive"): ("positive", 0), (SAMPLER, "negative"): ("negative", 0),
                    (SAMPLER, "latent_image"): ("EmptyLatentImage", 0),
                }
                if name == "Z_Image_Turbo_Standard":
                    zero = "SDMLX_ConditioningZeroOut"
                    del expected["negative", "mlx_clip"]
                    expected[zero, "conditioning"] = "positive", 0
                    expected[SAMPLER, "negative"] = zero, 0
                if dmd:
                    self.assertEqual(w[LORA], ["MOSS_Image_SFT_8_steps_dmd_v0.1.safetensors", 1, True])
                    expected.update({(LORA, "sdmlx_model"): (LOADER, 0), (LORA, "mlx_clip"): (LOADER, 1)})
                if krea:
                    expected["SaveImage", "images"] = SAMPLER, 0
                else:
                    expected.update({(DECODE, "mlx_latent"): (SAMPLER, 1), (DECODE, "mlx_vae"): (LOADER, 2),
                                     ("SaveImage", "images"): (DECODE, 0)})
                self.assertEqual(edges, expected)

    def test_video_recipes_and_connections(self):
        for name, (model, mode) in VIDEOS.items():
            with self.subTest(template=name):
                w, edges = self.read_graph(name)
                encoder = model + " [Gemma4 LTX-2.5 Lab]" if model == NATIVE else "sdmlx/text_encoders/gemma-3-12b-it-4bit.sdmlx"
                self.assertEqual(w[LOADER], [model, "auto", "auto"])
                self.assertEqual(w["SDMLX_CLIPLoader"], [encoder, "ltx2"])
                self.assertEqual(w[COND], [704, 448, 25, 24, 1])
                self.assertEqual(w[VIDEO][:14], [42, "fixed", mode, 30, 3, 1, 8, 3, "euler", "euler",
                                                  "distilled curve", -1, -1, "Half → Full"])
                self.assertEqual(w["CreateVideo"], [24])
                self.assertEqual(edges, {
                    ("positive", "mlx_clip"): ("SDMLX_CLIPLoader", 0), ("negative", "mlx_clip"): ("SDMLX_CLIPLoader", 0),
                    (COND, "positive"): ("positive", 0), (COND, "negative"): ("negative", 0),
                    (VIDEO, "sdmlx_model"): (LOADER, 0), (VIDEO, "mlx_vae"): (LOADER, 2),
                    (VIDEO, "positive"): (COND, 0), (VIDEO, "negative"): (COND, 1), (VIDEO, "latent_image"): (COND, 2),
                    ("CreateVideo", "images"): (VIDEO, 0), ("CreateVideo", "audio"): (VIDEO, 1),
                    ("SaveVideo", "video"): ("CreateVideo", 0),
                })
