"""Shipped LTX25 graphs; no downloads, model loading or generation."""
import json
from pathlib import Path
import unittest

from .release_scope import RELEASE_030
from .. import NODE_CLASS_MAPPINGS
from ..ltx25_community import SELECTION

ROOT = Path(__file__).resolve().parents[1] / "resources/workflows/ltx25"
KINDS = ("distilled_t2v", "distilled_i2v", "distilled_lora",
         "redgraft_t2v", "redgraft_i2v", "redgraft_lora")


def graph(kind):
    return json.loads((ROOT / f"sdmlx_ltx25_{kind}.json").read_text())


def one(workflow, cls):
    return next(n for n in workflow["nodes"] if n["type"] == cls)


@unittest.skipIf(RELEASE_030, "Development workflow collection; release examples covered in test_release_workflows")
class LTX25ShippedWorkflowTests(unittest.TestCase):
    def test_current_nodes_sockets_and_links(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                g = graph(kind)
                nodes = {n["id"]: n for n in g["nodes"]}
                self.assertEqual(len(nodes), len(g["nodes"]))
                self.assertEqual(g["last_node_id"], max(nodes))
                self.assertEqual(g["last_link_id"], max(l[0] for l in g["links"]))
                self.assertEqual(len(g["links"]), len({l[0] for l in g["links"]}))
                for lid, src, out, dst, inp, typ in g["links"]:
                    self.assertIn(lid, nodes[src]["outputs"][out]["links"])
                    self.assertEqual(nodes[dst]["inputs"][inp]["link"], lid)
                    self.assertEqual(nodes[src]["outputs"][out]["type"], typ)
                    self.assertEqual(nodes[dst]["inputs"][inp]["type"], typ)
                for n in nodes.values():
                    self.assertNotIn("Lab", n["type"])
                    if n["type"] in ("Note", "LoadImage", "CreateVideo", "SaveVideo"):
                        continue
                    cls = NODE_CLASS_MAPPINGS[n["type"]]
                    schema = cls.INPUT_TYPES()
                    fields = {**schema.get("required", {}), **schema.get("optional", {})}
                    connected = {i["name"] for i in n["inputs"] if i.get("link") is not None}
                    for inp in n["inputs"]:
                        self.assertEqual(fields[inp["name"]][0], inp["type"])
                    for name, spec in schema.get("required", {}).items():
                        if isinstance(spec[0], str) and spec[0] not in ("INT", "FLOAT", "STRING", "BOOLEAN"):
                            self.assertIn(name, connected)
                    self.assertEqual(tuple(o["type"] for o in n["outputs"]), cls.RETURN_TYPES)

    def test_matching_package_gemma4_codec_and_explicit_profiles(self):
        for kind in KINDS:
            g = graph(kind)
            red = kind.startswith("redgraft_")
            loader = one(g, "SDMLX_CheckpointLoader")
            package, memory, profile = loader["widgets_values"]
            self.assertEqual(memory, "auto")
            self.assertEqual(profile, SELECTION if red else "auto")
            self.assertIn("LTX-2.5/", package)
            self.assertNotRegex(package, r"-[0-9a-f]{20}-")
            self.assertEqual(one(g, "SDMLX_CLIPLoader")["widgets_values"],
                             [package + " [Gemma4 LTX-2.5 Lab]", "ltx2"])
            self.assertFalse(loader["outputs"][1]["links"])
            sampler = one(g, "SDMLXLTX2Sampler")
            self.assertEqual(sampler["widgets_values"], [42, "fixed", "model standard", 30, 3., 1.])
            self.assertTrue(any(l[1:4] == [loader["id"], 2, sampler["id"]] and l[5] == "mlx_vae" for l in g["links"]))

    def test_frame_zero_reference_and_audio_contract(self):
        for kind in KINDS:
            g = graph(kind)
            cond = one(g, "SDMLX_LTX2Conditioning")
            strength = .7 if kind == "redgraft_i2v" else 1.
            self.assertEqual(cond["widgets_values"], [704, 448, 25, 24., strength])
            self.assertEqual(one(g, "CreateVideo")["widgets_values"], [24.])
            sampler, video = one(g, "SDMLXLTX2Sampler"), one(g, "CreateVideo")
            self.assertTrue(any(l[1:4] == [sampler["id"], 1, video["id"]] and l[5] == "AUDIO" for l in g["links"]))
            images = [n for n in g["nodes"] if n["type"] == "LoadImage"]
            self.assertEqual(len(images), int(kind.endswith("_i2v")))
            if images:
                self.assertEqual(images[0]["widgets_values"][0], "")
                self.assertTrue(any(l[1] == images[0]["id"] and l[3] == cond["id"] and l[5] == "IMAGE" for l in g["links"]))

    def test_normal_lora_disabled_until_user_selects_file(self):
        for kind in ("distilled_lora", "redgraft_lora"):
            g = graph(kind)
            lora = one(g, "SDMLX_LoraLoader")
            self.assertEqual(lora["widgets_values"], ["", 1., False])
            sampler = one(g, "SDMLXLTX2Sampler")
            self.assertTrue(any(l[1] == lora["id"] and l[3] == sampler["id"] and l[5] == "sdmlx_model" for l in g["links"]))

    def test_first_open_notes_do_not_claim_unimplemented_features(self):
        for kind in KINDS:
            g = graph(kind)
            self.assertNotIn("/Users/", json.dumps(g))
            notes = one(g, "Note")["widgets_values"][0]
            for phrase in ("ERSTES OEFFNEN", "huggingface.co/dgrauet/ltx-2.5-mlx-q8",
                           "KEIN automatisches", "FP8, GGUF", "55GiB", "DMD/Turbo",
                           "keine vollstaendige Comfy-Paritaet", "Gemma4", "LoRA Scheduler"):
                self.assertIn(phrase, notes)
            if kind.startswith("redgraft"):
                self.assertIn("Euler8 + Euler3", notes)
                self.assertIn("Stage2 verankert immer mit1.0", notes)
            else:
                self.assertIn("Upscaler1.0", notes)
