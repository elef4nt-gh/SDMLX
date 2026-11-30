"""Shipped UI-graph contracts; no weights, downloads or model execution."""
import json
import importlib.util
import unittest
from pathlib import Path

from .release_scope import RELEASE_030
from .. import NODE_CLASS_MAPPINGS


ROOT = Path(__file__).resolve().parents[1] / "resources/workflows/ltx23"
KINDS = ("distilled_t2v", "dev_t2v", "distilled_i2v", "distilled_rife",
         "dev_lora", "keyframes_experimental")
# Portrait's legacy author template was retired; validate the current public
# Portrait / optional-I2V templates and the retained Lab-only sheet instead.
IDENTITY_KINDS = ("faceid", "faceid_i2v", "best_faceid_character_sheet_lab")


def graph(kind):
    return json.loads((ROOT / f"sdmlx_ltx23_{kind}.json").read_text())


def one(workflow, kind):
    return next(n for n in workflow["nodes"] if n["type"] == kind)


@unittest.skipIf(RELEASE_030, "Development workflow collection; release examples covered in test_release_workflows")
class LTX23ShippedWorkflowTests(unittest.TestCase):
    def test_compact_faceid_graphs_keep_identity_out_of_conditioning_sockets(self):
        for name in ('faceid_compact','msr_faceid_compact'):
            workflow=graph(name)
            node=one(workflow,'SDMLXLTX2FaceID')
            self.assertEqual([i['name'] for i in node['inputs']],['sdmlx_model','reference_image'])
            self.assertEqual([o['type'] for o in node['outputs']],['sdmlx_model','IMAGE'])
            self.assertEqual(node['outputs'][1]['name'],'reference_out')
            self.assertNotIn('SDMLXLTX2BestFaceIDReferenceLab',json.dumps(workflow))
            self.assertEqual(len([n for n in workflow['nodes'] if n['type']=='SDMLX_LoraLoader']),1)
            if name.startswith('msr'):
                ref=one(workflow,'SDMLXLTX2MSRReferenceLab')
                self.assertNotIn('faceid_reference',[i['name'] for i in ref['inputs']])
                self.assertEqual(ref['widgets_values'][1],'MSR conditioning (experimental)')

    def test_msr_arcface_is_optional_in_same_hybrid_node(self):
        workflow=graph('licon_msr_faceid_arcface_experimental')
        recipe=one(workflow,'SDMLXLTX2MSRReferenceLab')
        self.assertEqual(recipe['widgets_values'][-3:],['LTX/Best_FaceID_v1.0_ArcFace_Projector.safetensors',1.,'auto_adjust'])
        self.assertEqual(one(workflow,'SDMLXLiconMSRPrepare')['widgets_values'],[448,768,'33'])
        self.assertEqual(one(workflow,'SDMLX_LTX2Conditioning')['widgets_values'],[448,768,49,24.,1.])
        self.assertEqual(one(workflow,'SDMLXLTX2Sampler')['widgets_values'][6:],[8,3,'euler','euler','distilled curve'])
        loras=[n for n in workflow['nodes'] if n['type']=='SDMLX_LoraLoader']
        self.assertEqual(len(loras),2)
        self.assertTrue(all('Projector' not in n['widgets_values'][0] for n in loras))
        self.assertNotIn('SDMLXLTX2BestFaceIDReferenceLab',json.dumps(workflow))

    def test_msr_faceid_single_person_uses_two_loras_and_separate_portrait(self):
        workflow=graph('licon_msr_faceid_single_person_experimental')
        prep=one(workflow,'SDMLXLiconMSRPrepare')
        self.assertEqual([x['name'] for x in prep['inputs']],['1','background'])
        ref=one(workflow,'SDMLXLTX2MSRReferenceLab')
        self.assertEqual(ref['widgets_values'][-1],'MSR + FaceID single person (experimental)')
        self.assertIn('faceid_reference',[x['name'] for x in ref['inputs']])
        self.assertEqual(len([n for n in workflow['nodes'] if n['type']=='LoadImage']),3)
        loras=[n for n in workflow['nodes'] if n['type']=='SDMLX_LoraLoader']
        self.assertEqual(len(loras),2)
        self.assertEqual(loras[1]['widgets_values'],['LTX/Best_FaceID_v1.0_LoRA.safetensors',.5,True])
        self.assertEqual(one(workflow,'CreateVideo')['widgets_values'],[24.])
        self.assertEqual(one(workflow,'SDMLXLTX2Sampler')['widgets_values'][6:],[8,3,'euler','euler','distilled curve'])
        self.assertNotIn('SDMLXLTX2BestFaceIDReferenceLab',json.dumps(workflow))
        self.assertNotIn('/Users/',json.dumps(workflow))

    def test_msr_shared_profile_uses_existing_sampler_and_24fps(self):
        workflow=graph("licon_msr_v2_suite_experimental")
        self.assertEqual(one(workflow,"SDMLXLTX2MSRReferenceLab")["widgets_values"][-1],
                         "MSR conditioning (experimental)")
        self.assertEqual(one(workflow,"SDMLXLTX2Sampler")["widgets_values"][2:],
                         ["distilled custom",30,3.,1.,8,3,"euler","euler","distilled curve"])
        self.assertEqual(one(workflow,"CreateVideo")["widgets_values"],[24.])
        self.assertEqual(one(workflow,"SDMLX_LTX2Conditioning")["widgets_values"][3],24.)
        self.assertNotIn("BestFaceID",json.dumps(workflow))
        self.assertEqual(len([n for n in workflow['nodes'] if n['type']=='SDMLX_LoraLoader']),1)

    def test_msr_author_profile_is_explicit_and_does_not_reuse_faceid(self):
        workflow=graph("licon_msr_v2_lab")
        self.assertNotIn("BestFaceID",json.dumps(workflow))
        self.assertEqual(one(workflow,"SDMLXLiconMSRPrepare")["widgets_values"],[768,448,"65"])
        self.assertEqual(one(workflow,"SDMLX_LTX2Conditioning")["widgets_values"],[768,448,121,50.,1.])
        self.assertEqual(one(workflow,"CreateVideo")["widgets_values"],[50.])
        self.assertEqual(one(workflow,"SDMLX_LoraLoader")["widgets_values"],["LTX-2.3-Licon-MSR-V2.safetensors",1.,True])
        self.assertIn("M5-MODELLTEST NOCH OFFEN",one(workflow,"Note")["widgets_values"][0])
        self.assertEqual(one(workflow,"SDMLXLTX2Sampler")["widgets_values"][2],"model standard")

    def test_arcface_graph_uses_same_sampler_and_separate_projector_selection(self):
        workflow=graph("best_faceid_portrait_arcface_experimental")
        ref=one(workflow,"SDMLXLTX2BestFaceIDReferenceLab")
        self.assertEqual(ref["widgets_values"][-3:],["LTX/Best_FaceID_v1.0_ArcFace_Projector.safetensors",1.,"auto_adjust"])
        self.assertEqual(one(workflow,"SDMLXLTX2Sampler")["widgets_values"][6:],[8,3,"euler","euler","distilled curve"])
        for node in workflow["nodes"]:
            if node["type"]=="SDMLX_LoraLoader":self.assertNotIn("Projector",str(node["widgets_values"]))
        self.assertNotIn("/Users/",json.dumps(workflow))

    def test_faceid_i2v_uses_two_independent_image_inputs(self):
        workflow=graph("best_faceid_portrait_i2v_experimental")
        cond=one(workflow,"SDMLX_LTX2Conditioning")
        ref=one(workflow,"SDMLXLTX2BestFaceIDReferenceLab")
        links={item[0]:item for item in workflow["links"]}
        start=next(item for item in cond["inputs"] if item["name"]=="image")
        face=next(item for item in ref["inputs"] if item["name"]=="reference_image")
        self.assertNotEqual(links[start["link"]][1],links[face["link"]][1])
        self.assertEqual(len([n for n in workflow["nodes"] if n["type"]=="LoadImage"]),2)
        self.assertEqual(one(workflow,"SDMLXLTX2Sampler")["widgets_values"][-3:-1],["euler","euler"])

    def test_shared_portrait_graph_has_explicit_weights_and_free_controls(self):
        workflow=graph("best_faceid_portrait_suite_experimental")
        loras=[n for n in workflow["nodes"] if n["type"]=="SDMLX_LoraLoader"]
        self.assertEqual(len(loras),2)
        self.assertEqual(loras[1]["widgets_values"],["LTX DMD/ltx-2.3-22b-distilled-lora-384-1.1.safetensors",.5,True])
        self.assertEqual(one(workflow,"SDMLXLTX2BestFaceIDReferenceLab")["widgets_values"][0],"portrait conditioning (experimental)")
        self.assertEqual(one(workflow,"SDMLXLTX2Sampler")["widgets_values"][2:],
                         ["distilled custom",30,3.,1.,8,3,"euler","euler","distilled curve"])
        self.assertNotIn("/Users/",json.dumps(workflow))

    def test_experimental_portrait_builder_is_opt_in_and_uses_existing_nodes(self):
        builder_path=Path(__file__).resolve().parents[2]/"tools/build_ltx23_suite_workflows.py"
        if not builder_path.exists():
            self.skipTest("workflow authoring tool is workspace-only")
        spec=importlib.util.spec_from_file_location("ltx23_workflow_builder",builder_path)
        builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
        workflow=builder.build("best_faceid_portrait_two_stage_experimental","fixture","LTX","ref.png")
        self.assertEqual(one(workflow,"SDMLX_LTX2Conditioning")["widgets_values"][:3],[512,768,49])
        recipe=one(workflow,"SDMLXLTX2BestFaceIDReferenceLab")
        self.assertEqual(recipe["widgets_values"][0],"portrait two-stage (experimental)")
        self.assertIn("x2-1.0",recipe["widgets_values"][3])
        self.assertNotIn("CharacterSheet",one(workflow,"SDMLX_LoraLoader")["widgets_values"][0])
        self.assertIn("Kein veroeffentlichtes Autorenrezept",one(workflow,"Note")["widgets_values"][0])
        normal=builder.build("best_faceid_portrait_lab","fixture")
        self.assertEqual(one(normal,"SDMLXLTX2BestFaceIDReferenceLab")["widgets_values"][0],"portrait")

    def test_all_six_examples_ship_with_setup_and_current_nodes(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                workflow = graph(kind)
                self.assertNotIn("/Users/", json.dumps(workflow))
                self.assertFalse(any("Lab" in n["type"] for n in workflow["nodes"]))
                notes = "\n".join(n["widgets_values"][0] for n in workflow["nodes"] if n["type"] == "Note")
                for phrase in ("ERSTES OEFFNEN", "huggingface.co/", "Sampler", "Metadaten", "Gemma", "nicht unterstuetzt"):
                    self.assertIn(phrase, notes)
                self.assertNotIn('source_contract bewusst waehlen',notes)
                for node in workflow["nodes"]:
                    if node["type"] not in ("Note", "LoadImage", "CreateVideo", "SaveVideo"):
                        self.assertIn(node["type"], NODE_CLASS_MAPPINGS)

    def test_graph_links_and_suite_socket_schemas_are_consistent(self):
        for kind in (*KINDS, *IDENTITY_KINDS, "best_faceid_portrait_suite_experimental", "best_faceid_portrait_i2v_experimental", "licon_msr_v2_lab", "licon_msr_v2_suite_experimental", "licon_msr_faceid_single_person_experimental", "licon_msr_faceid_arcface_experimental"):
            with self.subTest(kind=kind):
                workflow = graph(kind)
                nodes = {n["id"]: n for n in workflow["nodes"]}
                links = {link[0]: link for link in workflow["links"]}
                self.assertEqual(len(nodes), len(workflow["nodes"]))
                self.assertEqual(len(links), len(workflow["links"]))
                self.assertEqual(workflow["last_node_id"], max(nodes))
                self.assertEqual(workflow["last_link_id"], max(links))
                for lid, src, out, dst, inp, typ in links.values():
                    self.assertIn(lid, nodes[src]["outputs"][out]["links"])
                    self.assertEqual(nodes[dst]["inputs"][inp]["link"], lid)
                    self.assertEqual(nodes[src]["outputs"][out]["type"], typ)
                    self.assertEqual(nodes[dst]["inputs"][inp]["type"], typ)
                for node in nodes.values():
                    if node["type"] not in NODE_CLASS_MAPPINGS:
                        continue
                    cls = NODE_CLASS_MAPPINGS[node["type"]]
                    schema = cls.INPUT_TYPES()
                    fields = {**schema.get("required", {}), **schema.get("optional", {})}
                    for inp in node["inputs"]:
                        self.assertIn(inp["name"], fields)
                        if inp.get("link") is not None:
                            self.assertEqual(inp["type"], fields[inp["name"]][0])
                    connected = {i["name"] for i in node["inputs"] if i.get("link") is not None}
                    for name, spec in schema.get("required", {}).items():
                        if isinstance(spec[0], str) and spec[0] not in ("INT", "FLOAT", "STRING", "BOOLEAN"):
                            self.assertIn(name, connected)
                    self.assertEqual(tuple(o["type"] for o in node["outputs"]), cls.RETURN_TYPES)

    def test_all_examples_use_explicit_gemma_and_standard_sampler(self):
        for kind in KINDS:
            workflow = graph(kind)
            self.assertEqual(one(workflow, "SDMLX_CLIPLoader")["widgets_values"],
                             ["sdmlx/text_encoders/gemma-3-12b-it-4bit.sdmlx", "ltx2"])
            self.assertEqual(one(workflow, "SDMLXLTX2Sampler")["widgets_values"],
                             [42, "fixed", "model standard", 30, 3., 1.])
            loader = one(workflow, "SDMLX_CheckpointLoader")
            self.assertEqual(loader["widgets_values"][1:], ["auto", "auto"])
            # Loader CLIP is only a placeholder for LTX; use the explicit encoder.
            self.assertFalse(loader["outputs"][1]["links"])
            clip_id = one(workflow, "SDMLX_CLIPLoader")["id"]
            for node in workflow["nodes"]:
                if node["type"] == "SDMLX_CLIPTextEncode":
                    self.assertTrue(any(l[1] == clip_id and l[3] == node["id"] for l in workflow["links"]))

    def test_video_and_audio_rates_are_explicit_and_rife_is_video_only(self):
        for kind in KINDS:
            workflow = graph(kind)
            sampler = one(workflow, "SDMLXLTX2Sampler")
            video = one(workflow, "CreateVideo")
            self.assertTrue(any(l[1:5] == [sampler["id"], 1, video["id"], 1] and l[5] == "AUDIO" for l in workflow["links"]))
            cond_type = "SDMLXLTX2KeyframeConditioning" if kind == "keyframes_experimental" else "SDMLX_LTX2Conditioning"
            width, height, frames, fps = one(workflow, cond_type)["widgets_values"][:4]
            self.assertEqual((frames - 1) % 8, 0)
            self.assertEqual((width % 64, height % 64), (0, 0))
            self.assertEqual(video["widgets_values"], [fps * (2 if kind == "distilled_rife" else 1)])
            if kind == "distilled_rife":
                rife = one(workflow, "SDMLXRIFEFrameInterpolate")
                self.assertEqual(rife["widgets_values"], [2, 1.])
                self.assertTrue(any(l[1] == sampler["id"] and l[3] == rife["id"] and l[5] == "IMAGE" for l in workflow["links"]))

    def test_i2v_requires_a_user_image_and_connects_it_to_conditioning(self):
        workflow = graph("distilled_i2v")
        image = one(workflow, "LoadImage")
        self.assertEqual(image["widgets_values"][0], "")
        cond = one(workflow, "SDMLX_LTX2Conditioning")
        self.assertTrue(any(l[1] == image["id"] and l[3] == cond["id"] and l[5] == "IMAGE" for l in workflow["links"]))

    def test_normal_lora_template_is_disabled_until_user_selects_a_file(self):
        workflow = graph("dev_lora")
        lora = one(workflow, "SDMLX_LoraLoader")
        self.assertEqual(lora["widgets_values"], ["", 1., False])
        self.assertEqual(one(workflow, "SDMLX_CheckpointLoader")["widgets_values"][0], "")
        sampler = one(workflow, "SDMLXLTX2Sampler")
        self.assertTrue(any(l[1] == lora["id"] and l[3] == sampler["id"] and l[5] == "sdmlx_model" for l in workflow["links"]))

    def test_keyframes_remain_explicitly_experimental_and_require_dmd(self):
        workflow = graph("keyframes_experimental")
        lora = one(workflow, "SDMLX_LoraLoader")
        self.assertIn("distilled-lora-384-1.1", lora["widgets_values"][0])
        self.assertEqual(lora["widgets_values"][1:], [.5, True])
        self.assertEqual(one(workflow, "SDMLX_CheckpointLoader")["widgets_values"][0], "")
        self.assertIn("M5-Videoqualitaetsnachweis steht noch aus", one(workflow, "Note")["widgets_values"][0])
