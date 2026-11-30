import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import mlx.core as mx
from mlx import nn

from .release_scope import RELEASE_030
from .. import nodes, qwen21_nodes, qwen_nodes
from .. import qwen21_speed_patches as speed
from ..qwen21_native import runtime, turbo
from ..qwen21_assets import component_handles


class Qwen21SpeedPatchTests(unittest.TestCase):
    def test_menu_has_versioned_profiles_without_loading_weights(self):
        nodes.invalidate_speed_patch_options_cache()
        with mock.patch.object(speed, "ensure_asset") as provision:
            self.assertTrue(set(speed.PROFILES) <= set(nodes.speed_patch_options()))
        provision.assert_not_called()
        if RELEASE_030:
            expected = {
                "Qwen Image 2.1 / Qwen Turbo r128 / 8-step": ("qwen-turbo-r128", "custom_fixed", 8),
                "Qwen Image 2.1 / Pruna v0.2 / 6-step": ("pruna-v0.2-6step", "custom_dynamic", 6),
                "Qwen Image 2.1 / Pruna v0.2 upsampled / 6-step": ("pruna-v0.2-6step-upsampled", "custom_dynamic", 6),
            }
            self.assertEqual(speed.PROFILES, expected)
            self.assertEqual(set(speed.ASSETS), {profile[0] for profile in expected.values()})
            for cls in (nodes.SDMLX_KSampler, nodes.SDMLX_InpaintDetailer):
                choices = cls.INPUT_TYPES()["required"]["speed_patch"][0]
                self.assertEqual({n for n in choices if n.startswith("Qwen Image 2.1 /")}, expected.keys())
                self.assertIn("None", choices)
        else:
            self.assertEqual(len(speed.PROFILES), 10)
            self.assertEqual(len(speed.ASSETS), 6)

    def test_cross_family_rejected_before_provision(self):
        for selection in speed.PROFILES:
            with self.assertRaisesRegex(ValueError, "Qwen21"):
                nodes.normalized_speed_patch_name(selection)
            with self.assertRaisesRegex(ValueError, "2511/2512"):
                qwen_nodes.ensure_qwen_acceleration_patch(selection)
        with self.assertRaisesRegex(ValueError, "older-family"):
            speed.runtime_options("Lightning / 4-step", 4, 1, "", 1, {})

    def test_profile_validation_precedes_download(self):
        for label, (_, _, steps) in speed.PROFILES.items():
            invalid = ({"steps": 25}, {"cfg": 2}, {"negative": "blur"},
                       {"strength": 0}, {"strength": float("nan")}, {"references": 4})
            if steps is None:
                invalid = ({"steps": 0}, {"steps": 101}, {"steps": 10.5},
                           {"cfg": float("nan")}, {"cfg": 11}, {"strength": float("nan")})
            for kw in invalid:
                args = dict(selection=label, steps=steps or 10, cfg=1., negative="", strength=1., model={})
                args.update(kw)
                with mock.patch.object(speed, "ensure_asset") as provision, self.assertRaises(ValueError):
                    speed.runtime_options(**args)
                provision.assert_not_called()

    def test_duplicate_turbo_in_normal_stack_rejected(self):
        for label, (asset, _, steps) in speed.PROFILES.items():
            with mock.patch.object(speed, "ensure_asset") as provision, self.assertRaisesRegex(ValueError, "both"):
                speed.runtime_options(label, steps or 10, 1, "", 1,
                    {"loras": [{"sha256": speed.ASSETS[asset]["sha256"]}]})
            provision.assert_not_called()

    def test_public_sampler_forwards_profiles_and_none_does_not_inherit_them(self):
        _, vae = component_handles("/explicit-source")
        model = {"model_family": "qwen21", "source": "/model",
                 "transformer_checkpoint": {"path": "community"}, "loras": [{"sha256": "normal"}]}
        pos = {"model_family": "qwen21", "family": "qwen21", "prompt": "a bowl", "reference_latents": []}
        neg = {**pos, "prompt": ""}
        latent = {"samples": torch.zeros(1, 64, 4, 4)}
        sequence = [*speed.PROFILES, "None", next(iter(speed.PROFILES)), "None"]
        with mock.patch.object(speed, "ensure_asset", return_value=Path("/owned/patch.safetensors")), \
                mock.patch.object(runtime, "generate", return_value=(np.zeros((1, 64, 64, 4), np.float32),
                    np.zeros((1, 64, 4, 4), np.float32))) as generate, \
                mock.patch.object(qwen21_nodes.comfy.model_management, "unload_all_models"):
            for label in sequence:
                steps = 25 if label == "None" else speed.PROFILES[label][2] or 10
                nodes.SDMLX_KSampler().sample(model, vae, pos, neg, latent, 42, steps, 1.,
                    "euler", "simple", False, 1., "None", 1., "off", False, speed_patch_input=label)
                kw = generate.call_args.kwargs
                self.assertEqual(model["loras"], [{"sha256": "normal"}])
                self.assertEqual(kw["decode_root"], "/explicit-source")
                self.assertEqual(generate.call_args.args[6], steps)
                if label.endswith("/ standard"):
                    self.assertEqual(kw["normal_loras"][:-1], model["loras"])
                    self.assertEqual(kw["normal_loras"][-1]["sha256"], speed.ASSETS[speed.PROFILES[label][0]]["sha256"])
                    self.assertNotIn("turbo_lora_path", kw)
                    self.assertNotIn("lora_schedule", kw)
                    continue
                self.assertEqual(kw["normal_loras"], model["loras"])
                if label == "None":
                    self.assertNotIn("turbo_lora_path", kw)
                    self.assertNotIn("lora_schedule", kw)
                else:
                    asset, schedule, _ = speed.PROFILES[label]
                    self.assertEqual(kw["lora_schedule"], schedule)
                    self.assertEqual(kw["expected_turbo_sha256"], speed.ASSETS[asset]["sha256"])
                    if schedule in ("custom_fixed", "custom_dynamic"):
                        self.assertEqual([float(v) for v in kw["lora_sigmas"].split(",")],
                                         speed.ASSETS[asset]["sample_sigmas"])
                    else:
                        self.assertNotIn("lora_sigmas", kw)

    def test_sigmas_match_reference_formulas_and_have_no_terminal_stretch(self):
        for label, (asset, schedule, steps) in speed.PROFILES.items():
            if steps is None:
                continue  # standard is covered by the normal Suite schedule tests
            for width, height in ((512, 512), (1024, 1024), (1248, 832)):
                raw_nodes = ",".join(map(str, speed.ASSETS[asset].get("sample_sigmas", ())))
                got, _ = turbo.adapter_sigmas({}, schedule, steps, width, height, 1., "", raw_nodes)
                raw = ({"viggle_6step": [1,.9375,.875,.75,.5,.25],
                        "viggle_9step": [1,.9583,.9167,.875,.75,.5,.25,1/6,1/12],
                        "pruna_8step": [1,14/15,6/7,10/13,2/3,6/11,.4,2/9],
                        "custom_fixed": speed.ASSETS[asset].get("sample_sigmas"),
                        "custom_dynamic": speed.ASSETS[asset].get("sample_sigmas")})[schedule]
                # Diffusers converts supplied sigmas to float32 before shifting.
                expected = np.array(raw, np.float32 if schedule == "custom_dynamic" else np.float64)
                if schedule.startswith("viggle") or schedule == "custom_dynamic":
                    shift = np.exp(.5 + ((width//16)*(height//16)-256)*.4/(8192-256))
                    expected = shift / (shift + (1 / expected - 1))
                np.testing.assert_allclose(got, np.r_[expected, 0], atol=1e-7, rtol=0)

    def test_pruna_v02_both_profiles_have_matching_reference_and_distinct_assets(self):
        labels = ("Qwen Image 2.1 / Pruna v0.2 / 6-step",
                  "Qwen Image 2.1 / Pruna v0.2 upsampled / 6-step")
        for label in labels:
            asset, schedule, steps = speed.PROFILES[label]
            with mock.patch.object(speed, "ensure_asset", return_value=Path("/owned/pruna")):
                options = speed.runtime_options(label, 6, 1., "", 1., {})
            self.assertEqual((schedule, steps), ("custom_dynamic", 6))
            self.assertEqual(options["expected_turbo_sha256"], speed.ASSETS[asset]["sha256"])
            for width, height in ((512, 512), (1024, 1024), (2048, 2048), (1248, 832)):
                got, _ = turbo.adapter_sigmas({}, schedule, 6, width, height, 1., "", options["lora_sigmas"])
                seq = (width // 16) * (height // 16)
                mu = .5 + (seq - 256) * (.9 - .5) / (8192 - 256)
                raw = torch.tensor([1., .925, .85, .625, .375, .125], dtype=torch.float32)
                expected = np.r_[float(np.exp(mu)) / (float(np.exp(mu)) + (1 / raw.numpy() - 1)), 0.]
                np.testing.assert_allclose(got, expected, atol=1e-7, rtol=0)
        self.assertNotEqual(speed.PROFILES[labels[0]][0], speed.PROFILES[labels[1]][0])
        self.assertNotEqual(speed.ASSETS[speed.PROFILES[labels[0]][0]]["sha256"], speed.ASSETS[speed.PROFILES[labels[1]][0]]["sha256"])

    def test_pruna_v02_folded_alpha_is_not_applied_twice(self):
        from safetensors.numpy import save_file
        metadata = {"format": "pt", "scaling": "alpha folded into B",
                    "source_lora_config": json.dumps({"r": 64, "lora_alpha": 128})}
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "folded.safetensors")
            save_file({"transformer.img_in.lora_A.weight": np.ones((64, 2), np.float32),
                       "transformer.img_in.lora_B.weight": np.ones((3, 64), np.float32)}, path, metadata=metadata)
            descriptor = turbo.inspect_adapter(path)
        self.assertEqual(descriptor["target_count"], 1)
        self.assertEqual(set(descriptor["scales"].values()), {1.})

    def test_pruna_v02_curve_matches_diffusers_flow_scheduler(self):
        from diffusers import FlowMatchEulerDiscreteScheduler
        raw = [1., .925, .85, .625, .375, .125]
        for width, height in ((512, 512), (1024, 1024), (2048, 2048), (1248, 832)):
            seq = (width // 16) * (height // 16)
            mu = .5 + (seq - 256) * (.9 - .5) / (8192 - 256)
            reference = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, shift_terminal=None)
            reference.set_timesteps(sigmas=raw, mu=mu)
            actual, _ = turbo.adapter_sigmas({}, "custom_dynamic", 6, width, height, 1., "", ",".join(map(str, raw)))
            np.testing.assert_allclose(actual, reference.sigmas.numpy(), atol=1e-7, rtol=0)

    @unittest.skipIf(RELEASE_030, "Development-only Qwen patch profile")
    def test_lightning_curve_matches_reference_at_multiple_target_sizes(self):
        from diffusers import FlowMatchEulerDiscreteScheduler
        label = "Qwen Image 2.1 / LightX2V Lightning / 4-step"
        with mock.patch.object(speed, "ensure_asset", return_value=Path("/owned/lightning")):
            options = speed.runtime_options(label, 4, 1., "", 1., {}, references=3)
        self.assertEqual(options["lora_schedule"], "custom_dynamic")
        self.assertEqual(options["lora_strength"], 1.)
        for width, height in ((768, 768), (1024, 1024), (1248, 832), (832, 1248)):
            tokens = (width // 16) * (height // 16)
            mu = .5 + (tokens - 256) * .4 / (8192 - 256)
            reference = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, shift_terminal=None)
            # Author's four unshifted nodes; not inferred from the asset table.
            reference.set_timesteps(sigmas=[1., .75, .5, .25], mu=mu)
            actual, _ = turbo.adapter_sigmas({}, options["lora_schedule"], 4, width, height,
                                             1., "", options["lora_sigmas"])
            np.testing.assert_allclose(actual, reference.sigmas.numpy(), atol=1e-7, rtol=0)

    @unittest.skipIf(RELEASE_030, "Development-only Qwen patch profile")
    def test_lightning_discovers_downloaded_name_or_canonical_and_reuses_offline(self):
        import folder_paths
        asset = "lightx2v-lightning-4step"
        for filename in ("Qwen-Image-2.1-Lightning.safetensors", "pytorch_lora_weights.safetensors"):
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                name = "qwen/qwen21_turbo/" + filename
                source = root / "loras" / name
                source.parent.mkdir(parents=True)
                source.write_bytes(b"lightning local fixture")
                spec = dict(speed.ASSETS[asset], bytes=source.stat().st_size,
                            sha256=hashlib.sha256(source.read_bytes()).hexdigest())
                # An unrelated generic filename must not shadow the explicit alias.
                wrong = root / "unrelated.safetensors"
                wrong.write_bytes(b"unrelated adapter")
                names = {"unrelated/" + spec["file"]: str(wrong), name: str(source)}
                with mock.patch.dict(speed.ASSETS, {asset: spec}), \
                     mock.patch.object(folder_paths, "get_filename_list", return_value=list(names)) as discover, \
                     mock.patch.object(folder_paths, "get_full_path", side_effect=lambda kind, key: names[key]), \
                     mock.patch("huggingface_hub.hf_hub_download") as download, \
                     mock.patch.object(speed.shutil, "disk_usage", return_value=SimpleNamespace(free=10**12)):
                    target = speed.ensure_asset(asset, root / "packages")
                    self.assertEqual(target.read_bytes(), source.read_bytes())
                    self.assertFalse(target.is_symlink())
                    self.assertEqual(target.stat().st_nlink, 1)
                    self.assertNotEqual(target.stat().st_ino, source.stat().st_ino)
                    source.unlink()
                    discover.reset_mock()
                    self.assertEqual(speed.ensure_asset(asset, root / "packages"), target)
                    discover.assert_not_called()
                    download.assert_not_called()

    @unittest.skipIf(RELEASE_030, "Development-only Qwen patch profile")
    def test_lightning_unrelated_generic_filename_does_not_block_pinned_download(self):
        import folder_paths
        asset = "lightx2v-lightning-4step"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            content = b"lightning"
            source = root / "pytorch_lora_weights.safetensors"
            source.write_bytes(b"unrelated")  # Same byte count, different hash.
            spec = dict(speed.ASSETS[asset], bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
            def download(**kwargs):
                self.assertEqual((kwargs["repo_id"], kwargs["revision"], kwargs["filename"]),
                                 (spec["repo"], spec["revision"], spec["file"]))
                path = Path(kwargs["local_dir"]) / kwargs["filename"]
                path.write_bytes(content)
                return str(path)
            with mock.patch.dict(speed.ASSETS, {asset: spec}), \
                 mock.patch.object(folder_paths, "get_filename_list", return_value=["unrelated/" + source.name]), \
                 mock.patch.object(folder_paths, "get_full_path", return_value=str(source)), \
                 mock.patch("huggingface_hub.hf_hub_download", side_effect=download) as get, \
                 mock.patch.object(speed.shutil, "disk_usage", return_value=SimpleNamespace(free=10**12)):
                target = speed.ensure_asset(asset, root / "packages")
                self.assertEqual(target.read_bytes(), content)
                get.assert_called_once()
                self.assertEqual(source.read_bytes(), b"unrelated")

    @unittest.skipIf(RELEASE_030, "Development-only Qwen patch profile")
    def test_lightning_wrong_alias_content_never_downloads_or_publishes(self):
        asset = "lightx2v-lightning-4step"
        for content in (b"truncated", b"incorrect"):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root / "Qwen-Image-2.1-Lightning.safetensors"
                source.write_bytes(content)
                spec = dict(speed.ASSETS[asset], bytes=9 if content == b"incorrect" else 100,
                            sha256=hashlib.sha256(b"different").hexdigest())
                with mock.patch.dict(speed.ASSETS, {asset: spec}), \
                     mock.patch.object(speed, "_local_source", return_value=source) as discover, \
                     mock.patch("huggingface_hub.hf_hub_download") as download, \
                     mock.patch.object(speed.shutil, "disk_usage", return_value=SimpleNamespace(free=10**12)):
                    with self.assertRaises(ValueError):
                        speed.ensure_asset(asset, root / "packages")
                    discover.assert_called_once_with(source.name)
                    download.assert_not_called()
                    self.assertFalse(any(p.is_dir() for p in (root / "packages").iterdir()))

    def test_remote_assets_pinned_download_and_owned_offline_reuse(self):
        assets = ["pruna-v0.2-6step", "pruna-v0.2-6step-upsampled"]
        if not RELEASE_030:
            assets.append("lightx2v-lightning-4step")
        for asset in assets:
            with self.subTest(asset=asset), tempfile.TemporaryDirectory() as tmp:
                content = ("fixture-" + asset).encode()
                spec = dict(speed.ASSETS[asset], bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
                downloaded_bytes = bytes(len(content))
                def download(**kwargs):
                    self.assertEqual((kwargs["repo_id"], kwargs["revision"], kwargs["filename"]),
                                     (spec["repo"], spec["revision"], spec["file"]))
                    path = Path(kwargs["local_dir"]) / kwargs["filename"]
                    path.write_bytes(downloaded_bytes)
                    return str(path)
                with mock.patch.dict(speed.ASSETS, {asset: spec}), \
                     mock.patch.object(speed, "_local_source", return_value=None), \
                     mock.patch("huggingface_hub.hf_hub_download", side_effect=download) as get, \
                     mock.patch.object(speed.shutil, "disk_usage", return_value=SimpleNamespace(free=10**12)):
                    with self.assertRaisesRegex(ValueError, "differs from the pinned version"):
                        speed.ensure_asset(asset, tmp)
                    self.assertFalse(any(p.is_dir() for p in Path(tmp).iterdir()))
                    downloaded_bytes = content
                    get.reset_mock()
                    path = speed.ensure_asset(asset, tmp)
                    self.assertEqual(path.read_bytes(), content)
                    self.assertFalse(path.is_symlink())
                    self.assertEqual(speed.ensure_asset(asset, tmp), path)
                    self.assertEqual(get.call_count, 1)

    @unittest.skipIf(RELEASE_030, "Development-only Qwen patch profile")
    def test_standard_uses_normal_lora_contract_and_does_not_mutate_model(self):
        for label, (asset, schedule, _) in speed.PROFILES.items():
            if schedule == "comfy_simple":
                with self.subTest(label=label):
                    self.check_standard_normal_lora(label, asset)

    def check_standard_normal_lora(self, label, asset):
        entry = {"path": "/owned/viggle", "name": label,
                 "sha256": speed.ASSETS[asset]["sha256"], "strength_model": .8}
        model = {"model_family": "qwen21", "loras": [{"sha256": "style"}]}
        for steps in (1, 6, 9, 10, 25, 100):
            with mock.patch.object(speed, "ensure_asset", return_value=Path(entry["path"])):
                options = speed.runtime_options(label, steps, 2., "blur", .8, model, references=4)
            self.assertEqual(options, {"normal_loras": [*model["loras"], entry]})
        self.assertEqual(model["loras"], [{"sha256": "style"}])
        with mock.patch.object(turbo, "inspect_adapter", return_value=entry):
            manual = qwen21_nodes.append_lora(model, entry["path"], .8, label)
        self.assertEqual(options["normal_loras"], manual["loras"])

    def test_mixed_tail_keeps_normal_lora_and_clears_prefix(self):
        base = nn.Linear(4, 3, bias=False)
        a, b = mx.ones((2, 4)), mx.ones((3, 2))
        wrapper = turbo.UnmergedLinear(base, a, b, 1.)
        wrapper.extra_adapters.append(turbo.AdapterBranch(a, b, .25))
        model = SimpleNamespace(layer=wrapper)
        caches = [{"layers": ["old"]}, None]
        self.assertEqual(turbo.switch_to_base_tail(model, {"source": "layer"}, caches), 1)
        x = mx.ones((1, 4))
        np.testing.assert_allclose(np.array(wrapper(x)), np.array(base(x) + ((x @ a.T) @ b.T)*.25), atol=1e-6)
        self.assertEqual(caches, [{}, None])

    def test_pinned_asset_is_owned_and_works_after_source_removal(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "original.safetensors"
            source.write_bytes(b"owned fixture")
            spec = dict(speed.ASSETS["pruna-v0.2-6step"], bytes=source.stat().st_size,
                        sha256=hashlib.sha256(source.read_bytes()).hexdigest())
            with mock.patch.dict(speed.ASSETS, {"pruna-v0.2-6step": spec}), \
                    mock.patch.object(speed, "_local_source", return_value=source), \
                    mock.patch.object(speed.shutil, "disk_usage", return_value=SimpleNamespace(free=10**12)):
                target = speed.ensure_asset("pruna-v0.2-6step", root / "packages")
                self.assertFalse(target.is_symlink())
                self.assertEqual(target.stat().st_nlink, 1)
                self.assertNotEqual(target.stat().st_ino, source.stat().st_ino)
                source.unlink()
                self.assertEqual(speed.ensure_asset("pruna-v0.2-6step", root / "packages"), target)
                target.write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "truncated"):
                    speed.ensure_asset("pruna-v0.2-6step", root / "packages")

    def test_failed_install_never_publishes_package(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "bad.safetensors"
            source.write_bytes(b"bad")
            with mock.patch.object(speed, "_local_source", return_value=source), \
                    mock.patch.object(speed.shutil, "disk_usage", return_value=SimpleNamespace(free=10**12)):
                with self.assertRaises(ValueError):
                    speed.ensure_asset("pruna-v0.2-6step", root / "packages")
                self.assertFalse(list((root / "packages").glob("*.sdmlxpatch")))
                self.assertFalse(any(p.is_dir() for p in (root / "packages").iterdir()))

    @unittest.skipIf(RELEASE_030, "Development-only Qwen patch profile")
    def test_missing_asset_download_is_pinned_and_then_offline(self):
        with tempfile.TemporaryDirectory() as temp:
            content = b"download fixture"
            spec = dict(speed.ASSETS["pruna-v0.1-8step"], bytes=len(content),
                        sha256=hashlib.sha256(content).hexdigest())
            def download(**kwargs):
                self.assertEqual(kwargs["repo_id"], spec["repo"])
                self.assertEqual(kwargs["revision"], spec["revision"])
                path = Path(kwargs["local_dir"]) / kwargs["filename"]
                path.write_bytes(content)
                return str(path)
            with mock.patch.dict(speed.ASSETS, {"pruna-v0.1-8step": spec}), \
                    mock.patch.object(speed, "_local_source", return_value=None), \
                    mock.patch("huggingface_hub.hf_hub_download", side_effect=download) as get, \
                    mock.patch.object(speed.shutil, "disk_usage", return_value=SimpleNamespace(free=10**12)):
                path = speed.ensure_asset("pruna-v0.1-8step", temp)
                self.assertEqual(path.read_bytes(), content)
                self.assertEqual(speed.ensure_asset("pruna-v0.1-8step", temp), path)
                self.assertEqual(get.call_count, 1)

    @unittest.skipIf(RELEASE_030, "0.3.0 distributes the pinned r128 extraction")
    def test_qwen_local_only_missing_never_downloads_or_publishes(self):
        with tempfile.TemporaryDirectory() as temp, \
                mock.patch.object(speed, "_local_source", return_value=None), \
                mock.patch("huggingface_hub.hf_hub_download") as download:
            with self.assertRaisesRegex(ValueError, "requires the installed LoRA"):
                speed.ensure_asset("qwen-turbo-r128", temp)
            download.assert_not_called()
            self.assertFalse(any(p.is_dir() for p in Path(temp).iterdir()))

    @unittest.skipIf(RELEASE_030, "0.3.0 uses the published r128 manifest")
    def test_qwen_local_only_owned_copy_reuses_without_original(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "qwen21-turbo-r128-comfy.safetensors"
            source.write_bytes(b"qwen local extraction fixture")
            spec = dict(speed.ASSETS["qwen-turbo-r128"], bytes=source.stat().st_size,
                        sha256=hashlib.sha256(source.read_bytes()).hexdigest())
            with mock.patch.dict(speed.ASSETS, {"qwen-turbo-r128": spec}), \
                    mock.patch.object(speed, "_local_source", return_value=source) as discover, \
                    mock.patch("huggingface_hub.hf_hub_download") as download, \
                    mock.patch.object(speed.shutil, "disk_usage", return_value=SimpleNamespace(free=10**12)):
                path = speed.ensure_asset("qwen-turbo-r128", root / "packages")
                self.assertFalse(path.is_symlink())
                self.assertEqual(path.stat().st_nlink, 1)
                self.assertNotEqual(path.stat().st_ino, source.stat().st_ino)
                self.assertEqual(json.loads((path.parent / "manifest.json").read_text())["sample_sigmas"],
                                 spec["sample_sigmas"])
                source.unlink()
                discover.return_value = None
                self.assertEqual(speed.ensure_asset("qwen-turbo-r128", root / "packages"), path)
                self.assertEqual(discover.call_count, 1)
                download.assert_not_called()

    @unittest.skipUnless(RELEASE_030, "0.3.0 r128 distribution")
    def test_turbo_pinned_distribution_integrity_install_and_offline_reuse(self):
        asset = "qwen-turbo-r128"
        published = speed.distribution_source(asset)
        folder = "Qwen-Image-2.1-qwen-turbo-r128.sdmlxpatch"
        self.assertEqual(published, {
            "repo_id": "elef4nt/sdmlx-acceleration-patches",
            "revision": "2a4d689a856ce4eb1798586acaea3fc48040518a",
            "filename": folder + "/patch.safetensors",
        })
        payload = b"test weights"
        spec = dict(speed.ASSETS[asset], bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dist = json.loads(speed.DISTRIBUTION_FILE.read_text())
            dist["assets"][asset].update(bytes=spec["bytes"], sha256=spec["sha256"])
            fixture = root / "distribution.json"
            fixture.write_text(json.dumps(dist))
            files = {"patch.safetensors": b"x" * len(payload), "LICENSE": b"license", "NOTICE": b"notice"}

            def download(repo_id, revision, filename, local_dir):
                self.assertEqual((repo_id, revision), (published["repo_id"], published["revision"]))
                relative = Path(filename)
                self.assertEqual(relative.parent.as_posix(), folder)
                path = Path(local_dir) / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(files[relative.name])
                return path

            with mock.patch.dict(speed.ASSETS, {asset: spec}), mock.patch.object(speed, "DISTRIBUTION_FILE", fixture), \
                    mock.patch.object(speed, "_local_source", return_value=None), \
                    mock.patch("huggingface_hub.hf_hub_download", side_effect=download) as get:
                packages = root / "packages"
                with self.assertRaisesRegex(ValueError, "differs from the pinned version"):
                    speed.ensure_asset(asset, packages)
                self.assertFalse(any(p.is_dir() for p in packages.iterdir()))
                files["patch.safetensors"] = payload
                get.reset_mock()
                path = speed.ensure_asset(asset, packages)
                self.assertEqual(get.call_count, 3)
                for filename, data in files.items():
                    self.assertEqual((path.parent / filename).read_bytes(), data)
                get.side_effect = AssertionError("offline reuse attempted a download")
                self.assertEqual(speed.ensure_asset(asset, packages), path)

    def test_qwen_runtime_grid_is_official_fixed_not_standard_shifted(self):
        label = "Qwen Image 2.1 / Qwen Turbo r128 / 8-step"
        with mock.patch.object(speed, "ensure_asset", return_value=Path("/owned/qwen")):
            opts = speed.runtime_options(label, 8, 1., "", 1., {})
        for width, height in ((512, 512), (1024, 1024), (1248, 832)):
            got, route = turbo.adapter_sigmas({}, opts["lora_schedule"], 8, width, height,
                                             1., "", opts["lora_sigmas"])
            self.assertEqual(route, "custom_fixed")
            np.testing.assert_array_equal(got, np.array(
                [1,.978453,.95418,.926626,.89508,.845148,.704534,.414568,0], np.float32))
