"""Registration contract for the curated 0.3.0 package, including its non-MLX catalog."""
import contextlib
import importlib
import importlib.abc
import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from .release_scope import RELEASE_030, LTX_FACEID, QWEN_PROMPT
from .. import nodes

package = importlib.import_module(__package__.rsplit(".", 1)[0])
ROOT = Path(package.__file__).resolve().parent
MOSS_CATEGORIES = {
    "SDMLX_MOSSAnyPaintPrepare": "MOSS/AnyPaint",
    "SDMLX_MOSSAnyPaintEncode": "MOSS/AnyPaint",
    "SDMLX_MOSSAnyPaintModelPatch": "MOSS/AnyPaint",
    "SDMLX_MOSSRegionalLoraLoader": "SDMLX/Loaders",
}
TEMPLATES = {
    "Z_Image_Turbo_Standard",
    "Krea_2_Turbo_Standard", "LTX_2_3_dev", "LTX_2_3_custom_dev",
    "LTX_2_3_distilled", "LTX_2_3_custom_distilled", "LTX_2_5_Native_Distilled_Standard",
    "MOSS_SFT_BF16_Standard", "MOSS_DMD8_BF16_Standard", "Qwen_Image_2_1_Standard",
    "Qwen_Image_2_1_Turbo_r128_8_Step", "Qwen_Image_2_1_Pruna_v0_2_6_Step",
    "Qwen_Image_2_1_Pruna_v0_2_Upsampled_6_Step",
}


@unittest.skipUnless(RELEASE_030, "Curated 0.3.0 release package")
class ReleaseRegistrationTests(unittest.TestCase):
    def test_real_and_non_mlx_catalogs(self):
        alias = "_sdmlx_rc_without_mlx"

        class MissingMLX(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == alias + ".nodes":
                    raise ModuleNotFoundError("No module named mlx", name="mlx")

        spec = importlib.util.spec_from_file_location(alias, ROOT / "__init__.py",
                                                       submodule_search_locations=[str(ROOT)])
        fallback = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {alias: fallback}), patch.object(sys, "meta_path", [MissingMLX(), *sys.meta_path]):
            spec.loader.exec_module(fallback)
        classes = package.NODE_CLASS_MAPPINGS
        self.assertFalse(package._FAMILY_IMPORT_ERRORS)
        self.assertEqual(len(classes), 70)
        self.assertEqual(classes.keys(), fallback.NODE_CLASS_MAPPINGS.keys())
        self.assertEqual(classes.keys(), package.NODE_DISPLAY_NAME_MAPPINGS.keys())
        self.assertEqual(package.NODE_DISPLAY_NAME_MAPPINGS, fallback.NODE_DISPLAY_NAME_MAPPINGS)
        self.assertTrue((LTX_FACEID | {QWEN_PROMPT}).isdisjoint(classes))
        self.assertFalse(any("Lab" in name or "MSR" in name for name in classes))
        self.assertLessEqual(MOSS_CATEGORIES.keys(), classes.keys())
        for name, cls in classes.items():
            with self.subTest(node=name):
                category = cls.define_schema().category if hasattr(cls, "define_schema") else cls.CATEGORY
                self.assertEqual(category, fallback.NODE_CLASS_MAPPINGS[name].CATEGORY)
                if name in MOSS_CATEGORIES:
                    self.assertEqual(category, MOSS_CATEGORIES[name])

    def test_each_family_fails_in_isolation(self):
        real_import = importlib.import_module
        for label, module in package._FAMILY_MODULES:
            with self.subTest(family=label):
                def fail_one(name, owner=None):
                    if name == "." + module:
                        raise ImportError("injected family failure")
                    return real_import(name, owner)

                classes = dict(nodes.NODE_CLASS_MAPPINGS)
                names = dict(nodes.NODE_DISPLAY_NAME_MAPPINGS)
                expected_classes, expected_names = classes.copy(), names.copy()
                for _, other in package._FAMILY_MODULES:
                    if other != module:
                        healthy = real_import("." + other, package.__name__)
                        expected_classes.update(healthy.NODE_CLASS_MAPPINGS)
                        expected_names.update(healthy.NODE_DISPLAY_NAME_MAPPINGS)
                with patch.object(importlib, "import_module", side_effect=fail_one), \
                        patch.dict(package._FAMILY_IMPORT_ERRORS, clear=True), contextlib.redirect_stdout(io.StringIO()):
                    package._register_families(classes, names)
                    self.assertEqual(set(package._FAMILY_IMPORT_ERRORS), {label})
                self.assertEqual(classes, expected_classes)
                self.assertEqual(names, expected_names)

    def test_shipped_templates_use_registered_nodes(self):
        paths = sorted((ROOT / "example_workflows").glob("*.json"))
        self.assertEqual({p.stem for p in paths}, TEMPLATES)
        for path in paths:
            with self.subTest(template=path.stem):
                graph = json.loads(path.read_text(encoding="utf-8"))
                used = {n["type"] for n in graph["nodes"] if n["type"].startswith("SDMLX")}
                self.assertTrue(used)
                self.assertLessEqual(used, package.NODE_CLASS_MAPPINGS.keys())
