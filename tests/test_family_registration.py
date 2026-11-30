"""Node registration isolation between families; imports modules only, no weights."""
import contextlib
import importlib
import io
import unittest
from unittest import mock

from .release_scope import RELEASE_030, QWEN_PROMPT
from .. import nodes

package = importlib.import_module(__package__.rsplit(".", 1)[0])


PROMPT_MODULES = () if RELEASE_030 else ("qwen21_prompt",)
FAMILY_MODULES = (
    "flux_nodes",
    "flux2_nodes",
    "qwen_nodes",
    "qwen21_nodes",
    *PROMPT_MODULES,
    "ltx2_nodes",
    "video_nodes",
    "krea2_reference_nodes",
)


def expected_full_mappings():
    classes = dict(nodes.NODE_CLASS_MAPPINGS)
    names = dict(nodes.NODE_DISPLAY_NAME_MAPPINGS)
    for module_name in FAMILY_MODULES:
        module = importlib.import_module(f"..{module_name}", __package__)
        family_classes, family_names = package._family_mappings(module_name, module)
        classes.update(family_classes)
        names.update(family_names)
    for _, module_name in package._OPTIONAL_LAB_MODULES:
        from pathlib import Path
        if Path(package.__file__).with_name(module_name + '.py').is_file():
            module = importlib.import_module(f"..{module_name}", __package__)
            classes.update(module.NODE_CLASS_MAPPINGS)
            names.update(module.NODE_DISPLAY_NAME_MAPPINGS)
    return classes, names


class FamilyRegistrationTests(unittest.TestCase):
    def test_family_order_is_unchanged(self):
        self.assertEqual(tuple(name for _, name in package._FAMILY_MODULES), FAMILY_MODULES)

    def test_all_families_register_identically_to_single_merge(self):
        classes, names = expected_full_mappings()
        self.assertEqual(package._FAMILY_IMPORT_ERRORS, {})
        self.assertEqual(list(package.NODE_CLASS_MAPPINGS.items()), list(classes.items()))
        self.assertEqual(list(package.NODE_DISPLAY_NAME_MAPPINGS.items()), list(names.items()))
        self.assertEqual(QWEN_PROMPT in package.NODE_CLASS_MAPPINGS, not RELEASE_030)

    def test_failing_family_hides_only_that_family(self):
        real_import = importlib.import_module

        def failing_import(name, package_name=None):
            if name == ".qwen21_nodes":
                raise ModuleNotFoundError("No module named 'comfy_api.latest'", name="comfy_api.latest")
            return real_import(name, package_name)

        classes = dict(nodes.NODE_CLASS_MAPPINGS)
        names = dict(nodes.NODE_DISPLAY_NAME_MAPPINGS)
        qwen21 = real_import("..qwen21_nodes", __package__)
        flux = real_import("..flux_nodes", __package__)
        output = io.StringIO()
        with mock.patch.dict(package._FAMILY_IMPORT_ERRORS, clear=True), \
                mock.patch.object(importlib, "import_module", side_effect=failing_import), \
                contextlib.redirect_stdout(output):
            package._register_families(classes, names)
            errors = dict(package._FAMILY_IMPORT_ERRORS)

        self.assertEqual(list(errors), ["Qwen Image 2.1"])
        self.assertIn("SDMLX: Qwen Image 2.1 nodes disabled", output.getvalue())
        self.assertIn("comfy_api.latest", output.getvalue())
        for core_name in ("SDMLX_KSampler", "SDMLX_CheckpointLoader", "SDMLX_VAEDecode"):
            self.assertIn(core_name, classes)
        for family_name in flux.NODE_CLASS_MAPPINGS:
            self.assertIn(family_name, classes)
        for family_name in qwen21.NODE_CLASS_MAPPINGS:
            if family_name not in nodes.NODE_CLASS_MAPPINGS:
                self.assertNotIn(family_name, classes)
        self.assertIn("SDMLXLTX2Sampler", classes)
        self.assertEqual(QWEN_PROMPT in classes, not RELEASE_030)

    def test_non_import_errors_are_also_isolated(self):
        real_import = importlib.import_module

        def failing_import(name, package_name=None):
            if name == ".video_nodes":
                raise RuntimeError("broken module body")
            return real_import(name, package_name)

        classes, names = {}, {}
        with mock.patch.dict(package._FAMILY_IMPORT_ERRORS, clear=True), \
                mock.patch.object(importlib, "import_module", side_effect=failing_import), \
                contextlib.redirect_stdout(io.StringIO()):
            package._register_families(classes, names)
            errors = dict(package._FAMILY_IMPORT_ERRORS)

        self.assertEqual(list(errors), ["Video"])
        self.assertIn("SDMLXLTX2Sampler", classes)
        self.assertEqual(QWEN_PROMPT in classes, not RELEASE_030)


if __name__ == "__main__":
    unittest.main()
