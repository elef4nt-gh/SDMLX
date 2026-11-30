"""Lightweight exact class contract; no model imports or execution."""
import ast
from pathlib import Path
import unittest

tree = ast.parse((Path(__file__).parents[1] / "nodes.py").read_text())
classes = [n for n in tree.body if isinstance(n, ast.ClassDef)
           and n.name in {"SDMLX_LoadPrompt", "SDMLX_PromptSlotSwitcher"}]
namespace = {}
exec(compile(ast.Module(body=classes, type_ignores=[]), "nodes.py", "exec"), namespace)


class PromptTests(unittest.TestCase):
    def test_ten_slots_exact_text_and_empty(self):
        cls = namespace["SDMLX_LoadPrompt"]
        schema = cls.INPUT_TYPES()["required"]
        self.assertEqual(schema["prompt"][0], list(map(str, range(1, 11))))
        self.assertEqual(len(schema), 11)
        values = {f"prompt_{i}": f"  prompt {i}\n子  " for i in range(1, 11)}
        for i in range(1, 11):
            self.assertEqual(cls().load_prompt(str(i), **values), (values[f"prompt_{i}"],))
        values["prompt_10"] = ""
        self.assertEqual(cls().load_prompt("10", **values), ("",))
        with self.assertRaises(ValueError):
            cls().load_prompt("11", **values)

    def test_existing_switcher_unchanged(self):
        cls = namespace["SDMLX_PromptSlotSwitcher"]
        self.assertEqual(cls.INPUT_TYPES()["required"]["slot"][1]["max"], 5)
        self.assertEqual(cls().switch_prompt(3, "a", "b", "c", "d", "e"), ("c",))


if __name__ == "__main__":
    unittest.main()
