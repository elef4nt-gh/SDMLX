"""Version and publish-ignore consistency; reads text files only."""
from fnmatch import fnmatch
from pathlib import Path
import ast
import tomllib
import unittest

from .. import nodes


ROOT = Path(nodes.__file__).resolve().parent
BACKUP_PATTERNS = ("*.bak-*", "*.before-*", "*.pre-*20[0-9][0-9]*", ".tracking")
BACKUP_HEADER = "# Local backups and install bookkeeping (never publish)"


def fallback_versions():
    tree = ast.parse((ROOT / "__init__.py").read_text(encoding="utf-8"))
    return [
        node.value.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "SDMLX_VERSION" for target in node.targets)
        and isinstance(node.value, ast.Constant)
    ]


def ignore_patterns(name):
    lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


class ReleaseHygieneTests(unittest.TestCase):
    def test_versions_match_everywhere(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        version = project["project"]["version"]
        self.assertEqual(nodes.SDMLX_VERSION, version)
        self.assertEqual(fallback_versions(), [version])

    def test_backup_block_present_in_both_ignore_files(self):
        for name in (".gitignore", ".comfyignore"):
            with self.subTest(name=name):
                self.assertIn(BACKUP_HEADER, (ROOT / name).read_text(encoding="utf-8"))
                patterns = ignore_patterns(name)
                for pattern in BACKUP_PATTERNS:
                    self.assertIn(pattern, patterns)

    def test_backup_patterns_spare_regular_project_files(self):
        def ignored(filename):
            return any(fnmatch(filename, pattern) for pattern in BACKUP_PATTERNS)

        for filename in (
            "nodes.py.bak-20261016",
            "__init__.py.before-krea",
            "nodes.py.pre-2026-10-16",
            "flux_nodes.py.pre-20261011-1200",
            ".tracking",
        ):
            with self.subTest(filename=filename):
                self.assertTrue(ignored(filename))
        for filename in (".pre-commit-config.yaml", "nodes.py", "pyproject.toml", "preview.js"):
            with self.subTest(filename=filename):
                self.assertFalse(ignored(filename))


if __name__ == "__main__":
    unittest.main()
