import importlib.util
import sys
import types
import unittest
from pathlib import Path

WILDCARDS_PATH = Path(__file__).resolve().parents[1] / "py" / "libs" / "wildcards.py"


def load_wildcards():
    stubs = {
        "folder_paths": types.ModuleType("folder_paths"),
        "easyuse_wildcards_pkg": types.ModuleType("easyuse_wildcards_pkg"),
        "easyuse_wildcards_pkg.log": types.ModuleType("easyuse_wildcards_pkg.log"),
    }
    stubs["easyuse_wildcards_pkg"].__path__ = []
    stubs["easyuse_wildcards_pkg.log"].log_node_info = lambda *args, **kwargs: None
    added = [name for name in stubs if name not in sys.modules]
    sys.modules.update({name: stubs[name] for name in added})
    try:
        spec = importlib.util.spec_from_file_location(
            "easyuse_wildcards_pkg.wildcards", WILDCARDS_PATH
        )
        module = importlib.util.module_from_spec(spec)
        module.__package__ = "easyuse_wildcards_pkg"
        spec.loader.exec_module(module)
        return module
    finally:
        for name in added:
            sys.modules.pop(name, None)


wildcards = load_wildcards()


class WildcardSelectCountTests(unittest.TestCase):
    def test_fixed_count_selects_that_many_options(self):
        for seed in range(20):
            with self.subTest(seed=seed):
                result = wildcards.process("{2$$a|b|c}", seed=seed)
                parts = result.split(" ")
                self.assertEqual(len(parts), 2)
                self.assertEqual(len(set(parts)), 2)
                self.assertTrue(set(parts) <= {"a", "b", "c"})

    def test_fixed_count_with_separator(self):
        result = wildcards.process("{3$$, $$a|b|c}", seed=0)
        self.assertEqual(sorted(result.split(", ")), ["a", "b", "c"])

    def test_range_count_still_works(self):
        for seed in range(20):
            with self.subTest(seed=seed):
                parts = wildcards.process("{1-2$$a|b|c}", seed=seed).split(" ")
                self.assertIn(len(parts), (1, 2))


if __name__ == "__main__":
    unittest.main()
