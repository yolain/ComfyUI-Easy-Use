import importlib.util
import itertools
import sys
import types
import unittest
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path


LOGIC_PATH = Path(__file__).parents[1] / "py" / "nodes" / "logic.py"


@contextmanager
def installed_modules(modules):
    added = []
    for name, module in modules.items():
        if name not in sys.modules:
            added.append(name)
        sys.modules[name] = module
    try:
        yield
    finally:
        for name in added:
            sys.modules.pop(name, None)


def load_module(name, path, package=None):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    if package is not None:
        module.__package__ = package
    spec.loader.exec_module(module)
    return module


def make_package(name, **attrs):
    package = types.ModuleType(name)
    package.__path__ = []
    for key, value in attrs.items():
        setattr(package, key, value)
    return package


def logic_stubs():
    noop = lambda *args, **kwargs: None
    io = types.SimpleNamespace(ComfyNode=object, NodeOutput=lambda *outputs, **kwargs: outputs)
    comfy = make_package("comfy")
    comfy.utils = make_package("comfy.utils")
    comfy.sdxl_clip = make_package(
        "comfy.sdxl_clip", SDXLClipModel=object, SDXLRefinerClipModel=object, SDXLClipG=object
    )
    return {
        "nodes": make_package(
            "nodes", PreviewImage=object, SaveImage=object, NODE_CLASS_MAPPINGS={}, MAX_RESOLUTION=16384
        ),
        "comfy": comfy,
        "comfy.utils": comfy.utils,
        "comfy.sdxl_clip": comfy.sdxl_clip,
        "folder_paths": make_package("folder_paths"),
        "comfy_api": make_package("comfy_api"),
        "comfy_api.latest": make_package("comfy_api.latest", io=io),
        "fake_py": make_package("fake_py"),
        "fake_py.nodes": make_package("fake_py.nodes"),
        "fake_py.libs": make_package("fake_py.libs"),
        "fake_py.config": make_package("fake_py.config", BASE_RESOLUTIONS=[]),
        "fake_py.libs.utils": make_package(
            "fake_py.libs.utils",
            AlwaysEqualProxy=str,
            ByPassTypeTuple=tuple,
            cleanGPUUsedForce=noop,
            compare_revision=noop,
        ),
        "fake_py.libs.cache": make_package("fake_py.libs.cache", cache={}, update_cache=noop, remove_cache=noop),
        "fake_py.libs.log": make_package("fake_py.libs.log", log_node_info=noop, log_node_warn=noop),
        "fake_py.libs.math": make_package("fake_py.libs.math", evaluate_formula=noop),
        "fake_py.libs.path_utils": make_package("fake_py.libs.path_utils", resolve_output_file_path=noop),
    }


class RangeNodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with installed_modules(logic_stubs()):
            cls.logic = load_module("fake_py.nodes.logic", LOGIC_PATH, package="fake_py.nodes")

    def int_range(self, start, stop, step, end_mode):
        ranges, _ = self.logic.RangeInt.execute(["step"], [start], [stop], [step], [0], [end_mode])
        return ranges

    def float_range(self, start, stop, step, end_mode):
        ranges, _ = self.logic.RangeFloat.execute(["step"], [start], [stop], [step], [1], [end_mode])
        return ranges

    def test_int_step_inclusive_end(self):
        for args, expected in (
            ((5, 1, -1, "Inclusive"), [5, 4, 3, 2, 1]),
            ((10, 0, -3, "Inclusive"), [10, 7, 4, 1]),
            ((1, 5, 1, "Inclusive"), [1, 2, 3, 4, 5]),
            ((0, 10, 3, "Inclusive"), [0, 3, 6, 9]),
            ((5, 1, -1, "Exclusive"), [5, 4, 3, 2]),
            ((3, 7, 0, "Inclusive"), [3]),
        ):
            with self.subTest(args=args):
                self.assertEqual(self.int_range(*args), expected)

    def test_float_step_inclusive_end_does_not_pass_stop(self):
        for args, expected in (
            ((0.0, 1.0, 0.3, "Inclusive"), [0.0, 0.3, 0.6, 0.9]),
            ((1.0, 0.0, -0.3, "Inclusive"), [1.0, 0.7, 0.4, 0.1]),
            ((0.0, 1.0, 0.25, "Inclusive"), [0.0, 0.25, 0.5, 0.75, 1.0]),
            ((1.0, 0.0, -0.25, "Inclusive"), [1.0, 0.75, 0.5, 0.25, 0.0]),
            ((0.0, 1.0, 0.25, "Exclusive"), [0.0, 0.25, 0.5, 0.75]),
        ):
            with self.subTest(args=args):
                self.assertEqual(self.float_range(*args), expected)

    def test_float_zero_step_yields_start_once(self):
        for start, stop, inclusive in ((Decimal(1), Decimal(0), True), (Decimal(0), Decimal(1), False)):
            with self.subTest(start=start, stop=stop, inclusive=inclusive):
                values = self.logic.RangeFloat._decimal_range("step", start, stop, Decimal(0), 1, inclusive)
                self.assertEqual(list(itertools.islice(values, 5)), [float(start)])


if __name__ == "__main__":
    unittest.main()
