import importlib.util
import sys
import types
import unittest
from contextlib import contextmanager
from pathlib import Path

import torch


PLUGIN_ROOT = Path(__file__).resolve().parents[1]
SAMPLER_PATH = PLUGIN_ROOT / "py" / "libs" / "sampler.py"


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


def make_package(name, **attrs):
    package = types.ModuleType(name)
    package.__path__ = []
    for key, value in attrs.items():
        setattr(package, key, value)
    return package


def load_sampler_module(fix_calls):
    def fix_empty_latent_channels(
        model,
        latent_image,
        downscale_ratio_spacial=None,
        downscale_ratio_temporal=None,
    ):
        fix_calls.append(
            {
                "model": model,
                "spatial": downscale_ratio_spacial,
                "temporal": downscale_ratio_temporal,
                "shape": tuple(latent_image.shape),
            }
        )
        return latent_image

    def add_model_patch(model):
        pass

    model_management = types.ModuleType("comfy.model_management")
    model_management.get_torch_device = lambda: "cpu"
    model_management.intermediate_device = lambda: "cpu"

    sample_module = types.ModuleType("comfy.sample")
    sample_module.fix_empty_latent_channels = fix_empty_latent_channels
    sample_module.sample = lambda *args, **kwargs: kwargs.get("latent_image", args[7])

    comfy_samplers = types.ModuleType("comfy.samplers")
    comfy_samplers.sample = lambda *args, **kwargs: kwargs.get("latent_image")

    comfy_utils = types.ModuleType("comfy.utils")
    comfy_utils.ProgressBar = lambda steps: types.SimpleNamespace(
        update_absolute=lambda *a, **k: None
    )
    comfy_utils.PROGRESS_BAR_ENABLED = False

    comfy = make_package(
        "comfy",
        model_management=model_management,
        sample=sample_module,
        samplers=comfy_samplers,
        utils=comfy_utils,
    )

    latent_preview_module = types.ModuleType("latent_preview")
    latent_preview_module.get_previewer = lambda *args, **kwargs: False

    brushnet_patch = types.ModuleType("py.modules.brushnet.model_patch")
    brushnet_patch.add_model_patch = add_model_patch

    py_pkg = make_package("py")
    py_modules = make_package("py.modules")
    py_brushnet = make_package("py.modules.brushnet")

    nodes_module = types.ModuleType("nodes")
    nodes_module.MAX_RESOLUTION = 8192

    stubs = {
        "comfy": comfy,
        "comfy.model_management": model_management,
        "comfy.sample": sample_module,
        "comfy.samplers": comfy_samplers,
        "comfy.utils": comfy_utils,
        "latent_preview": latent_preview_module,
        "nodes": nodes_module,
        "py": py_pkg,
        "py.modules": py_modules,
        "py.modules.brushnet": py_brushnet,
        "py.modules.brushnet.model_patch": brushnet_patch,
    }

    with installed_modules(stubs):
        spec = importlib.util.spec_from_file_location(
            "py.libs.sampler", SAMPLER_PATH, submodule_search_locations=[]
        )
        module = importlib.util.module_from_spec(spec)
        module.__package__ = "py.libs"
        sys.modules["py.libs.sampler"] = module
        spec.loader.exec_module(module)
        return module.easySampler()


class SamplerLatentDownscaleTests(unittest.TestCase):
    def test_common_ksampler_passes_latent_downscale_ratios(self):
        fix_calls = []
        sampler = load_sampler_module(fix_calls)
        latent_image = torch.zeros(1, 4, 128, 128)
        latent = {
            "samples": latent_image,
            "downscale_ratio_spacial": 8,
            "downscale_ratio_temporal": None,
        }
        model = object()

        sampler.common_ksampler(
            model,
            seed=0,
            steps=1,
            cfg=1.0,
            sampler_name="euler",
            scheduler="normal",
            positive=[],
            negative=[],
            latent=latent,
            preview_latent=False,
            disable_pbar=True,
        )

        self.assertEqual(len(fix_calls), 1)
        self.assertIs(fix_calls[0]["model"], model)
        self.assertEqual(fix_calls[0]["spatial"], 8)
        self.assertIsNone(fix_calls[0]["temporal"])

    def test_common_ksampler_strips_downscale_keys_from_output(self):
        fix_calls = []
        sampler = load_sampler_module(fix_calls)
        latent = {
            "samples": torch.zeros(1, 4, 128, 128),
            "downscale_ratio_spacial": 8,
            "downscale_ratio_temporal": 4,
        }

        out = sampler.common_ksampler(
            object(),
            seed=0,
            steps=1,
            cfg=1.0,
            sampler_name="euler",
            scheduler="normal",
            positive=[],
            negative=[],
            latent=latent,
            preview_latent=False,
            disable_pbar=True,
        )

        self.assertNotIn("downscale_ratio_spacial", out)
        self.assertNotIn("downscale_ratio_temporal", out)

    def test_custom_advanced_ksampler_passes_latent_downscale_ratios(self):
        fix_calls = []
        sampler = load_sampler_module(fix_calls)
        latent = {
            "samples": torch.zeros(1, 4, 128, 128),
            "downscale_ratio_spacial": 8,
            "downscale_ratio_temporal": None,
        }

        class Guider:
            model_patcher = object()

            def sample(self, *args, **kwargs):
                return latent["samples"]

        sampler.custom_advanced_ksampler(
            Guider(),
            sampler=object(),
            sigmas=torch.tensor([1.0, 0.0]),
            latent_image=latent,
            preview_latent=False,
        )

        self.assertEqual(len(fix_calls), 1)
        self.assertEqual(fix_calls[0]["spatial"], 8)
        self.assertIsNone(fix_calls[0]["temporal"])


if __name__ == "__main__":
    unittest.main()