"""easy imageCropFromMask does not pad a crop that was clipped by the edge of the image."""
import importlib.util
import sys
import types
from unittest.mock import MagicMock

import torch

ROOT = "/workspace/w19box/ComfyUI-Easy-Use"


def _load():
    for name in ["folder_paths", "comfy", "comfy.utils", "comfy.model_management", "comfy.model_base",
                 "comfy.supported_models", "comfy.supported_models_base", "comfy_extras",
                 "comfy_extras.nodes_compositing", "comfy_execution", "comfy_execution.graph", "server", "nodes",
                 "cv2"]:
        sys.modules.setdefault(name, MagicMock())
    sys.modules["nodes"].MAX_RESOLUTION = 16384
    sys.modules["nodes"].NODE_CLASS_MAPPINGS = {}
    sys.path.insert(0, ROOT)
    for name in ["py", "py.nodes", "py.libs"]:
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [ROOT + "/" + name.replace(".", "/")]
            sys.modules[name] = module
    spec = importlib.util.spec_from_file_location("py.nodes.image", ROOT + "/py/nodes/image.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


image_nodes = _load()


def test_crop_clipped_by_image_edge_has_no_padding():
    height, width = 1500, 1000
    torch.manual_seed(0)
    image = torch.rand(1, height, width, 3) * 0.5 + 0.5  # no black pixels in the image itself
    mask = torch.ones(1, height, width)
    crop, _, bbox = image_nodes.imageCropFromMask().crop(image, mask, 2.0, 2.0, 1.0)
    assert bbox == [(0, 0, width, height)]
    assert tuple(crop.shape) == (1, height, width, 3)
    assert torch.allclose(crop, image, atol=1 / 255)


def test_crop_inside_image_is_unchanged():
    image = torch.rand(1, 200, 200, 3)
    mask = torch.zeros(1, 200, 200)
    mask[:, 80:120, 80:120] = 1
    crop, _, bbox = image_nodes.imageCropFromMask().crop(image, mask, 1.0, 1.0, 1.0)
    x, y, w, h = bbox[0]
    assert (x, y) == (80, 80)
    assert crop.shape[1] < image.shape[1] and crop.shape[2] < image.shape[2]
    assert abs(crop.shape[1] - h) <= 1 and abs(crop.shape[2] - w) <= 1


if __name__ == "__main__":
    test_crop_clipped_by_image_edge_has_no_padding()
    test_crop_inside_image_is_unchanged()
    print("ok")
