import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn


root = Path(__file__).resolve().parents[1]
source = root / "third_party/MELLM-main/MELLM_pipeline/model/backbone/depth_adapter.py"
spec = spec_from_file_location("depth_adapter", source)
adapter = module_from_spec(spec)
spec.loader.exec_module(adapter)


class StandardHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.scratch = nn.Module()
        for i in range(1, 5):
            setattr(self.scratch, f"refinenet{i}", nn.Identity())
        self.scratch.output_conv2 = nn.Conv2d(32, 1, 1)

    def forward(self, x, height, width):
        for i in range(4, 0, -1):
            x = getattr(self.scratch, f"refinenet{i}")(x + i)
        return self.scratch.output_conv2(x * 2)


class TestDepthAdapter(unittest.TestCase):
    def test_mellm_and_standard_imports(self):
        with patch.object(adapter, "import_module", return_value=StandardHead) as load:
            self.assertIs(adapter.depth_module(), StandardHead)
            load.assert_called_once_with("thirdparty.DepthAnythingV2.depth_anything_v2.dpt")
        with patch.object(adapter, "import_module", side_effect=[
            ModuleNotFoundError(name="thirdparty"), StandardHead
        ]) as load:
            self.assertIs(adapter.depth_module(), StandardHead)
            load.assert_called_with("depth_anything_v2.dpt")
        with patch.object(adapter, "import_module", side_effect=ModuleNotFoundError(name="cv2")):
            with self.assertRaises(ModuleNotFoundError) as raised:
                adapter.depth_module()
            self.assertEqual(raised.exception.name, "cv2")

    def test_intermediates_are_features_before_depth_projection(self):
        class NativeHead(nn.Module):
            def forward(self, x, height, width, return_intermediate=False):
                if return_intermediate:
                    return (x + 10) * 2, x + 10, x + 9, x + 7, x + 4
                return x[:, :1]

        x = torch.zeros(1, 32, 14, 28, requires_grad=True)
        head = StandardHead()
        native = adapter.intermediate_features(NativeHead(), x, 1, 2)
        outputs = adapter.intermediate_features(head, x, 1, 2)
        torch.testing.assert_close(outputs, native)
        outputs[0].sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 2))
        with self.assertRaises(RuntimeError):
            adapter.intermediate_features(head, x[:, :1], 1, 2)
        for module in head.modules():
            self.assertFalse(module._forward_hooks or module._forward_pre_hooks)
