"""CPU-only real registration, failure, and Detailer integration checks."""
import importlib
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

SUITE = Path(__file__).resolve().parents[1]


def load_fixture():
    spec = importlib.util.spec_from_file_location('detailer_realign_fixture', SUITE / 'tests/test_qwen21_detailer_cpu.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RealignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.package_name = '_sdmlx_realign_cpu_fixture'
        package = types.ModuleType(cls.package_name)
        package.__path__ = [str(SUITE)]
        sys.modules[cls.package_name] = package
        cls.align = staticmethod(importlib.import_module(cls.package_name + '.qwen21_realign').align_generated_crop)

    @classmethod
    def tearDownClass(cls):
        for name in list(sys.modules):
            if name == cls.package_name or name.startswith(cls.package_name + '.'):
                del sys.modules[name]

    def test_known_shift_is_corrected_on_cpu(self):
        rng = torch.Generator().manual_seed(19)
        source = torch.rand((1, 3, 384, 512), generator=rng)
        source = F.avg_pool2d(source, 5, stride=1, padding=2).permute(0, 2, 3, 1).contiguous()
        edited = torch.roll(source, shifts=(7, -12), dims=(1, 2))
        result, report = self.align(edited, source)
        before = (edited[:, 40:-40, 40:-40] - source[:, 40:-40, 40:-40]).abs().mean()
        after = (result[:, 40:-40, 40:-40] - source[:, 40:-40, 40:-40]).abs().mean()
        self.assertIn('realigned:', report)
        self.assertLess(float(after), float(before) * .2)
        self.assertEqual(result.device.type, 'cpu')
        self.assertEqual(result.shape, source.shape)

    def test_flat_crop_reports_unreliable_and_keeps_output(self):
        source = torch.ones((1, 128, 128, 3)) * .3
        generated = torch.ones_like(source) * .8
        aligned, report = self.align(generated, source)
        self.assertIs(aligned, generated)
        self.assertIn('left as is:', report)

    def test_invalid_crop_fails_clearly(self):
        source = torch.zeros((1, 128, 128, 3))
        with self.assertRaisesRegex(ValueError, 'matching source'):
            self.align(source, source[:, :-1])
        source[0, 0, 0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'finite'):
            self.align(source, source)

    def test_detailer_passes_generated_and_source_before_composite(self):
        fixture = load_fixture().Qwen21DetailerCPUTests(
            methodName='test_crop_references_are_local_same_geometry_and_32_grid')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fake = types.ModuleType(fixture.package.__name__ + '.qwen21_realign')
        fake.align_generated_crop = Mock(side_effect=lambda edit, src: (torch.full_like(edit, .75), 'fixture'))
        with patch.dict(sys.modules, {fake.__name__: fake}):
            baseline = fixture.run_detail()
            fake.align_generated_crop.assert_not_called()
            output = fixture.run_detail(qwen_realign=True)
        generated, source = fake.align_generated_crop.call_args.args
        self.assertTrue(torch.equal(source, fixture.qwen.condition.call_args.kwargs['images']['image_1']))
        self.assertTrue(torch.equal(generated, torch.ones_like(generated)))
        mask = fixture.kw['mask']
        self.assertTrue(torch.equal(output[mask == 0], fixture.kw['image'][mask == 0]))
        self.assertTrue(torch.equal(output[mask == 1], torch.full_like(output[mask == 1], .75)))
        self.assertTrue(torch.equal(baseline[mask == 1], torch.ones_like(baseline[mask == 1])))


if __name__ == '__main__':
    unittest.main()
