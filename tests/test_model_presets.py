"""Checks for the model presets behind ``train.py --model``.

Run from the repository root:  python -m unittest discover -s tests
"""
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.emeunet import EMEUNet, MODEL_PRESETS  # noqa: E402

BASE = dict(num_classes=1, input_channels=3, c_list=[8, 16, 24, 32, 48, 64],
            bridge=True, gt_ds=True)


def build(preset, **extra):
    torch.manual_seed(42)
    return EMEUNet(**{**BASE, **MODEL_PRESETS[preset], **extra})


def count(model):
    return sum(p.numel() for p in model.parameters())


class PresetForwardTest(unittest.TestCase):
    def test_every_preset_builds_and_trains_one_step(self):
        x = torch.randn(2, 3, 64, 64)
        for name in MODEL_PRESETS:
            with self.subTest(preset=name):
                model = build(name)
                aux, out = model(x)
                self.assertEqual(len(aux), 5)
                self.assertTrue(all(a.shape == (2, 1, 64, 64) for a in aux))
                self.assertEqual(out.shape, (2, 1, 64, 64))
                (out.mean() + sum(a.mean() for a in aux)).backward()
                unused = [n for n, p in model.named_parameters()
                          if p.grad is None]
                self.assertEqual(unused, [])


class ParameterCountTest(unittest.TestCase):
    def test_plain_unet_has_the_hand_computed_size(self):
        self.assertEqual(count(build('plain')), 107174)

    def test_star_ablations_remove_the_expected_parameters(self):
        star = count(build('star'))
        # decoder_project + narrower mask_fusion at E1/E2
        self.assertEqual(star - count(build('star_no_decoder_context')), 252)
        # value_project at E1/E2
        self.assertEqual(star - count(build('star_direct_value')), 344)
        # residual_alpha of the six EMA blocks
        self.assertEqual(star - count(build('star_no_gate')), 248)


class StructureTest(unittest.TestCase):
    def test_plain_has_no_bridges_or_ghpa(self):
        model = build('plain')
        self.assertFalse(any('GAB' in n for n, _ in model.named_parameters()))
        # raw skip: the bridge helper hands the low-level feature back
        low = torch.randn(1, 8, 4, 4)
        self.assertIs(model._bridge(1, torch.randn(1, 16, 2, 2), low, None), low)

    def test_plain_ladder_keeps_the_gab_where_requested(self):
        self.assertFalse(
            any('GAB' in n for n, _ in build('plain_gma').named_parameters()))
        self.assertTrue(
            any('GAB' in n
                for n, _ in build('plain_gab_egab').named_parameters()))

    def test_no_gate_drops_alpha_only_in_the_ema_blocks(self):
        names = [n for n, _ in build('star_no_gate').named_parameters()]
        self.assertFalse(any('residual_alpha' in n for n in names))
        self.assertTrue(any(n.endswith('ega_lite1.alpha') for n in names))

    def test_direct_value_and_no_decoder_context(self):
        model = build('star_direct_value')
        self.assertFalse(hasattr(model.ega_lite1, 'value_project'))
        model = build('star_no_decoder_context')
        self.assertFalse(hasattr(model.ega_lite1, 'decoder_project'))
        self.assertEqual(model.ega_lite1.mask_fusion.in_channels, 2)
        self.assertEqual(model.ega_lite2.mask_fusion.in_channels, 2)


class InvalidConfigTest(unittest.TestCase):
    def assertRejected(self, **flags):
        with self.assertRaises(ValueError, msg=str(flags)):
            EMEUNet(**{**BASE, **flags})

    def test_ega_needs_the_gab(self):
        self.assertRejected(use_gab=False, use_ega_v4=True,
                            use_ega_v4_channelwise_alpha=True)

    def test_ema_needs_ghpa_blocks(self):
        self.assertRejected(use_ghpa_blocks=False,
                            use_four_group_ema_ghpa=True,
                            use_four_group_ema_ghpa_residual_gates=True)

    def test_ema_and_gate_flags_stay_paired(self):
        # A STAR config that forgot the gate flag must not silently become
        # the no-gate ablation.
        self.assertRejected(use_four_group_ema_ghpa=True)
        self.assertRejected(use_four_group_ema_ghpa_residual_gates=True)

    def test_no_gate_needs_explicit_opt_in_consistently(self):
        self.assertRejected(use_four_group_ema_ghpa_no_residual_gate=True)
        self.assertRejected(use_four_group_ema_ghpa=True,
                            use_four_group_ema_ghpa_residual_gates=True,
                            use_four_group_ema_ghpa_no_residual_gate=True)

    def test_ega_ablation_flags_need_ega(self):
        self.assertRejected(use_ega_v4_direct_skip_value=True)
        self.assertRejected(use_ega_v4_no_decoder_context=True)


if __name__ == '__main__':
    unittest.main()
