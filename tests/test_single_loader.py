"""CPU-only tests for the single-device read plan, without loading CUDA or weights."""
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("loader_under_test",
    Path(__file__).resolve().parents[1] / "tools" / "direct.py")
direct = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, stream=SimpleNamespace(Packed=object),
                runtime=SimpleNamespace(INDEX={}, W=None, ROOT=None, t=None)):
    spec.loader.exec_module(direct)

BASE = {"double", "mapped", "wrap", "keep22d"}
FP8 = BASE | {"w4a8_moe", "fp8_attn", "fp8_dense", "partial_down"}


class FakeShard:
    def __init__(self, index):
        key = f"block.layers.{index}.mlp.moe_mlp.W_down.weight"
        self.meta = {key: {"data_offsets": (4096, 16384)}}
        self.data = 128
        self.end = 20481
        self.f = SimpleNamespace(close=lambda: None)


class LoaderTest(unittest.TestCase):
    def test_page_boundaries(self):
        spans = [(16512, 20481), (0, 4224), (256, 4096)]
        self.assertEqual(direct.page_ranges(spans, 20481), [[0, 8192], [16384, 20481]])
        for bad in [(-1, 12), (2, 2), (5, 20482)]:
            with self.assertRaises(ValueError):
                direct.page_ranges([bad], 20481)

    def test_plans(self):
        for flags, count, partial in [
            (BASE, 10, set()),
            (FP8, 14, {10, 17}),
            (FP8 | {"paced_io"}, 14, {16, 37}),
            (FP8 | {"paced_io", "reuse_ws"}, 14, {7, 16, 26, 37}),
        ]:
            with self.subTest(flags=flags), patch.object(direct, "shard", lambda i: i), \
                    patch.object(direct.stream, "Packed", FakeShard), \
                    patch.object(direct, "Stage"), patch.dict(direct.os.environ, STEPS="16"):
                loader = direct.StagedLoader(flags=flags)
                loader._init_async()
                self.assertEqual(len(loader.keep_set), count)
                self.assertEqual(set(loader.partial), partial)
                self.assertTrue(partial.isdisjoint(loader.keep_set))
                self.assertEqual(loader.stage.plan, list(range(40)) + loader.steady * 15)
                self.assertEqual(len(loader.steady), 40 - count)
                for p in loader.partial.values():
                    self.assertIsNone(p.codes)
                    self.assertEqual(p.spans, [(0, 4224), (16512, 20481)])
                for slot in loader.stage.slots:
                    if partial:
                        self.assertTrue(all(x is None for x in slot.ranges.values()))
                loader.close()
                self.assertFalse(loader.partial)

    def test_invalid_flags(self):
        for flags in [FP8 - {"double"}, FP8 - {"mapped"}, FP8 - {"w4a8_moe"},
                      FP8 | {"chunked"}, BASE | {"paced_io"}, FP8 | {"paced_io", "stage3"}]:
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                direct.StagedLoader(flags=flags)

    def test_legacy_load(self):
        self.assertFalse(direct.StagedLoader().double)
        self.assertFalse(direct.StagedLoader(flags=BASE, stop=3).keep_set)
