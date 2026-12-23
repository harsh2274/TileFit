import tempfile
import unittest
from pathlib import Path

import numpy as np

from landsat_benchmark import NAME, run_codec

EXECUTABLE = Path(__file__).resolve().parents[1] / "gpu_lossless_encode.exe"


class NameTests(unittest.TestCase):
    def test_reads_dimensions(self):
        name = "LC08_L1GT_001075_20150324_20170411_01_T2_b1-7.7_4096_2048_2_1_0.raw"
        self.assertEqual(NAME.search(name).groups(), ("7", "4096", "2048"))


@unittest.skipUnless(EXECUTABLE.is_file(), "gpu_lossless_encode.exe is not built")
class GpuBandCodecTests(unittest.TestCase):
    def test_gpu_matches_cpu_and_round_trips(self):
        # bench-bands fails if the GPU and CPU files are not byte-identical.
        random = np.random.default_rng(4)
        base = random.integers(5000, 6000, (131, 200)).cumsum(1) % 40000
        stack = np.stack([base * (10 + b) // 12 + random.integers(0, 40, base.shape)
                          for b in range(7)])
        cases = {
            "correlated": stack,
            "noise": random.integers(0, 65536, (4, 65, 63)),
            "extremes": np.where(np.indices((3, 70, 70)).sum(0) % 2, 65535, 0),
            "fill": np.where(np.arange(200) > 90, stack, 0),
            "pixel": stack[:, :1, :1],
            "column": stack[:2, :, :1],
            "one band": stack[:1],
        }
        with tempfile.TemporaryDirectory() as temporary:
            raw, encoded, decoded = (
                Path(temporary) / name for name in ("a.raw", "a.tbc", "b.raw"))
            for name, pixels in cases.items():
                with self.subTest(name=name):
                    pixels.astype("<u2").tofile(raw)
                    bands, height, width = pixels.shape
                    run_codec(EXECUTABLE, "bench-bands", raw, encoded, width,
                              height, bands, 1)
                    run_codec(EXECUTABLE, "decode", encoded, decoded)
                    self.assertEqual(raw.read_bytes(), decoded.read_bytes())


if __name__ == "__main__":
    unittest.main()
