import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from downlink_benchmark import BLOCK, delivery_ms, dense_mosaic, run_tile_codec

EXECUTABLE = Path(__file__).resolve().parents[1] / "gpu_lossless_encode.exe"
NODATA = -19999


class DeliveryTests(unittest.TestCase):
    def test_delivery_is_limited_by_the_slower_stage(self):
        # 1 MB over 8 Mbit/s takes 1000 ms.
        self.assertEqual(delivery_ms(200, 1_000_000, 8), (1000, 1200))
        self.assertEqual(delivery_ms(1500, 1_000_000, 8), (1500, 2500))

    def test_dense_mosaic_uses_the_most_valid_blocks(self):
        pixels = np.full((BLOCK * 5, BLOCK * 5), NODATA, dtype=np.int16)
        pixels[: BLOCK * 4, : BLOCK * 4] = 7
        self.assertTrue(np.all(dense_mosaic(pixels, NODATA) == 7))


@unittest.skipUnless(EXECUTABLE.is_file(), "gpu_lossless_encode.exe is not built")
class GpuCodecTests(unittest.TestCase):
    def test_gpu_matches_cpu_and_round_trips(self):
        # run_tile_codec raises on any CPU/GPU or round-trip mismatch.
        random = np.random.default_rng(3)
        y, x = np.mgrid[0:301, 0:517]
        smooth = (x * 5 - y * 3 + random.integers(0, 60, x.shape)).astype(np.int16)
        holes = np.where(random.random(x.shape) < 0.1, NODATA, smooth).astype(np.int16)
        noise = random.integers(-32768, 32768, x.shape).astype(np.int16)
        cases = {
            "smooth": smooth, "holes": holes, "noise": noise,
            "empty": np.full_like(smooth, NODATA), "pixel": smooth[:1, :1],
        }
        for name, pixels in cases.items():
            for tile in (8, 64, 256):
                with self.subTest(name=name, tile=tile):
                    run_tile_codec(EXECUTABLE, pixels, NODATA, tile, 1)

    def test_decode_reports_damage(self):
        with tempfile.TemporaryDirectory() as temporary:
            raw, encoded, decoded = (
                Path(temporary) / name for name in ("a.raw", "a.tsc", "b.raw"))
            pixels = np.arange(128 * 128, dtype=np.int16)
            pixels.tofile(raw)
            subprocess.run([EXECUTABLE, "encode", raw, encoded, "128", "128",
                            "none"], check=True, capture_output=True)
            data = bytearray(encoded.read_bytes())
            data[-1] ^= 1
            encoded.write_bytes(data)
            result = subprocess.run([EXECUTABLE, "decode", encoded, decoded],
                                    capture_output=True)
            self.assertEqual(result.returncode, 3)
            wrong = np.fromfile(decoded, np.int16) != pixels
            self.assertFalse(wrong.reshape(128, 128)[:64].any())


if __name__ == "__main__":
    unittest.main()
