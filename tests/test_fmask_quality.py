import unittest

import numpy as np

from fmask_quality import (
    CLEAR_LAND,
    CLEAR_WATER,
    FILL,
    REJECTED,
    decode_fmask_block,
)
from scientific_gpu_benchmark import apply_clear_land_mask


class DecodeFmaskBlockTests(unittest.TestCase):
    def test_decodes_quality_flags_aerosol_and_fill(self):
        values = np.array(
            [0, 32, 2, 1, 4, 8, 16, 192, 128, 255],
            dtype=np.uint8,
        )

        classes, valid, flags, aerosol, clear, land = decode_fmask_block(
            values, nodata=255
        )

        self.assertEqual(
            classes.tolist(),
            [
                CLEAR_LAND,
                CLEAR_WATER,
                REJECTED,
                REJECTED,
                REJECTED,
                REJECTED,
                REJECTED,
                REJECTED,
                CLEAR_LAND,
                FILL,
            ],
        )
        self.assertEqual(valid.tolist(), [True] * 9 + [False])
        self.assertEqual(aerosol.tolist(), [0, 0, 0, 0, 0, 0, 0, 3, 2, 3])
        self.assertEqual(flags["cloud"].tolist(), [False, False, True] + [False] * 7)
        self.assertEqual(flags["water"].tolist(), [False, True] + [False] * 8)
        self.assertEqual(clear.tolist(), [True, True] + [False] * 6 + [True, False])
        self.assertEqual(
            land.tolist(),
            [True, False, False, False, False, False, False, False, True, False],
        )

    def test_overlapping_flags_are_both_reportable_and_reject_pixel(self):
        values = np.array([0b00001010], dtype=np.uint8)

        classes, _, flags, _, _, _ = decode_fmask_block(values, nodata=255)

        self.assertEqual(classes.tolist(), [REJECTED])
        self.assertTrue(flags["cloud"][0])
        self.assertTrue(flags["cloud_shadow"][0])


class ApplyClearLandMaskTests(unittest.TestCase):
    def test_keeps_clear_land_and_replaces_other_classes_with_nodata(self):
        source = np.array([123, -42, 7, -2], dtype=np.int16)
        quality = np.array([1, 0, 2, 255], dtype=np.uint8)

        actual = apply_clear_land_mask(source, quality, nodata=-19999)

        np.testing.assert_array_equal(
            actual,
            np.array([123, -19999, -19999, -19999], dtype=np.int16),
        )
        self.assertEqual(actual.dtype, np.dtype(np.int16))


if __name__ == "__main__":
    unittest.main()
