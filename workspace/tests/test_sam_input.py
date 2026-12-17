import unittest

import numpy as np

from modules.sam_input import mix_sam_input, preserved_l_channels


class SamInputTests(unittest.TestCase):
    def test_preservation_uses_detector_and_half_open_measured_wavelength_range(self):
        wl = [3800, 3599.9, 3600, 3707, 3899.9, 3900, 3910]
        np.testing.assert_array_equal(preserved_l_channels(wl, ['S'] + ['L'] * 6),
                                      [False, False, True, True, True, False, False])
        self.assertFalse(preserved_l_channels([3900], ['L']).any())
        for wavelengths, detectors in (([3600], []), ([3.65], ['L']), ([float('nan')], ['L']),
                                      ([3700], ['?'])):
            with self.subTest(wavelengths=wavelengths, detectors=detectors), self.assertRaises(ValueError):
                preserved_l_channels(wavelengths, detectors)

    def test_preservation_respects_validity_and_the_per_pixel_processed_mask(self):
        x = np.array([[2., 5., np.nan, 7.], [2., 5., 6., 7.]])
        d = np.array([[4., np.nan, 9., 10.], [4., 9., 9., 10.]])
        keep = np.array([False, True, True, False])
        processed = np.array([[True, True, False, False], [False, True, True, True]])
        original_mask = processed.copy()
        for alpha in (0., .25, 1.):
            result = mix_sam_input(x, d, alpha, processed_mask=processed,
                                   keep_original_channels=keep, block_size=1)
            np.testing.assert_array_equal(result, [[2. + alpha * 2, 5., np.nan, 7.],
                                                   [2., 5., 6., 7. + alpha * 3]])
        np.testing.assert_array_equal(processed, original_mask)
        with self.assertRaisesRegex(ValueError, 'keep_original_channels'):
            mix_sam_input(x, d, 1., keep_original_channels=processed)

    def test_mask_endpoints_and_independent_storage(self):
        x = np.array([[1, 20, np.nan], [4, np.inf, 6]], np.float32)
        d = np.array([[5, 80, 33], [12, 99, 6]], np.float32)
        processed = np.array([[True, False, False], [True, False, True]])
        for alpha in (0., .25, 1.):
            mixed = mix_sam_input(x, d, alpha, processed_mask=processed, block_size=1)
            np.testing.assert_array_equal(mixed, [[1 + 4 * alpha, 20, np.nan],
                                                   [4 + 8 * alpha, np.inf, 6]])
            self.assertFalse(np.shares_memory(mixed, x))
            self.assertFalse(np.shares_memory(mixed, d))
            self.assertEqual(mixed.dtype, x.dtype)

    def test_finite_support_and_extreme_finite_pairs(self):
        maximum = np.finfo(np.float64).max
        x = np.array([[maximum, 2., np.nan]])
        d = np.array([[-maximum, np.inf, 3.]])
        with np.errstate(over='raise', invalid='raise'):
            np.testing.assert_array_equal(mix_sam_input(x, d, .5), [[0., 2., np.nan]])
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            mix_sam_input(x, d, .5, processed_mask=np.ones(x.shape, bool))

    def test_rejects_misaligned_spectra_masks_and_invalid_parameters(self):
        x = np.ones((2, 3))
        for d, alpha, options in ((x.T, .5, {}), (x[0], .5, {}), (x, 2, {}),
                                  (x, .5, {'block_size': 0}),
                                  (x, .5, {'processed_mask': np.ones((2, 1), bool)}),
                                  (x, .5, {'processed_mask': x})):
            with self.subTest(options=options, alpha=alpha), self.assertRaises(ValueError):
                mix_sam_input(x, d, alpha, **options)
