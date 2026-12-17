"""Whole-cube adapters on synthetic resources only; never real trained weights."""
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from modules.cube_adapters.common import AdapterUnavailable, open_denoised, open_prepared
from modules.cube_adapters.neural import classify_lwnet, denoise_n2n4m
from modules.cube_adapters.sam import classify_sam
from modules.cube_adapters.backends import _native_architecture, load_plan
from modules.data_preparation import SceneManifest, prepare_scene
from modules.pipeline_config import ExecutionSpec, LWNetSpec, N2N4MSpec
from modules.pipeline_contracts import ArtifactRef, ContractError, ModelBundle, ReferenceLibrary, SpectralAxis, Taxonomy, contract_dict
from modules.resource_store import array_reference, read_json, sha256_file
from modules.run_store import write_manifest


TAXONOMY = Taxonomy('canonical', '1', ('A', 'B', 'C'))


class SpectrumExport(torch.nn.Module):
    def forward(self, values, mask, wavelengths, detectors, edges):
        metadata = (wavelengths.sum() + detectors.sum() + edges.sum()) * 0
        return values + mask.to(values.dtype) * 0.5 + metadata


class ClassExport(torch.nn.Module):
    def forward(self, values, mask, wavelengths, detectors, edges):
        signal = (values * mask).mean(dim=(1, 2, 3, 4))
        metadata = (wavelengths.sum() + detectors.sum() + edges.sum()) * 0
        return torch.stack((signal, -signal), dim=1) + metadata


class TinyNativeClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(2))

    def forward(self, values):
        scores = values.mean(dim=(1, 2, 3, 4))[:, None] * self.weight[None]
        return torch.log_softmax(scores, dim=1)


class NeuralAdapterTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        temp = (root / 'output/adapter_tests_tmp').resolve()
        assert temp.is_relative_to(root)
        temp.mkdir(parents=True, exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(dir=temp)
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def ref(self, path, name):
        return ArtifactRef(name, str(path), sha256_file(path))

    def archive(self, values=None, *, channels=4, mixed=True, quality=None, incomplete=False, name='scene',
                wavelengths_nm=None):
        if values is None:
            values = np.arange(2 * 3 * channels, dtype=np.float32).reshape(2, 3, channels) / 100 + .1
        values = np.array(values, dtype=np.float32)
        channels = values.shape[-1]
        split = channels // 2
        if mixed:
            wavelengths = tuple(1000 + 6 * i for i in range(split)) + tuple(1000 + 6 * i for i in range(channels - split))
            detectors, segments = ('S',) * split + ('L',) * (channels - split), (0,) * split + (1,) * (channels - split)
        else:
            wavelengths, detectors, segments = tuple(1000 + 6 * i for i in range(channels)), ('L',) * channels, (0,) * channels
        axis = SpectralAxis(tuple(range(channels)), None, None, None, 'incomplete') if incomplete else SpectralAxis(
            tuple(range(channels)), wavelengths_nm or wavelengths, detectors, segments)
        source = self.root / (name + '.npy')
        np.save(source, values)
        scene = SceneManifest(1, name, 'npy', self.ref(source, name), values.shape, values.dtype.str,
                              None, None, axis, tuple(quality) if quality is not None else (True,) * channels,
                              (), 'I/F', 'corrected_if', (), None, None)
        manifest = self.root / (name + '.json')
        write_manifest(manifest, contract_dict(scene))
        return prepare_scene(manifest, self.root / 'prepared'), axis

    def bundle(self, algorithm, axis, *, name=None, weights_writer=None, scaler=None, input_layout='fixed_grid', **overrides):
        folder = self.root / (name or algorithm)
        folder.mkdir()
        weights = folder / 'weights.pt'
        if weights_writer is None:
            weights.write_bytes(b'SYNTHETIC RESOURCE; mock backend only')
        else:
            weights_writer(weights)
        parameters = dict(adapter_version=1, backend='torchscript_full_axis_v1', weights_format='torchscript',
                          architecture={}, units='I/F', normalization='identity', missing_policy='constant_normalized',
                          fill_value=0, min_valid_bands=2, min_valid_fraction=.5,
                          output_kind='normalized_spectrum' if algorithm == 'n2n4m' else 'logits')
        if algorithm == 'lwnet':
            parameters.update(patch_size=3, border_policy='reflect', min_patch_valid_fraction=0)
        architecture_version = overrides.pop('architecture_version', 'full_axis_v1')
        parameters.update(overrides)
        scaler_ref = None
        if scaler is not None:
            np.savez(folder / 'scaler.npz', mean=scaler[0], scale=scaler[1])
            scaler_ref = self.ref(folder / 'scaler.npz', 'scaler')
        write_manifest(folder / 'preprocess.json', {'schema_version': 1, 'scaler': contract_dict(scaler_ref),
                                                  'parameters': parameters})
        write_manifest(folder / 'training.json', {'synthetic_fixture': True, 'trained': False})
        bundle = ModelBundle(algorithm, algorithm, architecture_version, self.ref(weights, 'weights'),
                             self.ref(folder / 'preprocess.json', 'preprocess'), self.ref(folder / 'training.json', 'training'),
                             'corrected_if', input_layout, axis,
                             TAXONOMY if algorithm == 'lwnet' else None, (2, 0) if algorithm == 'lwnet' else ())
        manifest = folder / 'bundle.json'
        write_manifest(manifest, contract_dict(bundle))
        return self.ref(manifest, algorithm), bundle

    def rewrite_bundle(self, ref, bundle):
        write_manifest(Path(ref.path), contract_dict(bundle))
        return self.ref(Path(ref.path), ref.artifact_id)

    def test_n2n4m_all_channels_masks_scaler_inverse_and_shared_result(self):
        data = np.ones((2, 3, 4), dtype=np.float32)
        data[0, 0] = np.nan
        data[0, 1, 1:] = np.nan  # insufficient, unchanged
        data[1, 0, 1] = np.nan
        archive, axis = self.archive(data, quality=[True, True, True, False])
        ref, _ = self.bundle('n2n4m', axis, normalization='standardize_npz', scaler=(np.arange(4), np.ones(4) * 2))
        seen = []

        def predict(values, valid):
            seen.append((values.copy(), valid.copy()))
            return np.where(valid, values + 10, np.nan).astype(np.float32)

        with open_prepared(archive) as view, patch('modules.cube_adapters.neural.load_backend', return_value=predict) as load:
            original_hash = sha256_file(view.cube_ref.path)
            result = denoise_n2n4m(view, ref, self.root, self.root / 'denoised', spec=N2N4MSpec(2))
            self.assertEqual(load.call_count, 1)
            self.assertTrue(all(values.shape[1] == 4 and np.isfinite(values).all() for values, _ in seen))
            with open_denoised(view, self.root / 'denoised') as after:
                self.assertEqual(after.cube.shape, data.shape)
                self.assertEqual(after.stage, 'denoised')
                changed = np.load(self.root / 'denoised' / result.denoised_mask.path)
                np.testing.assert_allclose(after.cube[changed], view.cube[changed] + 20)
                np.testing.assert_allclose(after.cube[~changed], view.cube[~changed], equal_nan=True)
                self.assertFalse(changed[..., 3].any())
                self.assertFalse(changed[0, 0].any())
                self.assertFalse(changed[0, 1].any())
                self.assertEqual(after.valid_ref, view.valid_ref)
            self.assertEqual(sha256_file(view.cube_ref.path), original_hash)
            with self.assertRaises(FileExistsError):
                denoise_n2n4m(view, ref, self.root, self.root / 'denoised')

    def test_n2n4m_invalid_output_cannot_be_published_as_complete(self):
        archive, axis = self.archive()
        ref, _ = self.bundle('n2n4m', axis)
        for name, predict in [('lost_channel', lambda x, m: x[:, 1:]),
                              ('nan_output', lambda x, m: np.full_like(x, np.nan))]:
            with open_prepared(archive) as view, patch('modules.cube_adapters.neural.load_backend', return_value=predict):
                with self.assertRaises(ContractError):
                    denoise_n2n4m(view, ref, self.root, self.root / name)
                self.assertEqual(read_json(self.root / name / 'manifest.json')['status'], 'failed')
                with self.assertRaises(ContractError):
                    with open_denoised(view, self.root / name):
                        pass

    def test_lwnet_all_spatial_centers_full_spectrum_and_canonical_ids(self):
        data = np.ones((3, 4, 4), dtype=np.float32)
        data[1, 1] = np.nan
        archive, axis = self.archive(data)
        ref, _ = self.bundle('lwnet', axis)
        shapes = []
        def predict(features, masks):
            shapes.append(features.shape)
            self.assertEqual(features.shape, masks.shape)
            self.assertTrue(np.isfinite(features).all())
            return np.tile([3., -1.], (len(features), 1))
        with open_prepared(archive) as view, patch('modules.cube_adapters.neural.load_backend', return_value=predict):
            result = classify_lwnet(view, ref, self.root, TAXONOMY, self.root / 'classification', spec=LWNetSpec(3, 2))
            labels = np.load(self.root / 'classification' / result.class_map.path)
            expected = np.full((3, 4), 2)
            expected[1, 1] = -1
            np.testing.assert_array_equal(labels, expected)
            self.assertTrue(all(shape[1:] == (1, 4, 3, 3) and shape[0] <= 2 for shape in shapes))
            self.assertEqual(labels[0, 0], 2)  # image border is classified via declared reflection

    def test_protected_lwnet_uses_original_l_in_every_patch_before_normalization(self):
        values = np.arange(3 * 3 * 4, dtype=np.float32).reshape(3, 3, 4)
        values[0, 0, 0] = np.nan
        archive, axis = self.archive(values, wavelengths_nm=(3600, 3606, 3894, 3900))
        denoiser, _ = self.bundle('n2n4m', axis)
        classifier, _ = self.bundle('lwnet', axis, border_policy='reject')
        spec = LWNetSpec(3, 2, border_policy='reject', preserve_l_3600_3900_nm=True)
        with open_prepared(archive) as raw:
            with patch('modules.cube_adapters.neural.load_backend', return_value=lambda x, m: x + 100):
                denoise_n2n4m(raw, denoiser, self.root, self.root / 'denoised')
            with open_denoised(raw, self.root / 'denoised') as denoised:
                before = sha256_file(denoised.cube_ref.path)
                for branch, view, active_spec in [('raw', raw, spec), ('full', denoised, LWNetSpec(3, 2, 'reject')),
                                                  ('protected', denoised, spec)]:
                    branch_id = 'lwnet_original' if branch == 'raw' else 'lwnet_denoised'
                    folder = self.root / branch
                    with patch('modules.cube_adapters.neural.load_backend') as backend:
                        backend.return_value.return_value = np.array([[0., 1.]])
                        classify_lwnet(view, classifier, self.root, TAXONOMY, folder,
                                       branch_id=branch_id, spec=active_spec)
                        features, mask = backend.return_value.call_args.args
                    expected = view.cube.copy()
                    if branch == 'protected':
                        expected[:, :, 2] = raw.cube[:, :, 2]
                    np.testing.assert_array_equal(features[0, 0], np.nan_to_num(expected).transpose(2, 0, 1))
                    np.testing.assert_array_equal(mask[0, 0], view.valid_samples.transpose(2, 0, 1))
                    metadata = read_json(folder / 'manifest.json')['parameters']
                    if branch == 'protected':
                        self.assertEqual(metadata['preserved_source_channel_indices'], [2])
                        self.assertEqual(metadata['original_cube'], contract_dict(raw.cube_ref))
                        self.assertGreaterEqual(metadata['input_preparation_seconds'], 0)
                    else:
                        self.assertNotIn('original_cube', metadata)
                self.assertEqual(sha256_file(denoised.cube_ref.path), before)
                with self.assertRaisesRegex(ContractError, 'processed mask'):
                    classify_lwnet(replace(denoised, processed_mask=None), classifier, self.root, TAXONOMY,
                                   self.root / 'unavailable_input', branch_id='lwnet_denoised', spec=spec)
                self.assertEqual(read_json(self.root / 'unavailable_input/manifest.json')['status'], 'failed')

    def test_lwnet_patch_coverage_borders_and_bad_head(self):
        data = np.full((3, 3, 4), np.nan, dtype=np.float32)
        data[1, 1] = 1
        archive, axis = self.archive(data)
        ref, _ = self.bundle('lwnet', axis, min_patch_valid_fraction=.5)
        with open_prepared(archive) as view, patch('modules.cube_adapters.neural.load_backend') as backend:
            result = classify_lwnet(view, ref, self.root, TAXONOMY, self.root / 'coverage', spec=LWNetSpec(3, 2))
            backend.assert_not_called()
            self.assertTrue((np.load(self.root / 'coverage' / result.class_map.path) == -1).all())
        archive2, axis2 = self.archive(np.ones((3, 3, 4)), name='scene2')
        ref2, _ = self.bundle('lwnet', axis2, name='border_bundle', border_policy='reject')
        with open_prepared(archive2) as view, patch('modules.cube_adapters.neural.load_backend',
                return_value=lambda x, m: np.tile([0., 1.], (len(x), 1))):
            result = classify_lwnet(view, ref2, self.root, TAXONOMY, self.root / 'border', spec=LWNetSpec(3, 2, 'bundle'))
            labels = np.load(self.root / 'border' / result.class_map.path)
            self.assertEqual(np.count_nonzero(labels >= 0), 1)
            self.assertEqual(labels[1, 1], 0)
        with open_prepared(archive2) as view, patch('modules.cube_adapters.neural.load_backend',
                return_value=lambda x, m: np.ones((len(x), 3))):
            with self.assertRaises(ContractError):
                classify_lwnet(view, ref2, self.root, TAXONOMY, self.root / 'bad_head', spec=LWNetSpec(3, 2))
            self.assertEqual(read_json(self.root / 'bad_head/manifest.json')['status'], 'failed')

    def test_incompatibilities_fail_before_loading_model_or_writing_output(self):
        archive, axis = self.archive()
        ref, bundle = self.bundle('n2n4m', axis)
        changes = [replace(bundle, domain='ratioed_if'),
                   replace(bundle, spectral_axis=replace(axis, wavelengths_nm=tuple(w + 1 for w in axis.wavelengths_nm)))]
        with open_prepared(archive) as view, patch('modules.cube_adapters.neural.load_backend') as backend:
            for changed in changes:
                changed_ref = self.rewrite_bundle(ref, changed)
                with self.assertRaises(AdapterUnavailable):
                    denoise_n2n4m(view, changed_ref, self.root, self.root / 'never')
            with self.assertRaises(AdapterUnavailable):
                denoise_n2n4m(view, None, self.root, self.root / 'never')
            backend.assert_not_called()
            self.assertFalse((self.root / 'never').exists())

    def test_empty_and_incomplete_cubes_do_not_initialize_models(self):
        archive, axis = self.archive(np.full((2, 3, 4), np.nan))
        ref, _ = self.bundle('n2n4m', axis)
        incomplete, _ = self.archive(incomplete=True, name='incomplete')
        with patch('modules.cube_adapters.neural.load_backend') as backend:
            for path, reason in ((archive, 'no_denoised_support'), (incomplete, 'metadata_incomplete')):
                with open_prepared(path) as view, self.assertRaises(AdapterUnavailable) as error:
                    denoise_n2n4m(view, ref, self.root, self.root / 'never')
                self.assertEqual(error.exception.reason_code, reason)
            backend.assert_not_called()

    def test_native_models_cannot_cross_detector_boundaries(self):
        archive, axis = self.archive(channels=20)
        ref, _ = self.bundle('n2n4m', axis, backend='state_dict', weights_format='state_dict',
                             architecture_version='Noise2Noise1D', architecture={'kernel_size': 3, 'depth': 1, 'num_blocks': 1})
        with open_prepared(archive) as view, patch('modules.cube_adapters.neural.load_backend') as backend:
            with self.assertRaises(AdapterUnavailable) as error:
                denoise_n2n4m(view, ref, self.root, self.root / 'never')
            self.assertEqual(error.exception.reason_code, 'unsupported_spectral_boundaries')
            backend.assert_not_called()

    def test_real_cpu_torchscript_exports_receive_whole_axis_metadata(self):
        archive, axis = self.archive()
        def export(model, path, classifier):
            shape = (1, 1, 4, 3, 3) if classifier else (1, 4)
            args = (torch.ones(shape), torch.ones(shape, dtype=torch.bool), torch.tensor(axis.wavelengths_nm),
                    torch.tensor([1, 1, 0, 0]), torch.tensor(axis.allowed_edges))
            torch.jit.trace(model.eval(), args).save(str(path))
        n2n, _ = self.bundle('n2n4m', None, input_layout='segmented',
                             weights_writer=lambda p: export(SpectrumExport(), p, False))
        lwnet, _ = self.bundle('lwnet', None, input_layout='segmented',
                               weights_writer=lambda p: export(ClassExport(), p, True))
        np.save(self.root / 'references.npy', np.ones((1, 4), dtype=np.float32))
        np.save(self.root / 'reference_mask.npy', np.ones((1, 4), dtype=bool))
        library = ReferenceLibrary('library', array_reference(self.root / 'references.npy', 'spectra', self.root),
                                   array_reference(self.root / 'reference_mask.npy', 'ref_mask', self.root),
                                   axis, TAXONOMY, (2,), 'I/F', 'corrected_if')
        write_manifest(self.root / 'library.json', contract_dict(library))
        sam_ref = self.ref(self.root / 'library.json', 'library')
        with open_prepared(archive) as view:
            sam_original = classify_sam(view, sam_ref, self.root, TAXONOMY, self.root / 'sam_original')
            lwnet_original = classify_lwnet(view, lwnet, self.root, TAXONOMY, self.root / 'lwnet_original',
                                            spec=LWNetSpec(3, 2))
            result = denoise_n2n4m(view, n2n, self.root, self.root / 'real_denoised', spec=N2N4MSpec(2))
            with open_denoised(view, self.root / 'real_denoised') as after:
                np.testing.assert_allclose(after.cube, view.cube + .5)
                sam_denoised = classify_sam(after, sam_ref, self.root, TAXONOMY, self.root / 'sam_denoised',
                                            branch_id='sam_denoised')
                classified = classify_lwnet(after, lwnet, self.root, TAXONOMY, self.root / 'real_classified',
                                            branch_id='lwnet_denoised', spec=LWNetSpec(3, 2))
                self.assertEqual(sam_original.input_cube, lwnet_original.input_cube)
                self.assertEqual(sam_denoised.input_cube, classified.input_cube)
                self.assertNotEqual(sam_original.input_cube, sam_denoised.input_cube)
                self.assertTrue((np.load(self.root / 'real_classified' / classified.class_map.path) == 2).all())
                with self.assertRaises(ContractError):
                    classify_lwnet(after, lwnet, self.root, TAXONOMY, self.root / 'wrong_stage', spec=LWNetSpec(3, 2))

    def test_strict_state_loading_supports_unprefixed_n2n_and_rejects_lwnet_collision(self):
        archive, axis = self.archive(channels=17, mixed=False)
        ref, bundle = self.bundle('n2n4m', axis, backend='state_dict', weights_format='state_dict',
                                  architecture_version='Noise2Noise1D', architecture={'kernel_size': 3, 'depth': 1, 'num_blocks': 1})
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with open_prepared(archive) as view:
                plan = load_plan(view, ref, self.root, 'n2n4m')
                model = _native_architecture(plan, 17)
                torch.save(model.state_dict(), bundle.weights.path)  # untrained synthetic checkpoint only
                ref = self.rewrite_bundle(ref, replace(bundle, weights=self.ref(Path(bundle.weights.path), 'weights')))
                result = denoise_n2n4m(view, ref, self.root, self.root / 'native', spec=N2N4MSpec(2))
                self.assertEqual(result.cube.shape, view.cube.shape)
                self.assertTrue(np.isfinite(np.load(self.root / 'native/cube.npy')).all())
            def weights(path):
                torch.save({'weight': torch.ones(2), 'module.weight': torch.ones(2)}, path)
            bad, _ = self.bundle('lwnet', axis, backend='state_dict', weights_format='state_dict',
                                  architecture_version='LWNet_1', patch_size=13, output_kind='log_probabilities',
                                  weights_writer=weights)
            with open_prepared(archive) as view, self.assertRaisesRegex(ContractError, 'collision'):
                classify_lwnet(view, bad, self.root, TAXONOMY, self.root / 'collision', spec=LWNetSpec(13, 2))
        finally:
            torch.set_num_threads(previous_threads)

    def test_lwnet_prefixed_checkpoint_and_log_probabilities_are_not_relabelled_by_head_index(self):
        archive, axis = self.archive(channels=17, mixed=False)
        def weights(path):
            torch.save({'state_dict': {'module.weight': torch.tensor([1., -1.])}}, path)
        ref, _ = self.bundle('lwnet', axis, backend='state_dict', weights_format='wrapped_state_dict',
                              architecture_version='LWNet_1', patch_size=13, output_kind='log_probabilities',
                              weights_writer=weights)
        with open_prepared(archive) as view, patch('modules.cube_adapters.backends._native_architecture',
                                                  return_value=TinyNativeClassifier()):
            result = classify_lwnet(view, ref, self.root, TAXONOMY, self.root / 'wrapped', spec=LWNetSpec(13, 2))
            self.assertTrue((np.load(self.root / 'wrapped' / result.class_map.path) == 2).all())

    def test_invalid_unseen_channel_indices_are_rejected_before_inference(self):
        archive, axis = self.archive()
        with open_prepared(archive) as view:
            for i, indices in enumerate(([4], [-1], [True], [1, 1], [2, 1], None)):
                with self.subTest(indices=indices):
                    ref, _ = self.bundle('n2n4m', axis, name=f'model_{i}', stage2_unseen_channel_indices=indices)
                    with self.assertRaisesRegex(ContractError, 'Invalid stage-2 unseen channel indices'):
                        load_plan(view, ref, self.root, 'n2n4m')

    def test_scaler_shape_values_and_target_taxonomy_are_checked_before_inference(self):
        archive, axis = self.archive()
        with open_prepared(archive) as view, patch('modules.cube_adapters.neural.load_backend') as backend:
            for index, scaler in enumerate(((np.zeros(3), np.ones(3)), (np.zeros(4), np.zeros(4)),
                                            (np.full(4, np.nan), np.ones(4)))):
                ref, _ = self.bundle('n2n4m', axis, name='bad_scaler_' + str(index),
                                      normalization='standardize_npz', scaler=scaler)
                with self.assertRaises(ContractError):
                    denoise_n2n4m(view, ref, self.root, self.root / 'never')
            ref, _ = self.bundle('lwnet', axis)
            with self.assertRaises(AdapterUnavailable) as error:
                classify_lwnet(view, ref, self.root, replace(TAXONOMY, version='other'), self.root / 'never',
                               spec=LWNetSpec(3, 2))
            self.assertEqual(error.exception.reason_code, 'taxonomy_mismatch')
            backend.assert_not_called()
            self.assertFalse((self.root / 'never').exists())

    def test_adapter_imports_do_not_load_torch_legacy_wrappers_or_create_output(self):
        empty = self.root / 'empty'
        empty.mkdir()
        project = Path(__file__).resolve().parents[1]
        code = ('import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); '
                'import modules.cube_adapters.sam, modules.cube_adapters.neural; '
                'assert not any(name in sys.modules for name in '
                '["torch", "modules.cube_splitter", "modules.lwnet_module", "modules.n2n4m_module"]); '
                'assert list(Path.cwd().iterdir()) == []')
        result = subprocess.run([sys.executable, '-B', '-c', code, str(project)], cwd=empty,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
