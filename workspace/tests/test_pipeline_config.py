from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from modules.pipeline_config import config_from_dict, load_config
from modules.pipeline_contracts import BRANCHES, ContractError


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/pipelines/four_branches.json'


def reference(name):
    return {'artifact_id': name, 'path': name + '.json', 'sha256': 'a' * 64}


class PipelineConfigTests(unittest.TestCase):
    def setUp(self):
        self.document = json.loads(CONFIG.read_text(encoding='utf-8'))

    def test_committed_config_has_four_routes_whole_scene_and_no_bound_models(self):
        config = load_config(CONFIG)
        self.assertEqual(config.branches, BRANCHES)
        self.assertEqual(config.preparation.spectral_profile, 'full_cube')
        self.assertIsNone(config.preparation.crop)
        self.assertFalse(config.preparation.split_detectors)
        self.assertFalse(config.preparation.split_plebani)
        self.assertFalse(config.execution.gpu_allowed)
        self.assertEqual(config.execution.device, 'cpu')
        self.assertEqual(len(config.missing_bindings), 5)
        self.assertEqual(config.to_dict(), self.document)
        with self.assertRaisesRegex(ContractError, 'Unbound'):
            load_config(CONFIG, require_ready=True)
        with self.assertRaises(ContractError):
            replace(config, configuration_state='ready')

    def test_branch_removal_addition_rerouting_or_per_branch_weights_are_rejected(self):
        changes = []
        missing = deepcopy(self.document)
        del missing['branches']['lwnet_original']
        changes.append(missing)
        extra = deepcopy(self.document)
        extra['branches']['sam_ratioed'] = {'input': 'denoised', 'classifier': 'sam'}
        changes.append(extra)
        rerouted = deepcopy(self.document)
        rerouted['branches']['lwnet_original']['input'] = 'denoised'
        changes.append(rerouted)
        resources = deepcopy(self.document)
        resources['branches']['lwnet_denoised']['weights'] = 'other.pth'
        changes.append(resources)
        for changed in changes:
            with self.subTest(changed=changed['branches']), self.assertRaises(ContractError):
                config_from_dict(changed)

    def test_lwnet_defaults_to_reflection_and_accepts_explicit_historical_policy(self):
        self.assertEqual(config_from_dict(self.document).lwnet.border_policy, 'reflect')
        del self.document['lwnet']['border_policy']
        self.assertEqual(config_from_dict(self.document).lwnet.border_policy, 'reflect')
        self.document['lwnet']['border_policy'] = 'bundle'
        self.assertEqual(config_from_dict(self.document).lwnet.border_policy, 'bundle')
        self.document['lwnet']['border_policy'] = 'reject'
        self.assertEqual(config_from_dict(self.document).lwnet.border_policy, 'reject')
        self.document['lwnet']['border_policy'] = 'wrap'
        with self.assertRaisesRegex(ContractError, 'border_policy'):
            config_from_dict(self.document)

    def test_historical_sam_profile_keeps_full_denoising(self):
        del self.document['sam']['denoised_alpha']
        del self.document['sam']['preserve_l_3600_3900_nm']
        self.assertEqual(config_from_dict(self.document).sam.denoised_alpha, 1)
        self.assertFalse(config_from_dict(self.document).sam.preserve_l_3600_3900_nm)
        for value in (-.1, 1.1, True, float('nan'), float('inf')):
            self.document['sam']['denoised_alpha'] = value
            with self.subTest(value=value), self.assertRaisesRegex(ContractError, 'denoised_alpha'):
                config_from_dict(self.document)

    def test_lwnet_preservation_is_independent_and_defaults_off_for_old_profiles(self):
        key = 'preserve_l_3600_3900_nm'
        del self.document['lwnet'][key]
        self.document['sam'][key] = True
        self.assertFalse(config_from_dict(self.document).lwnet.preserve_l_3600_3900_nm)
        self.document['sam'][key] = False
        self.document['lwnet'][key] = True
        config = config_from_dict(self.document)
        self.assertTrue(config.lwnet.preserve_l_3600_3900_nm)
        self.assertFalse(config.sam.preserve_l_3600_3900_nm)
        self.document['lwnet'][key] = 1
        with self.assertRaisesRegex(ContractError, 'preserve_l'):
            config_from_dict(self.document)

    def test_original_l_window_requires_an_explicit_boolean(self):
        self.document['sam']['preserve_l_3600_3900_nm'] = True
        self.assertTrue(config_from_dict(self.document).to_dict()['sam']['preserve_l_3600_3900_nm'])
        for value in (1, 'false', None):
            self.document['sam']['preserve_l_3600_3900_nm'] = value
            with self.subTest(value=value), self.assertRaisesRegex(ContractError, 'preserve_l'):
                config_from_dict(self.document)

    def test_subcubes_crop_reordering_and_typo_flags_cannot_be_enabled(self):
        for key, value in (('crop', [0, 0, 100, 100]), ('split_detectors', True),
                           ('split_plebani', True), ('split_detectors', 0),
                           ('preserve_channel_order', False), ('spectral_profile', 'plebani350'),
                           ('split_detector', False)):
            document = deepcopy(self.document)
            document['preparation'][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ContractError):
                config_from_dict(document)

    def test_invalid_numeric_types_parameters_and_gpu_implicit_enable_fail(self):
        for section, key, value in (
                ('execution', 'device', 'cuda'), ('execution', 'gpu_allowed', 'false'),
                ('execution', 'num_workers', True), ('execution', 'seed', -1),
                ('sam', 'threshold_radians', float('nan')), ('sam', 'min_valid_fraction', 1.1),
                ('sam', 'min_valid_bands', False), ('lwnet', 'patch_size', 18),
                ('lwnet', 'batch_size', 0), ('n2n4m', 'batch_size', 1.5)):
            document = deepcopy(self.document)
            document[section][key] = value
            with self.subTest(section=section, key=key), self.assertRaises(ContractError):
                config_from_dict(document)

    def test_ready_requires_pinned_refs_but_gt_is_optional_for_inference(self):
        doc = deepcopy(self.document)
        doc['configuration_state'] = 'ready'
        doc['scene_manifest'] = reference('scene')
        doc['taxonomy'] = reference('taxonomy')
        for name in doc['resources']:
            doc['resources'][name] = reference(name)
        config = config_from_dict(doc, require_ready=True)
        self.assertEqual(config.missing_bindings, ())
        self.assertIsNone(config.evaluation.ground_truth)
        self.assertEqual(config_from_dict(config.to_dict()), config)
        for bad in ('<checkpoint>', {'artifact_id': 'model', 'path': 'model.pth', 'sha256': 'bad'}):
            changed = deepcopy(doc)
            changed['resources']['lwnet_bundle'] = bad
            with self.assertRaises(ContractError):
                config_from_dict(changed)

    def test_config_and_returned_serialization_do_not_share_mutable_containers(self):
        config = config_from_dict(self.document)
        self.document['branches']['sam_original']['input'] = 'denoised'
        self.assertEqual(config.branches['sam_original'].input, 'prepared')
        exported = config.to_dict()
        exported['branches'].clear()
        self.assertEqual(len(config.branches), 4)
        with self.assertRaises(TypeError):
            config.branches['sam_original'] = config.branches['sam_denoised']

    def test_json_duplicate_keys_constants_unknown_fields_and_missing_sections_fail(self):
        malformed = [CONFIG.read_text(encoding='utf-8').replace('"seed": 0', '"seed": 0, "seed": 1'),
                     CONFIG.read_text(encoding='utf-8').replace('"seed": 0', '"seed": NaN')]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'config.json'
            for content in malformed:
                path.write_text(content, encoding='utf-8')
                with self.assertRaises(ContractError):
                    load_config(path)
        for document in ({**self.document, 'schema_version': True},
                         {**self.document, 'output_rooot': 'output'},
                         {k: v for k, v in self.document.items() if k != 'resources'}):
            with self.assertRaises(ContractError):
                config_from_dict(document)

    def test_import_and_validation_do_not_load_models_splitters_or_create_stores(self):
        script = (
            'import sys; from pathlib import Path; '
            'from modules.pipeline_config import load_config; '
            'load_config(sys.argv[1]); '
            'assert not any(m in sys.modules for m in '
            '["torch", "main", "modules.cube_splitter", "modules.lwnet_module", "modules.n2n4m_module"]); '
            'assert list(Path.cwd().iterdir()) == []'
        )
        # Isolated cwd: even import-time directory creation would be detected.
        with tempfile.TemporaryDirectory() as folder:
            boot = 'import sys; sys.path.insert(0, sys.argv.pop(1)); ' + script
            result = subprocess.run([sys.executable, '-B', '-c', boot, str(ROOT), str(CONFIG)],
                                    cwd=folder, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
