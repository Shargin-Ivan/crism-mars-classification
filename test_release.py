"""Small offline checks for data delivery, frozen profiles and campaign comparison."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import data_parts
import frozen_reference
import run_experiment as experiment
from infer import profile
from modules.pipeline_contracts import ArtifactRef
from modules.resource_store import ResourceStore, decode_contract


class ReleaseTests(unittest.TestCase):
    def test_data_parts_roundtrip_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work, parts = root / "workspace", root / "parts"
            work.mkdir()
            data = b"science"
            names = ["cube.img", "another/cube.img"]
            rows = [{"path": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()} for name in names]
            (work / "input_inventory.json").write_text(json.dumps({"files": rows}))
            (root / "large_inputs.json").write_text(json.dumps(names))
            for name in names:
                (work / name).parent.mkdir(exist_ok=True)
                (work / name).write_bytes(data)
            with patch.multiple(data_parts, ROOT=root, WORK=work, PART_BYTES=4):
                data_parts.transfer("pack", parts)
                self.assertEqual(len(list(parts.iterdir())), 2)
                for name in names:
                    (work / name).unlink()
                data_parts.transfer("restore", parts)
                for name in names:
                    self.assertEqual((work / name).read_bytes(), data)
                    (work / name).unlink()
                next(parts.glob("*.000")).write_bytes(b"xxxx")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    data_parts.transfer("restore", parts)
                self.assertFalse((work / names[0]).exists())

    def test_nine_frozen_profiles(self):
        store = ResourceStore(experiment.HERE)
        for version in ("standard", "25", "50"):
            for scene in experiment.SCENES:
                cfg = profile(version, scene)
                expected = "reflect"
                self.assertEqual(cfg["lwnet"]["border_policy"], expected)
                for model in experiment.MODELS:
                    reference = decode_contract(ArtifactRef, cfg["resources"][model + "_bundle"])
                    bundle = store.model_bundle(reference, algorithm=model)
                    self.assertEqual(bundle.algorithm, model)

    def test_preservation_is_opt_in_for_both_classifiers(self):
        for weights in ("25", "50"):
            base = profile(weights, "hymars_hc")
            protected = profile(weights, "hymars_hc", preserve_l_band=True)
            for name in ("sam", "lwnet"):
                self.assertFalse(base[name]["preserve_l_3600_3900_nm"])
                self.assertTrue(protected[name]["preserve_l_3600_3900_nm"])
            self.assertEqual(base["resources"], protected["resources"])
            self.assertEqual(base["n2n4m"], protected["n2n4m"])
            self.assertEqual(protected["lwnet"]["border_policy"], "reflect")

    def test_historical_mineral_border_policy(self):
        cfg = profile("50", "hymars_hc", "reject")
        self.assertEqual(cfg["lwnet"]["border_policy"], "reject")
        with self.assertRaisesRegex(ValueError, "mineral weights"):
            profile("standard", "hymars_hc", "reflect")

    def test_control_reuses_cube_and_preserves_run(self):
        from runpy import run_path
        from infer import paired_control
        from modules.resource_store import read_json
        from modules.run_store import write_manifest

        fixture = run_path(str(experiment.WORK / "tests/test_pipeline_runner.py"))["PipelineRunnerTests"]()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        cfg = read_json(fixture.config)
        for algorithm in ("sam", "lwnet"):
            cfg[algorithm]["preserve_l_3600_3900_nm"] = True
        write_manifest(fixture.config, cfg)
        run = fixture.run_pipeline()
        self.assertEqual(fixture.manifests(run)[0]["status"], "completed")
        with patch("modules.cube_adapters.neural.load_backend", side_effect=fixture.backend):
            folder = paired_control(run)
        for branch in ("sam_denoised", "lwnet_denoised"):
            full = read_json(run / "maps" / branch / "manifest.json")
            control = read_json(folder / branch / "manifest.json")
            for key in ("input_cube", "resource"):
                self.assertEqual(full["result"][key], control["result"][key])
            self.assertEqual(full["parameters"]["preserved_source_channel_indices"], [2])
            self.assertFalse(control["parameters"].get("preserved_source_channel_indices"))
        self.assertEqual(fixture.manifests(run)[0]["status"], "completed")
        with self.assertRaises(FileExistsError):
            paired_control(run)

    def test_frozen_reference(self):
        steps = frozen_reference.verified_steps(experiment.HERE / "reference25")
        self.assertEqual(set(steps), {f"{phase}/{scene}" for phase in ("before", "after") for scene in experiment.SCENES})


if __name__ == "__main__":
    unittest.main()
