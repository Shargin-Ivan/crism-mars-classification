"""Run the four branches with frozen standard, 25+25 or 50+50 weights."""
import argparse
from pathlib import Path
import time

import run_experiment as experiment
from modules.pipeline_config import config_from_dict
from modules.pipeline_runner import run_pipeline
from modules.run_store import read_run_manifest
from modules.resource_store import ResourceStore


def profile(version, scene, border_policy=None, *, preserve_l_band=False):
    if border_policy is not None and (
        version == "standard" or border_policy not in ("reflect", "reject")
    ):
        raise ValueError("Border override requires mineral weights and reflect or reject")
    config = experiment.base_config(scene)
    for classifier in ("sam", "lwnet"):
        config[classifier]["preserve_l_3600_3900_nm"] = preserve_l_band
    if version == "standard":
        return config
    scene_id = experiment.read(Path(config["scene_manifest"]["path"]))["scene_id"]
    for model in experiment.MODELS:
        folder = experiment.HERE / "weights" / version / model / "hymars_full" / "bundles"
        matches = []
        for path in sorted(folder.glob("*/bundle.json")):
            preprocessing = experiment.read(path.parent / "preprocessing.json")
            if preprocessing["parameters"]["scene_binding"]["target_scene_id"] == scene_id:
                matches.append(path)
        if len(matches) != 1:
            raise ValueError(f"Expected one {model} bundle for {scene_id}, found {len(matches)}")
        path = matches[0]
        config["resources"][model + "_bundle"] = {
            "artifact_id": experiment.read(path)["bundle_id"],
            "path": str(path),
            "sha256": experiment.digest(path),
        }
    config["n2n4m"]["batch_size"] = 128
    config["lwnet"]["border_policy"] = border_policy or "reflect"
    return config


def paired_control(run):
    """Reuse the saved prepared cube, N2N4M output and weights, changing only the band policy."""
    from dataclasses import replace
    from modules.cube_adapters.common import open_denoised, open_prepared
    from modules.cube_adapters.neural import classify_lwnet
    from modules.cube_adapters.sam import classify_sam
    from modules.pipeline_config import load_config
    from modules.pipeline_contracts import Taxonomy

    cfg = load_config(run / "config.resolved.json", require_ready=True)
    if not (cfg.sam.preserve_l_3600_3900_nm and cfg.lwnet.preserve_l_3600_3900_nm):
        raise ValueError("Both denoised branches must preserve the band in the main run")
    taxonomy, _ = ResourceStore(run).load_contract(cfg.taxonomy, Taxonomy)
    archive = experiment.read(run / "execution.json")["stages"]["preparation"]["archive"]
    folder = run / "control-maps"
    folder.mkdir(exist_ok=False)
    with open_prepared(archive) as raw, open_denoised(raw, run / "processed/n2n4m") as denoised:
        for branch, classify, resource, settings in (
            ("sam_denoised", classify_sam, cfg.resources.sam_library, cfg.sam),
            ("lwnet_denoised", classify_lwnet, cfg.resources.lwnet_bundle, cfg.lwnet),
        ):
            classify(denoised, resource, run, taxonomy, folder / branch, branch_id=branch,
                     spec=replace(settings, preserve_l_3600_3900_nm=False), execution=cfg.execution)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, choices=("standard", "25", "50"))
    parser.add_argument("--scene", required=True, choices=experiment.SCENES)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--lwnet-batch", type=int)
    parser.add_argument("--n2n4m-batch", type=int)
    parser.add_argument("--border-policy", choices=("reflect", "reject"),
                        help="Mineral LWNet only: reflect (default) or historical reject")
    parser.add_argument("--preserve-l-band", action="store_true",
                        help="Restore measured L channels in [3600, 3900) nm after N2N4M for both classifiers")
    parser.add_argument("--paired-control", action="store_true",
                        help="Also classify the same denoised cube without preservation, under control-maps/")
    parser.add_argument("--check", action="store_true", help="Verify model references without classifying the cube")
    args = parser.parse_args()
    if args.weights == "standard" and args.border_policy is not None:
        parser.error("--border-policy applies only to fine-tuned mineral LWNet")
    if args.paired_control and not args.preserve_l_band:
        parser.error("--paired-control requires --preserve-l-band")
    config = profile(args.weights, args.scene, args.border_policy, preserve_l_band=args.preserve_l_band)
    config["execution"].update(device=args.device, gpu_allowed=args.device != "cpu")
    for name, batch in (("n2n4m", args.n2n4m_batch), ("lwnet", args.lwnet_batch)):
        if batch is not None:
            if batch < 1:
                parser.error("Batch size must be positive")
            config[name]["batch_size"] = batch
    root = experiment.HERE / "outputs" / args.weights / args.scene
    config["stores"]["results_root"] = str(root)
    path = root / "profiles" / f"{time.time_ns()}.json"
    ready = config_from_dict(config, require_ready=True)
    store = ResourceStore(path.parent)
    for model in experiment.MODELS:
        store.model_bundle(getattr(ready.resources, model + "_bundle"), algorithm=model)
    if args.check:
        print(f"{args.weights} / {args.scene}: model bindings verified")
        return
    experiment.save(path, config)
    run = run_pipeline(path)
    manifest = read_run_manifest(run, verify_artifacts=True)
    if manifest["status"] != "completed" or any(
        manifest["branches"][name]["status"] != "completed" for name in experiment.BRANCHES
    ):
        raise RuntimeError(f"Inspect branch statuses in {run / 'execution.json'}")
    if args.paired_control:
        print("Control maps:", paired_control(run), flush=True)
    from analysis.whole_cube import analyze_run
    from analysis.visualize_comparison import render_analysis
    report = render_analysis(analyze_run(run)) / "report.html"
    print(report)


if __name__ == "__main__":
    main()
