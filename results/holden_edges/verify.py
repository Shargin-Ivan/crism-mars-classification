"""Reconstruct and verify the Holden border experiment using only NumPy and Git files."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
BRANCHES = ("lwnet_original", "lwnet_denoised")


def verify_file(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def reconstruct():
    manifest = json.loads((HERE / "provenance.json").read_text(encoding="utf-8"))
    patch_file = HERE / "reflected_border.npz"
    verify_file(patch_file, manifest["border_sha256"])
    with np.load(patch_file, allow_pickle=False) as predictions:
        for epochs in ("25", "50"):
            archive = HERE.parent / f"epochs{epochs}" / "hymars_hc" / "maps.npz"
            verify_file(archive, manifest["series"][epochs]["archive_sha256"])
            with np.load(archive, allow_pickle=False) as original:
                ground = original["gt_labels"]
                roi = original["gt_evaluation_mask"]
                rim = np.ones(ground.shape, dtype=bool)
                rim[9:-9, 9:-9] = False
                if (roi.sum(), rim.sum(), (roi & rim).sum()) != (20090, 17910, 1493):
                    raise ValueError("Unexpected evaluation mask or image geometry")
                if np.unique(ground[rim & roi]).tolist() != [33]:
                    raise ValueError("Unexpected ground truth on the rim")
                for branch in BRANCHES:
                    old = original[branch + "_class_map"]
                    reasons = original[branch + "_rejection_reason"]
                    if not np.array_equal(rim, reasons == 3) or not np.all(old[rim] == -1):
                        raise ValueError("Historical border status does not match the experiment")
                    labels = old.copy()
                    codes = reasons.copy()
                    rim_labels = predictions[f"epochs{epochs}_{branch}"]
                    if rim_labels.shape != (17910,) or not ((rim_labels >= 0) & (rim_labels < 39)).all():
                        raise ValueError("Invalid reflected border predictions")
                    labels[rim] = rim_labels
                    codes[rim] = 0
                    counts = {
                        "gt_total": int(roi.sum()), "border_gt": int((rim & roi).sum()),
                        "reject_correct": int(((old == ground) & roi).sum()),
                        "reflect_correct": int(((labels == ground) & roi).sum()),
                        "border_correct": int(((labels == ground) & roi & rim).sum()),
                        "reject_gt_answers": int(((reasons == 0) & roi).sum()),
                        "reflect_gt_answers": int(((codes == 0) & roi).sum()),
                    }
                    yield epochs, branch, counts, labels, codes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optionally create an NPZ with four full maps and reason arrays")
    args = parser.parse_args()
    with (HERE / "comparison.csv").open(encoding="utf-8", newline="") as handle:
        expected = {(row["epochs"], row["branch"]): row for row in csv.DictReader(handle)}
    rebuilt = {}
    checked = set()
    for epochs, branch, counts, labels, reasons in reconstruct():
        row = expected[epochs, branch]
        if any(value != int(row[key]) for key, value in counts.items()):
            raise ValueError(f"Comparison mismatch: {epochs}, {branch}")
        checked.add((epochs, branch))
        print(f"{epochs:>2} {branch:<14} {counts['reject_correct']:5} -> {counts['reflect_correct']:5} / "
              f"{counts['gt_total']}   rim {counts['border_correct']} / {counts['border_gt']}")
        if args.output:
            rebuilt[f"epochs{epochs}_{branch}_class_map"] = labels
            rebuilt[f"epochs{epochs}_{branch}_rejection_reason"] = reasons
    if checked != set(expected):
        raise ValueError("Unexpected comparison rows")
    if args.output:
        with args.output.open("xb") as handle:
            np.savez_compressed(handle, **rebuilt)


if __name__ == "__main__":
    main()
