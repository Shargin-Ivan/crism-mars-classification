# How image boundaries affect LWNet on Holden Crater

[Русская версия](README.md)

The mineral LWNet in release v1.0.0 used 19 × 19 patches. Its `reject` policy skipped centres whose patch crossed the image boundary. On FRT0000580C (418 × 595 pixels, 440 channels), the nine-pixel rim contains 17,910 centres. Ground truth is available for 1,493 of these, all labelled high-calcium pyroxene (class 33).

The comparison uses the same cubes, checkpoints, normalisation, class IDs and ground truth. The `reflect` policy mirrors spatial coordinates for both measurements and validity masks. Missing bands stay masked. Interior labels and rejection codes are identical to the archived maps. The original Salinas classifier already returned labels at the annotated boundary and uses a terrestrial taxonomy.

| Epochs per stage | LWNet input | Correct with reject / 20,090 | Correct with reflect / 20,090 | Correct on labelled rim with reflect |
|---|---|---:|---:|---:|
| 25 + 25 | Original cube | 5,015 (24.96%) | 6,494 (32.32%) | 1,479 / 1,493 |
| 25 + 25 | After N2N4M | 241 (1.20%) | 241 (1.20%) | 0 / 1,493 |
| 50 + 50 | Original cube | 6,124 (30.48%) | 7,617 (37.91%) | 1,493 / 1,493 |
| 50 + 50 | After N2N4M | 800 (3.98%) | 800 (3.98%) | 0 / 1,493 |

Overall accuracy includes rejections in the denominator. Labelled centres with a prediction increased from 18,597 to 20,090 in all four cases. With 50 + 50 weights, raw-cube LWNet assigned **all 17,910 rim pixels** to high-calcium pyroxene. Only the annotated subset can be scored. There is no fourth independently labelled scene. The two unlabelled demonstrations support coverage and agreement measurements.

![Historical rejected rim and the annotated centres on Holden](border_ground_truth.png)

![Correct and incorrect predictions at labelled border centres](reflect_outcomes.png)

Denoising has a separate limitation. After 50 + 50 epochs, N2N4M followed by SAM changed 13,475 previously correct Holden predictions into errors and corrected 291 errors compared with raw-cube SAM. At all 13,475 centres SAM accepted a different MICA reference within the angle threshold. The cause of the spectral change in the fine-tuned denoiser remains unresolved.

## Reproduction

From the repository root, use Python and NumPy to verify the SHA-256 digests, rim geometry and counts. The second command also reconstructs four full label maps and their rejection codes in a new file.

```sh
python results/holden_edges/verify.py
python results/holden_edges/verify.py --output holden_reflect.npz
```

To run inference again with the installed cubes and weights, choose one of the commands below. Mineral LWNet now defaults to `reflect`. Select `reject` to reproduce the boundary rule from v1.0.0. Use `--weights 25` for the 25 + 25 series. The setting applies to both mineral LWNet branches.

```sh
python infer.py --weights 50 --scene hymars_hc --border-policy reflect
python infer.py --weights 50 --scene hymars_hc --border-policy reject
```

[Machine-readable counts](comparison.csv) · [Run IDs and SHA-256](provenance.json) · [Historical release](https://github.com/Shargin-Ivan/crism-mars-classification/releases/tag/v1.0.0) · [Data and weights setup](../../docs/RUN.md)
