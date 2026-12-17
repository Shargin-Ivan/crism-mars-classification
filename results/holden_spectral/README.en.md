# Holden Crater. Which predictions changed after denoising?

[Русская версия](README.md) · [Scores](metrics.csv) · [Per-mineral results](by_class.csv) · [Timings](timings.csv)

SAM gave **17,952 correct predictions out of 20,090** (89.36%) with the 25 + 25 N2N4M weights and selective restoration of measured values. LWNet performed best on the original cube with the 50 + 50 weights (37.91%). We chose the wavelength interval after examining errors on Holden. These results describe this scene and cannot establish generalization to new observations.

## Paired runs

Each run covers the full 418 × 595 × 440 Holden cube (FRT0000580C). SAM and LWNet both classify the original cube. We run N2N4M once and classify its output twice, with and without restoration. The paired runs use identical weights, coordinates and masks. The module restores measured L-detector I/F values for 3,600 ≤ λ < 3,900 nm. This affects 41 channels on Holden. It preserves the spectral axis and missing values. LWNet receives the corrected values across the entire 19 × 19 patch before normalization, with reflection at the image boundary. SAM uses 28 MICA references and a 0.15 rad threshold.

| Classifier | Epochs per stage | Original | N2N4M | N2N4M with restoration |
|---|---|---:|---:|---:|
| SAM | 25 + 25 | 83.85% | 27.51% | **89.36%** |
| SAM | 50 + 50 | 83.85% | 18.25% | 86.07% |
| LWNet | 25 + 25 | 32.32% | 1.20% | 30.66% |
| LWNet | 50 + 50 | **37.91%** | 3.98% | 28.05% |

![25 epochs per stage](epochs25.png)

![50 epochs per stage](epochs50.png)

All scores use the same 20,090 labelled pixels. Macro-F1 gives equal weight to the six labelled minerals. SAM with the 50 + 50 denoiser and restoration improved overall accuracy relative to the original cube, while macro-F1 fell from 0.7213 to 0.6940.

## Gains and losses

[Relative to the original cube](raw_transitions.csv), denoising plus restoration corrected 1,372 SAM errors and lost 266 correct answers at 25 + 25, a net gain of 1,106. At 50 + 50 the gain was 446. LWNet gained 428 and lost 761 at 25 + 25. At 50 + 50 all 5,636 correct predictions were already correct on the original cube and 1,980 correct answers were lost.

[Relative to the same denoised cube](paired.csv), restoration corrected 5,919 and 4,836 LWNet errors without losing any correct predictions. For SAM, 12,469 and 13,689 errors were corrected and 44 and 64 new errors appeared, respectively.

## Why test this interval?

- [Global mixing](alpha/comparison.csv) selected α = 0 on NF/UP for both fine-tuned denoisers. That setting returns the entire original spectrum.
- [Training stages](stages/scores.csv). On the 440-channel grid, Plebani checkpoints using 310 matched channels and an estimated background yielded 80.43% and 79.80% with SAM (the `ratio_plebani25` and `ratio_plebani50` rows). After NF/UP the archived full-axis runs yielded 27.49% and 18.23%. The weights, input representation and spectral coverage changed together.
- [Band interventions](stages/stage_bands.csv) indicated strong sensitivity to the long-wavelength L channels. [Wavelength mask](spectral_axis.csv) · [Channel counts by scene](transfer/channels.csv).
- [Transfer check](transfer/metrics.csv). On held-out regions within NF (1,402 pixels) and UP (3,470), raw SAM scored 98.07% and 97.67%. With the 25 + 25 denoiser and restoration the scores were 54.42% and 84.64%. With 50 + 50 they were 77.75% and 73.60%. Other regions of these scenes were used for training.

The archived H100 output yielded 17,955 correct SAM predictions with restoration (89.37%) for the shorter run. The paired GTX 1080 Ti run yielded 17,952 (89.36%). The earlier [boundary reconstruction](https://github.com/Shargin-Ivan/crism-mars-classification/tree/ac555a0358517ed0e935911c2228b3b4ae5101f4/results/holden_edges) counted 6,494 and 7,617 correct original-cube LWNet predictions. The full GTX runs counted 6,493 and 7,616. Both tables and images here use the paired GTX runs.

## Verify or reproduce

Run `python verify.py` from this directory with Python and NumPy to check the hashes and recompute the accuracy, macro-F1, mineral scores and paired transitions from all 12 maps. Run `python plot.py` with Matplotlib to regenerate the figures. [25 + 25 arrays](epochs25.npz) · [50 + 50 arrays](epochs50.npz) · [Class IDs](classes.json) · [Provenance](provenance.json).

After [restoring the data and weights](https://github.com/Shargin-Ivan/crism-mars-classification/blob/main/README.en.md), run the following commands from the repository root.

```bash
python infer.py --weights 25 --scene hymars_hc --preserve-l-band --paired-control
python infer.py --weights 50 --scene hymars_hc --preserve-l-band --paired-control
```

The four primary branches took 37 min 18 s and 35 min 20 s on one GTX 1080 Ti. [Timings](timings.csv) list analysis, plotting and the two optional control maps separately.
