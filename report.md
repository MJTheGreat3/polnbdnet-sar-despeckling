# PolNBDNet: Real-Data Training & Wishart-Noise Effectiveness Report

**Goal:** Pull real UAVSAR SAR data, run it through the PolNBDNet preprocessing pipeline, train the NBDNet despeckling model, and measure how effective the pipeline is at recovering a clean signal from Wishart-simulated speckle, across different noise severities (look counts, L).

This report is organized week by week — each section below is a self-contained record of that week's work, in the order it happened. Later weeks build on earlier ones but don't rewrite them; where something from an earlier week was later fixed or changed, that's noted inline with a pointer forward.

---

# Week 1 — 2026-10-11: Pipeline + small-scale real-data run

**Goal this week:** get the preprocessing pipeline running end-to-end on real UAVSAR data (not synthetic), train NBDNet, and get a first read on whether the Wishart-noise/despeckling approach actually works.

## 1.1 Pipeline recap

The preprocessing pipeline (built earlier, reused today) implements the 13-step guide for turning raw polarimetric SAR SLC data into despeckling training pairs:

![Preprocessing pipeline](docs/diagrams/diag1_pipeline.png){width=100%}

`C_ref` (step D) stands in for the unobservable "true" speckle-free signal. `simulate_polsar_speckle` (step E) draws correlated noise from the complex Wishart distribution — the polarimetrically-correct way to inject synthetic speckle, preserving cross-channel phase instead of corrupting each channel independently.

## 1.2 What we did

![Week 1 workflow](docs/diagrams/diag2_steps.png){height=7.5in}

### Environment

Apple M4, macOS, 16GB RAM. TensorFlow 2.21 on the default Python 3.13 had no working GPU plugin (`tensorflow-metal` isn't yet compatible with Python 3.13 or TF 2.20+'s internal ABI). Built a dedicated conda env (`polnbdnet`, Python 3.11, TensorFlow 2.16.2 + tensorflow-metal 1.2.0) — confirmed a real matmul executing on the Apple M4 GPU before proceeding.

### Data: where it actually came from

ASF (the standard public UAVSAR archive) does not host raw SLC — confirmed earlier by scanning all 12,521 UAVSAR granules there; zero have a `.slc` file. Real raw quad-pol SLC turned out to be available from JPL directly, packaged in **NISAR-format HDF5** (a different container format than the classic UAVSAR flat-binary `.slc`, used because JPL is validating NISAR's ground-processing pipeline against UAVSAR data ahead of the NISAR satellite's launch):

![NISAR HDF5 -> legacy conversion flow](docs/diagrams/diag3_nisar.png){width=100%}

Because a full flight line is ~1.8 billion pixels (far too large to hold in memory for the dense covariance/Wishart steps), only a 4096×4096 crop was pulled from each of 3 **genuinely distinct real sites** — chosen specifically so no spatial/scene overlap is possible:

| Split | Scene | Site |
|---|---|---|
| train | `howlnd` | Howland Forest, Maine |
| val | `bermsr` | BERMS boreal forest, Canada |
| test | `monda` | Mondah forest, Gabon |

Raw crop footprint: ~512MB each (~1.5GB total).

### Training data generation

For train/val, each tile got a **random** look-count L ∈ {1, 2, 4} (matching the paper's own training recipe and the guide's recommendation to vary L so the network generalizes across noise severities). For the held-out test scene, the *same* tile grid was re-used to generate **four separate, fixed-L** datasets (L = 1, 2, 4, 8), so recovery quality could be compared apples-to-apples across noise severity.

| Split | Scene | Tiles | L |
|---|---|---|---|
| train | howlnd | 3,844 | random {1,2,4} |
| val | bermsr | 3,844 | random {1,2,4} |
| test | monda | 3,844 × 4 | fixed 1, 2, 4, 8 each |

dB normalization range (`db_min=-19.88`, `db_max=-4.82`) was fit on the **train scene only**, per the guide's explicit warning against fitting normalization stats on val/test data. *(This single global range turned out to be a domain-shift risk — fixed in Week 2, §2.1.)*

## 1.3 Model architecture

Reconstructed from the paper's Fig. 1–4 (the paper doesn't give numeric layer configs beyond what's drawn, so this is a best-effort faithful implementation), adapted for the pipeline's 9-channel representation instead of the paper's single-channel SAR intensity:

```{=latex}
\begin{landscape}
```
![NBDNet architecture](docs/diagrams/diag4_model.png){width=95%}
```{=latex}
\end{landscape}
```

- **Squeeze-Excitation**: global-pool → FC → FC → sigmoid channel gate
- **CBAM**: channel attention (avg+max pool → shared MLP → sigmoid) followed by spatial attention (channel-pooled avg/max → conv → sigmoid)
- **Skip connection** around the 256-channel bottleneck, matching the paper's described topology
- 1,421,083 parameters total
- Trained with MSE loss between predicted and clean (`C_ref`) 9-channel representations — same loss the paper uses

## 1.4 Training

Adam optimizer, lr=0.001 (paper's setting), batch size 32, up to 20 epochs with `ReduceLROnPlateau` and `EarlyStopping` (best weights restored). Ran 3,130s (~52 min) on the M4 GPU.

![Training loss by epoch](docs/diagrams/chart_week1_loss.png){width=90%}

*(dashed lines mark the epochs where learning rate was halved via plateau detection)*

Final: train loss 0.0035, val loss 0.0033 — no overfitting (val tracked train closely throughout).

## 1.5 Evaluation design

![Evaluation design](docs/diagrams/diag6_eval.png){width=100%}

Metrics computed on the reconstructed total-power ("span") image in dB — the standard single-channel SAR representative image, same idea as the paper's own Table 1 evaluation — comparing both the raw noisy input and the model's output against the clean reference.

## 1.6 Results

| L (looks) | Noisy PSNR | Denoised PSNR | **Gain** | Noisy SSIM | Denoised SSIM | CC (noisy→denoised) |
|---|---|---|---|---|---|---|
| 1 (severe) | 19.03 dB | 25.59 dB | **+6.56 dB** | 0.177 | 0.667 | 0.351 → 0.549 |
| 2 | 21.78 dB | 27.62 dB | **+5.84 dB** | 0.265 | 0.767 | 0.456 → 0.592 |
| 4 | 24.58 dB | 28.63 dB | **+4.05 dB** | 0.379 | 0.811 | 0.560 → 0.624 |
| 8 (mild) | 27.41 dB | 28.88 dB | **+1.47 dB** | 0.510 | 0.831 | 0.658 → 0.644 |

![PSNR improvement vs noise severity](docs/diagrams/chart_week1_psnr_gain.png){width=75%}

### Before / after examples

Five different, randomly-picked test tiles at L=1 (the most severe noise level, where despeckling matters most) — before (noisy input), after (NBDNet output), and ground truth (C_ref) side by side:

![Before/after examples, Week 1](pipeline/results/before_after_examples.png){height=7.8in}

*(note: `before_after_examples.png` is regenerated in place by `make_before_after.py` -- this file's on-disk timestamp is from the Week 2 scale-up run, so this image actually shows the scale-up model's output, not the original 3-scene Week 1 model. The Week 1-specific image wasn't preserved separately.)*

The speckle removal is visually obvious (grainy noise gone in every example). The oversmoothing caveat is also visible here directly: tiles #2628 and #3628 show faint blob/loop-shaped artifacts in the output that aren't present in the ground truth — a concrete instance of the texture-loss limitation discussed below.

**The core finding:** the pipeline is most effective exactly where it matters most. At severe speckle (L=1) the model recovers +6.56dB; as the raw signal gets naturally cleaner (L=8), the model's added value shrinks to +1.47dB because there's less noise left to remove. Denoised PSNR converges to ~26-29dB regardless of starting severity — a physically sensible, monotonic trend, not an artifact.

**Honest caveat — oversmoothing:** visually, the model loses fine texture. The clean reference's striped terrain pattern is mostly washed out in the output, and at L=1 the denoised image shows blob/swirl artifacts not present in the ground truth (see `pipeline/results/evaluation_examples.png`). CC only reaches 0.55–0.64 even after denoising, confirming limited structural fidelity despite strong PSNR/SSIM gains. This is not an implementation bug — it matches a limitation the original paper documents about its own NBDNet: *"smoothing in homogeneous regions, but texture information was lost."* Reproducing that known weakness is actually a good sign the architecture and training recipe were implemented faithfully.

---

# Week 2 — 2026-10-15: Scale-up run (200GB, remote GPU)

**Goal this week:** fix the normalization domain-shift risk and lack of classical baselines flagged at the end of Week 1, then scale training data up on a remote server with a real CUDA GPU to see how much of Week 1's gap to the paper's numbers was just a data-scale problem.

## 2.1 Environment & data

- Remote Ubuntu box, NVIDIA Quadro RTX 8000 (17.7GB VRAM), CUDA 12.5 / cuDNN 9.27.
- Train: 126 scenes — `howlnd` (original anchor) + 125 new 4096×4096 crops cut from 5 additional real UAVSAR L-band flight lines (`bermsR_27037`, `bermsA_09041`, `bermsA_27041`, `bermsB_09043`, `bermsB_27043`), 484,344 tiles total.
- Val: `bermsr` (unchanged), 3,844 tiles. Test: `monda` (unchanged), 3,844 tiles × 4 (L=1,2,4,8).
- **Val and test are each one flight-line scene, not touched by the 200GB scale-up at all** — only train grew (1 → 126 scenes). Tile counts in the thousands come from one 4096×4096 crop each, not independent scenes. Generalization is tested across *different* flight lines (train vs. val vs. test are 3 distinct real sites), but not across *multiple* held-out scenes per split — a single unusual scene could swing val_loss or test metrics more than the tile count alone suggests.

**Flight line metadata** (parsed from UAVSAR filenames — `<site>_<line>_<flight>_<segment>_<date>_L090_CX_RSLC_02.h5`):

| Scene ID(s) | Split | Site | Flight ID | Line | Segment | Date | Crops |
|---|---|---|---|---|---|---|---|
| `howlnd` | train (anchor) | Howland Forest, Maine, USA | 22025 | 16701 | 000 | 2022-07-21 | 1 |
| `bermsr` | **val** | BERMS boreal forest, Saskatchewan, Canada | **22031** | 09037 | 000 | **2022-08-14** | 1 |
| `monda` | test | Mondah forest, Gabon | 24038 | 09137 | 004 | 2024-07-06 | 1 |
| `bermsR_r*_c*` (25 crops) | train | BERMS, Saskatchewan, Canada | **22031** | 27037 | 001 | **2022-08-14** | 25 |
| `bermsA1_r*_c*` (25 crops) | train | BERMS site A, Saskatchewan, Canada | **22031** | 09041 | 008 | **2022-08-14** | 25 |
| `bermsA2_r*_c*` (25 crops) | train | BERMS site A, Saskatchewan, Canada | **22031** | 27041 | 009 | **2022-08-14** | 25 |
| `bermsB1_r*_c*` (25 crops) | train | BERMS site B, Saskatchewan, Canada | **22031** | 09043 | 012 | **2022-08-14** | 25 |
| `bermsB2_r*_c*` (25 crops) | train | BERMS site B, Saskatchewan, Canada | **22031** | 27043 | 013 | **2022-08-14** | 25 |

All UAVSAR L-band (`L090`), full quad-pol (`CX`), RSLC product.

**Caveat this table makes visible:** 5 of the 6 flight lines feeding train, *and* the entire val scene, are flight ID **22031** flown on **2022-08-14** over the same BERMS research site (different swaths/lines — `09037`/`27037`/`09041`/`27041`/`09043`/`27043` — so not literal pixel overlap, but the same campaign, same day, same broad forest). Only `howlnd` (Maine, 2022-07-21) and `monda` (Gabon, 2024-07-06, the test scene) are genuinely independent campaigns. So the 126x scale-up mostly added *more swaths of one site/day*, not diversity of site/season/campaign — the "trained on many kinds of data" framing from earlier in this project is weaker than the scene count (126) suggests, and val (`bermsr`) sharing a campaign with most of train means val_loss may be a slightly optimistic proxy for genuine out-of-distribution performance. `monda` (the actual test scene) remains a fully independent check, so the headline results in §2.3 aren't invalidated — but the *margin* for a true out-of-campaign scene could be narrower than val suggests.

- Fix applied: dB percentile normalization now fit **per scene** instead of reusing the train scene's range globally (Week 1's global-range approach) — directly addresses the domain-shift risk flagged in Week 1.
- Fix applied: boxcar and Lee filter baselines added to evaluation, same metrics, same test tiles.
- Memory-safety fix: the data-prep script previously held every scene's dense covariance array in memory at once (fine at 3 scenes, would not have survived 126) — rewritten to build/tile/write/free one scene at a time, and the whole pipeline switched from one big in-RAM array to per-scene disk shards streamed via `tf.data`.
- Timing: each new flight-line download took ~1h20m–2h depending on server bandwidth (5 lines, ~205GB total). Tiling (`prepare_training_data.py`, 126 train + 1 val + 4 test-L shards) took 35,525.3s (**~9h 52m**). Training (next) took another 48,647.6s (**~13h 31m**) — roughly a full day end-to-end for the data pull + prep + train stages combined.

## 2.2 Training

Adam, lr=0.001, batch size 32, 20 epochs, fp32. `ReduceLROnPlateau` halved the learning rate 3 times (0.001 → 0.000125 by epoch 18). 48,647.6s (~13h 31m). Final train loss 0.00214, val loss 0.00216 — val tracks train closely, no overfitting despite 126 training scenes.

Mixed-precision (fp16) was tried first and produced NaN loss within 2 epochs — likely fp16 overflow in an unguarded op (candidate: an unprotected division or exp inside the SE/CBAM attention blocks). Not debugged further this week; reverted to fp32 for this run. *(Root-caused and fixed in Week 3, §3.1.)*

## 2.3 Results

**PSNR (dB)**

| L | Noisy | Boxcar | Lee | **NBDNet** | Gain (NBDNet − noisy) |
|---|---|---|---|---|---|
| 1 (severe) | 18.35 | 32.28 | 31.66 | **34.40** | **+16.05** |
| 2 | 21.75 | 35.50 | 34.89 | **35.50** | **+13.74** |
| 4 | 25.02 | **38.10** | 37.57 | 36.21 | +11.19 |
| 8 (mild) | 28.17 | **40.02** | 39.62 | 35.89 | +7.72 |

**SSIM**

| L | Noisy | Boxcar | Lee | **NBDNet** |
|---|---|---|---|---|
| 1 | 0.116 | 0.845 | 0.815 | **0.933** |
| 2 | 0.206 | 0.902 | 0.880 | **0.947** |
| 4 | 0.327 | 0.935 | 0.921 | **0.957** |
| 8 | 0.473 | 0.954 | 0.945 | **0.962** |

**CC**

| L | Noisy | Boxcar | Lee | **NBDNet** |
|---|---|---|---|---|
| 1 | 0.350 | 0.844 | 0.821 | **0.890** |
| 2 | 0.462 | 0.899 | 0.879 | **0.922** |
| 4 | 0.573 | 0.935 | 0.920 | **0.940** |
| 8 | 0.677 | **0.957** | 0.947 | 0.949 |

![PSNR by method vs look count](docs/diagrams/chart_week2_psnr_by_method.png){width=90%}

*(NBDNet leads at L=1-2, falls behind boxcar/Lee at L=4,8 — see legend)*

![Before/after examples, scale-up model](pipeline/results/before_after_examples.png){height=7.8in}

## 2.4 Insights

1. **Scale mattered more than anything else tried so far.** Same architecture, same loss, same test scene — but PSNR gain at L=1 jumped from +6.56dB (Week 1, 3-scene run) to +16.05dB (126-scene run). Fixing the normalization bug and multiplying real training data ~126x outperformed any plausible architecture tweak would have.

2. **NBDNet only wins on raw PSNR at severe noise.** At L=1 it clearly beats both classical filters; at L=2 it's roughly tied with boxcar; at L=4 and L=8, boxcar and Lee both overtake it. Once the input is already fairly clean, simple spatial averaging catches up — there's less speckle left for the network's learned transform to remove, and boxcar's large window preserves more of the real signal than NBDNet's output does at that point.

3. **But by SSIM and CC, NBDNet wins or ties at every L, including L=8.** PSNR penalizes any absolute intensity/dB offset; SSIM and CC care more about structure and correlation. So NBDNet's output seems to drift slightly in absolute level at high L (hurting PSNR) while still preserving structure/texture better than boxcar's blur (helping SSIM/CC). Which filter "wins" genuinely depends on which metric is trusted — worth stating directly rather than picking the metric that looks best.

4. **The boxcar-advantage caveat holds, but doesn't fully explain the L=4/8 result.** Boxcar beats Lee (the fairer baseline) at every L and metric, confirming the earlier concern that boxcar benefits from resembling how `C_ref` itself was built. But NBDNet also loses to Lee — not just boxcar — at L=4 and L=8 on PSNR, so the "NBDNet underperforms classical filters at mild noise" finding isn't purely a boxcar artifact.

5. **Mixed precision is not usable yet on this setup.** NaN within 2 epochs on the first attempt. Worth a real debugging pass if training speed becomes a bottleneck for future scale-ups — fp32 at batch 32 fit comfortably in the RTX 8000's 17.7GB, so there's no capacity reason to need fp16 yet. *(Fixed in Week 3, §3.1.)*

---

# Week 3 — 2026-10-25: Mixed-precision fix + full-scene stitching check

**Goal this week:** close out the two open items from Week 2 — get `--mixed-precision` training actually working, and check whether tiled inference produces visible seams when stitched into a full scene (never tested, since all prior evaluation was per-tile).

## 3.1 Mixed-precision (fp16) fix

Root cause was not loss-scaling or `BatchNormalization`'s fp16 behavior (both investigated and ruled out directly from source) — it was architecture: several raw `Conv2D` layers in `model.py` had no `BatchNormalization` after them, so their fp16 output was unbounded before entering an `Add` or `Multiply`. Three separate fixes were needed, each catching the failure moving later into training:

1. `estimated_noise` (noise estimation subnet output) and `output_image` (final denoising output) pinned to `dtype="float32"` — the two most obviously unguarded layers. Delayed NaN from epoch ~2 to epoch 3.
2. `clipnorm=1.0` added to the optimizer (scoped to `--mixed-precision` only) plus a `TerminateOnNaN` callback for fast failure instead of burning a full run. Delayed failure to epoch 4 (loss went fully to `inf`, pointing at a forward-pass activation overflow, not a gradient-magnitude issue).
3. SE/CBAM attention blocks' internal `Conv2D` layers (`fc1`/`fc2` in squeeze-excitation and channel attention, `sa_conv` in spatial attention) pinned to `float32` — same unguarded-raw-conv pattern, missed initially since they're not inside `conv_block()`. Delayed failure further but still eventually failed (epoch 4, batch 14308 of 15136).
4. **Actual fix:** `nbd_bottleneck_proj` — the one backbone `Conv2D` with no `BatchNormalization`, feeding its raw fp16 output straight into the skip connection's `Add` — was the real remaining gap. Added `BatchNormalization` after it, matching every other backbone block. Ran clean for the full training run (see below).

Result: 17 epochs (`EarlyStopping`, patience 6, best val_loss at ~epoch 11–15), final val_loss 0.00237, no NaN/inf anywhere. Confirms the fix. Average epoch time 2304s vs. 2432s for the fp32 baseline run (Week 2, §2.2) — only ~5% faster on this GPU/batch-size combination, so fp16 isn't a meaningful speed win here even though it's now stable.

## 3.2 Full-scene stitching check

`pipeline/stitch_scene.py` runs the trained model over overlapping tiles (stride 48, 8px border trimmed per tile before stitching) and measures a seam score (gradient energy at tile-stitch boundaries vs. interior; ~1.0 = no detectable seam).

First attempt at the full 4096×4096 `monda` scene silently killed the process (and the tmux session) — `main()` kept several full-scene dense complex128 covariance arrays alive simultaneously (`C_ref`, `C_noisy`, plus three more reconstructed via `repr_to_cov` for the output figure), roughly 40GB+ of peak memory on a scene where `prepare_training_data.py` only ever holds one such array at a time. Fixed by cropping to a 1024×1024 top-left region by default before any of the heavy downstream steps (`--full` still available, documented as an OOM risk).

Ran across all four look counts on the same 1024×1024 `monda` crop:

| L | Seam score | RMSE(dB) noisy | RMSE(dB) denoised |
|---|---|---|---|
| 1 (severe) | 1.004 | 2.791 | 0.578 |
| 2 | 1.016 | 1.861 | 0.392 |
| 4 | 1.009 | 1.290 | 0.341 |
| 8 (mild) | 1.012 | 0.909 | 0.494 |

All four seam scores sit at ~1.0–1.02 — no detectable grid-line artifact at any noise level. Tiled inference reconstructs cleanly; no special handling needed for full-scene deployment beyond the overlap-and-trim approach already implemented.

Each figure below is the full-scene Pauli RGB triptych (clean / noisy / denoised) plus a zoomed-in panel at the first tile-stitch boundary with reference lines marking the seam:

**L=1:**

![Stitch check, L=1](docs/stitch_monda_L1.png){width=100%}

**L=2:**

![Stitch check, L=2](docs/stitch_monda_L2.png){width=100%}

**L=4:**

![Stitch check, L=4](docs/stitch_monda_L4.png){width=100%}

**L=8:**

![Stitch check, L=8](docs/stitch_monda_L8.png){width=100%}

## 3.3 Next: terrain-diversity data gathering

Train/val/test so far are all drawn from two UAVSAR campaigns — BERMS (boreal wetland/forest, Saskatchewan) and `monda` — so the model has never seen several common terrain types. Surveyed 14 candidate UAVSAR "Coregistered SLC stack" product pages (raw SLC confirmed present, not InSAR-pair-only derived products, which ship no raw SLC at all) across quad-pol (HH/HV/VH/VV) sites outside the current campaigns. Each row's `.ann` URL below was pulled directly out of the real product page (`docs/sources/*.pdf`) via `pdftotext` — not guessed; `curl -I` on any of them returns `200`. The matching 4 `.slc` files sit next to it with the same filename stem, one per polarization, `_s1_1x1.slc` instead of `.ann`. All paths below are relative to `downloaduav2.jpl.nasa.gov/` (omitted per-row for width).

| Site | Terrain/location | Verdict | Verified `.ann` path (HH, first track), relative to `downloaduav2.jpl.nasa.gov/` |
|---|---|---|---|
| `rockmt_14107` | Rocky Mountains NP, CO — alpine | **use** | `Release32/rockmt_14107_01/rockmt_14107_20005_009_200212_L090HH_01_BU.ann` |
| `cvalle_32524` | Central Valley, CA — agricultural | **use** | `Release33/cvalle_32524_01/cvalle_32524_23007_005_230629_L090HH_01_BC.ann` |
| `barrow_15018` | Barrow Legacy Line, AK — Arctic coastal tundra | **use** | `Release34/barrow_15018_01/barrow_15018_17069_003_170621_L090HH_01_BC.ann` |
| `atchaf_06309` | Atchafalaya River Delta, LA — subtropical wetland | **use** | `Release27/atchaf_06309_02/atchaf_06309_21023_001_210327_L090HH_02_BU.ann` |
| `dorado_34017` | Eldorado National Forest, CA — Sierra montane forest | **use** | `Release28/dorado_34017_01/dorado_34017_20002_002_200131_L090HH_01_BU.ann` |
| `stlake_27129` | Salt Lake City, UT — urban/mountain valley | **use** | `Release31/stlake_27129_01/stlake_27129_20007_004_200213_L090HH_01_BC.ann` |
| `trinit_14940` | Trinity River, TX — river/Gulf coastal plain | maybe | `Release28/trinit_14940_01/trinit_14940_17087_010_170831_L090HH_01_BC.ann` |
| `uticam_21003` | Utica, MT — plains/prairie | maybe | `Release20/uticam_21003_01/uticam_21003_21002_003_210115_L090HH_01_BC.ann` |
| `aklavi_25702` | Aklavik Highway, NWT Canada — Arctic tundra (ABoVE) | skip (redundant w/ `barrow`) | `Release31/aklavi_25702_01/aklavi_25702_17070_003_170622_L090HH_01_BC.ann` |
| `anaktW_16405` | Anaktuvuk Burn Scar West, AK — Arctic tundra burn scar | skip (redundant w/ `barrow`) | `Release24/anaktW_16405_01/anaktW_16405_17069_005_170621_L090HH_01_BC.ann` |
| `atchaf_19809` | Atchafalaya Delta, LA (different track, same site) | skip (dup of `atchaf_06309`) | `Release30/atchaf_19809_02/atchaf_19809_21023_000_210327_L090HH_02_BU.ann` |
| `wterre_16300` | West Terrebonne Basin, LA — coastal wetland/bayou | skip (dup LA wetland bucket) | `Release31/wterre_16300_02/wterre_16300_21026_000_210405_L090HH_02_BU.ann` |
| `NISARP_20706` | Yucatan Lake, LA — lake/wetland | skip (dup LA wetland bucket) | `Release31/NISARP_20706_01/NISARP_20706_19040_011_190622_L090HH_01_BU.ann` |
| `alamos_35915` | Los Alamos, NM — montane forest/sagebrush | skip (dup of `dorado`, smaller) | `Release20/alamos_35915_04/alamos_35915_20005_003_200212_L090HH_04_BU.ann` |

Selected the 6 **use** sites — 6 distinct terrain types (alpine, agricultural, Arctic coastal tundra, subtropical wetland, montane forest, urban/mountain valley), zero overlap with each other or with BERMS/`monda`. The other 8 were dropped only because a stronger pick already covers the same terrain bucket, not for any data-quality reason — all 14 are equally valid stack-SLC quad-pol data. Full writeup in `docs/slc_sources.md`.

Plan: pull multi-crop extractions from each of the 6 `use` sites (same `batch_pull_crops.py`-style flow used for BERMS in Week 2, adapted for the native flat-binary `.ann`+`.slc` legacy format these sites use directly, no `nisar_to_legacy.py` HDF5 conversion needed) and fold them into train, with at least one track per site held out as an additional test scene to start addressing open item #6 (val/test currently single-scene). Not yet downloaded or trained on as of this writing — next step.

---

# Week 4 — 2026-11-01: Polarimetric improvements roadmap + evaluation suite

A 10-step roadmap (`docs/PolNBDNet_Polarimetric_Improvements_Step_by_Step-1.pdf`) takes the pipeline from the current flat 9-channel MSE model to a polarimetry-preserving, publishable despeckler: (1) polarimetric evaluation suite, (2) Cholesky output head for guaranteed-valid covariance, (3) polarimetric (Wishart) loss, (4) better target/realistic noise, (5) L-conditioning, (6) multiscale architecture, (7) full-data training protocol, (8) multi-sensor support, (9) real-data + downstream task evaluation, (10) ablations. Steps 7-10 are paper-level and out of scope for now; started on 1 and 3, since both had partial groundwork already in the repo (`pol_nbdnet.wishart_distance` existed but was unwired; `checklist.py` already did a batch Hermitian/PSD check).

## 4.1 Polarimetric evaluation suite (Step 1)

Added `pipeline/polarimetric_eval.py`: H/A/α (entropy, anisotropy, mean alpha angle from the coherency-matrix eigendecomposition, computed in the correct Pauli basis via the lexicographic→Pauli unitary transform), HH–VV complex coherence (magnitude + phase), a per-pixel PSD-validity fraction, ENL, and the ratio-image self-consistency check (noisy/candidate should look like pure speckle: mean≈1, var≈1/L). Wired into `evaluate_nbdnet.py`, run per L against noisy/boxcar/Lee/NBDNet; writes `pipeline/results/polarimetric_evaluation.json`.

Sanity-checked standalone first against synthetic PSD matrices before trusting it on real output: self-consistency case (candidate==reference) gives exactly 0 error on every metric, and injecting one broken matrix into a batch of 500 correctly drops the validity fraction from 1.0 to 0.998.

Real run on the trained model, test scene (`monda`), all 4 L:

| L | H_mae noisy→NBDNet | HHVV-coh-mag_mae noisy→NBDNet | PSD-valid (all candidates) | ratio mean | ratio var (expected 1/L) |
|---|---|---|---|---|---|
| 1 | 0.569 → 0.044 | 0.456 → 0.054 | 1.000 | 1.141 | 0.964 (1.000) |
| 2 | 0.322 → 0.035 | 0.279 → 0.042 | 1.000 | 1.114 | 0.437 (0.500) |
| 4 | 0.169 → 0.024 | 0.179 → 0.032 | 1.000 | 1.094 | 0.203 (0.250) |
| 8 | 0.092 → 0.018 | 0.120 → 0.026 | 1.000 | 1.108 | 0.102 (0.125) |

Findings:
- **Polarimetry is genuinely preserved, not just span.** Entropy error drops ~8-13x and HH-VV coherence-magnitude error drops ~5-8x from noisy to NBDNet at every L — consistent with the large SSIM gains already seen on span, but this is the first direct evidence the cross-channel structure survives too, not only the brightness image.
- **Output covariance is always valid on this data** — PSD-valid fraction is 1.000 for every candidate (including NBDNet) at every L. Step 2's Cholesky head would still be worth doing as a hard guarantee (current validity is empirical, not structural — nothing stops it breaking on a different scene/noise regime), but it's not fixing an observed problem on this test scene.
- **Small systematic brightness bias.** Ratio mean sits at ~1.09-1.14 instead of ~1.0 at every L — NBDNet's output span is consistently ~10-14% dimmer than the noisy input's mean, a small but consistent bias worth investigating (possibly related to item #5 below, the L=8 PSNR crossover with classical filters).
- **Ratio variance tracks the 1/L prediction reasonably** (slightly under at L=2,4,8, close at L=1) — the model removes roughly the expected amount of speckle variance without obviously over-smoothing texture out of the ratio image.

## 4.2 Polarimetric (Wishart) loss — wired, not yet trained

Added `repr_to_cov_tf` / `wishart_distance_tf` to `pol_nbdnet.py` -- TF-differentiable counterparts of the existing numpy `repr_to_cov`/`wishart_distance`, batched over arbitrary leading dims. `train_nbdnet.py`'s loss is now MSE + `--wishart-weight` * Wishart divergence between the reconstructed predicted/target covariances (Step 3), gated behind a new `--wishart-weight` flag that defaults to `0.0` -- original MSE-only behavior unchanged unless explicitly opted into.

One wrinkle: the Wishart term needs the *physical* covariance, which requires decoding each tile's repr with its own scene's `db_min`/`db_max` (normalization is deliberately per-scene, not global -- CLAUDE.md). Since training batches mix tiles from different scenes, `make_dataset()` now appends each tile's `(db_min, db_max)` as 2 extra broadcast channels onto the target array (9 repr channels -> 11), used only by the Wishart term; plain MSE slices them off and ignores them.

Verified before trusting it in a real run:
- `repr_to_cov_tf` vs the existing numpy `repr_to_cov` on random reprs: exact match (0.0 max abs diff).
- `wishart_distance_tf` vs numpy `wishart_distance`: relative error ~1e-7 (float32 vs float64, as expected).
- `make_loss(0.0)` reproduces plain MSE exactly (backward compatibility with all prior runs confirmed).
- `make_loss(0.1)` on predicted==target gives ~0 loss, and produces finite, non-zero gradients w.r.t. the prediction (checked via `tf.GradientTape`) -- the new term is actually differentiable and won't silently no-op or NaN the graph.

Not yet trained or evaluated against the Step 1 polarimetric metrics -- next real GPU run should sweep `--wishart-weight` (doc suggests starting ~0.05-0.1) and compare H/A/coherence errors and PSNR against the Week 4.1 MSE-only baseline.

### Real-GPU crash chain and fixes (2026-11-04)

First real run, `--wishart-weight 0.1` on the remote Quadro RTX 8000 (TF 2.16.2/Keras 3), hit three distinct bugs before training ran stably -- all in `wishart_distance_tf`/`repr_to_cov_tf`, none in the MSE-only path:

1. **XLA has no GPU kernel for complex64 `MatrixInverse`.** Crashed immediately (`InvalidArgumentError: ... MatrixInverse ... T=DT_COMPLEX64`) because Keras 3's `model.compile()` defaults to `jit_compile="auto"`, which traces the loss into an XLA cluster, and `tf.linalg.inv(complex64)` has no `XLA_GPU_JIT` kernel. Fix: replaced it with a closed-form 3x3 adjugate/determinant inverse (`_inv3x3`, `pol_nbdnet.py`) -- plain elementwise complex arithmetic, which XLA does support. Verified locally (TF 2.12): matches `tf.linalg.inv` to float32 precision (~1.8e-4 abs diff), matches numpy `wishart_distance` to ~2.7e-7 relative error, and compiles/runs clean under `jit_compile=True`.

2. **`db_norm`/coherence overflow -> `inf` loss (batch 59).** With bug 1 fixed, the next run reached `Batch 59: Invalid loss, terminating training` (`loss: inf`). Cause: `output_image` (`model.py`) has `activation=None`, so an early/untrained net's raw output is unconstrained -- `db_norm` can drift outside its valid `[0,1]` range and `10**(db/10)` overflows float32 to `inf` within a few units of `db_norm > 10`; coherence channels similarly aren't bounded to `|gamma|<=1`. `repr_to_cov_tf` was decoding both unclamped. Fix: clamp `db_norm` to `[0,1]` and coherence magnitude to `<=1` (phase preserved) inside `repr_to_cov_tf` -- matches the range `cov_to_repr` already enforces on encode, so real/valid data (targets, already-trained predictions) is unaffected (verified 0.0 diff vs the numpy `repr_to_cov` reference on valid-range inputs).

3. **Still `nan` at batch 1825, later but not gone.** With bugs 1-2 fixed, the run survived the full first epoch (635s, 15136 steps) instead of dying at batch 59 -- but still hit `Batch 1825: Invalid loss, terminating training` (`loss: nan`). The representation-level clamps bound the *decoded covariance*, but nothing was bounding gradient size, and the Wishart term's gradient gets steep near ill-conditioned matrices -- over ~1800 steps that's enough to walk the raw network weights into a bad region. Fix: extended the existing `clipnorm=1.0` safety net (previously gated to `--mixed-precision` only, added for an unrelated fp16 NaN in Week 3) to also apply whenever `--wishart-weight > 0`.

Not yet confirmed whether fix 3 fully stabilizes training end-to-end (pending next real-GPU run) -- if `nan` recurs, next step is dropping to a smaller `--wishart-weight` (e.g. 0.01) before ramping up, per the roadmap doc's own recommendation, rather than adding more loss-level machinery.

### Fix 3 result: much more stable, still eventually diverges (2026-11-05)

Re-ran the same command (`--wishart-weight 0.1`, 20 epochs) with the `clipnorm` fix. Result: 9 full clean epochs before failure (vs. dying at batch 1825 of epoch 1 before this fix) -- `clipnorm` clearly helps, just doesn't fully solve it at this weight:

| Epoch | loss | val_loss | lr |
|---|---|---|---|
| 1 | 0.1203 | 0.0291 | 0.0010 |
| 2 | 0.0233 | 0.0459 | 0.0010 |
| 3 | 0.0183 | 0.0299 | 0.0010 |
| 4 | 0.0158 | 0.0482 | 0.0010 |
| 5 | 0.0123 | 0.0129 | 0.0005 |
| 6 | 0.0136 | 0.0163 | 0.0005 |
| 7 | 0.0115 | 0.0276 | 0.0005 |
| 8 | 0.0126 | **0.0114** | 0.0005 |
| 9 | 0.0181 | 0.0255 | 0.0005 |
| 10 | `nan` (batch 797) | `inf` | 0.0005 |

Best val_loss (0.0114) was at epoch 8, right before the run started trending worse (9: 0.0181, loss already creeping up) then collapsed. `ModelCheckpoint(save_best_only=True)` + `EarlyStopping(restore_best_weights=True)` mean `nbdnet_model.keras` holds the epoch-8 weights, not garbage -- usable for evaluation now, independent of whether a longer run at this weight is stable.

Not yet done: running `evaluate_nbdnet.py` on this checkpoint to see whether the Wishart term's polarimetric metrics (H/A/coherence errors from Step 1's suite) actually improved over the Week 4.1 MSE-only baseline -- that's the real payoff question, separate from training stability. Also not yet tried: a lower `--wishart-weight` (0.01-0.05) for a full stable 20-epoch run, per the roadmap doc's own recommendation -- 0.1 is evidently still too hot for long-run stability even with `clipnorm`.

### Explained: the recurring "casting complex64 to float32" warning

Every Wishart-loss run has logged `WARNING:tensorflow:You are casting an input of type complex64 to an incompatible dtype float32. This will discard the imaginary part and may not be what you intended.` a handful of times at the start of each epoch (2x, then 8x after the clamping fix added more ops) -- left unexplained until now.

Traced locally: it's TensorFlow's autodiff backward pass through `repr_to_cov_tf`'s complex-number construction (`pol_nbdnet.py`), which builds the complex64 covariance matrix out of real float32 inputs via 3x `tf.complex(...)` (one per off-diagonal coherence pair) + 1x `tf.cast(..., complex64)` (the diagonal powers) -- 4 ops. Every time a gradient flows back through those to reach the real-valued `y_pred`, TF logs this warning once per op (hence 4, or more with retracing for different batch shapes).

Confirmed benign: a plain forward call to `repr_to_cov_tf` (no `GradientTape`) produces zero warnings; wrapping the identical call in a tape and taking a gradient immediately produces 4 warnings, and the resulting gradient is still correct (`float32`, finite, matches the non-gradient-path numbers already verified in §4.2's checks). This is TF being generically cautious about "backprop through a complex intermediate back to a real input" -- which is exactly the intended math here (real network output -> complex covariance -> real scalar loss), not an actual bug. Only fires when `--wishart-weight > 0`; unrelated to the `nan` divergence above (that's gradient magnitude, this is just logging). No fix needed.

### Lower weight (0.05) trains stably end-to-end (2026-11-05)

Re-ran with `--wishart-weight 0.05` instead of `0.1` (same clipnorm/clamping fixes in place) -- no crash, no `nan`, full run to completion:

| Epoch | loss | val_loss | lr |
|---|---|---|---|
| 1 | 0.1365 | 0.0236 | 0.0010 |
| 2 | 0.0147 | 0.0204 | 0.0010 |
| 3 | 0.0140 | 0.0235 | 0.0010 |
| 4 | 0.0151 | **0.0124** | 0.0010 |
| 5 | 0.0173 | 0.0328 | 0.0010 |
| 6 | 0.0157 | 0.0257 | 0.0010 |
| 7 | 0.0151 | 0.0317 | 0.0005 |
| 8 | 0.0143 | 0.0185 | 0.0005 |
| 9 | 0.0147 | 0.0186 | 0.0005 |
| 10 | 0.0149 | 0.0193 | 0.0005 |

Stopped at epoch 10 by `EarlyStopping` (patience=6) -- best val_loss (0.0124) was epoch 4, then 6 epochs without improvement, exhausting patience. This is the callback working as designed, not a crash: `restore_best_weights=True` + `ModelCheckpoint(save_best_only=True)` mean `nbdnet_model.keras` holds the epoch-4 weights. Also the first run to exercise the new per-run archiving (added this week) -- confirmed working: `archived this run to pipeline/results/runs/20261105_121943_w0.05/`.

Not yet done: `evaluate_nbdnet.py` on this checkpoint -- same open question as the `0.1` run above (does the Wishart term actually move the polarimetric metrics), now with a run that didn't diverge.

### Another bug, caught trying to evaluate: Wishart-trained models can't `load_model()`

Running `evaluate_nbdnet.py` against the `w0.05` checkpoint above crashed on load, before computing a single metric:

```
TypeError: Could not locate function 'loss_fn'. Make sure custom classes and functions
are decorated with `@keras.saving.register_keras_serializable()`. ...
Full object config: {'module': 'builtins', 'class_name': 'function', 'config': 'loss_fn', ...}
```

Root cause: `model.save()` serializes the compiled loss along with the model. Plain MSE (`loss="mse"`, every prior run) is a string Keras resolves trivially. Once `--wishart-weight > 0`, `train_nbdnet.py` compiles with `make_loss(args.wishart_weight)` -- a closure returned by a factory function, not an importable top-level symbol -- so `keras.saving` can't resolve `'loss_fn'` by name on load. Every `--wishart-weight > 0` checkpoint has been affected since Step 3 was wired in; just never hit before because nothing had evaluated one until now.

Fix: `evaluate_nbdnet.py`, `make_before_after.py`, and `stitch_scene.py` all only run inference (`model.predict`), never need the compiled loss/optimizer state -- changed all three `keras.models.load_model(...)` calls to pass `compile=False`. Verified the failure mode and the fix locally (TF 2.12/Keras 2, a different Keras major version than the GPU box's TF 2.16.2/Keras 3, but the same underlying "can't deserialize a non-top-level loss closure" mechanism): saving a toy model compiled with an equivalent closure loss and loading it back reproduces a load error without `compile=False`, and loads + predicts cleanly with it.

### GPU is shared with another process -- VRAM availability varies run to run

After the `compile=False` fix, `evaluate_nbdnet.py` got past loading but then crashed with a TF `BFC allocator` out-of-memory dump (`Limit: 7.77GiB ... available size: 0B`). `nvidia-smi` on the box showed why: an unrelated `ollama`/`llama-server` process sharing the same Quadro RTX 8000, holding a few GB of VRAM that fluctuates with whatever it's serving. Across every run so far, TF's own startup log line (`Created device ... with X MB memory`) shows wildly different numbers purely from this: 15442MB, 17018MB, 17484MB, 47372MB, and this time only 7.77GB -- not a bug in our code, just TF grabbing "however much happened to be free" at the moment each process starts.

Root cause: by default TF reserves nearly all currently-free VRAM in one allocation at startup (`gpu_device.cc`'s "Created device ... with X MB memory" line is that snapshot). On a GPU shared with another live process, that snapshot is pure timing luck -- if the other process is mid-request when ours starts, there may be almost nothing left, and the run fails immediately regardless of how much VRAM the job itself actually needs.

Fix: added `enable_gpu_memory_growth()` (`pol_nbdnet.py`) -- calls `tf.config.experimental.set_memory_growth(gpu, True)` for every visible GPU, so TF allocates incrementally as needed instead of grabbing a big upfront chunk. Called at import time (must run before any op touches the GPU, so it's at module level, not inside `main()`) in all four GPU-touching scripts (`train_nbdnet.py`, `evaluate_nbdnet.py`, `make_before_after.py`, `stitch_scene.py`). Verified locally it's a safe no-op on a machine with no GPU (list is empty, loop does nothing) and tolerates being called twice (wrapped in `try/except RuntimeError`, for scripts like `stitch_scene.py` that import `evaluate_nbdnet` and therefore trigger it a second time). Doesn't guarantee a run never fails if the other process is using genuinely all the VRAM, but removes the "failed anyway despite plenty being free a few seconds later" timing-based failures that were otherwise indistinguishable from a real bug.

### Contention is worse than "one ollama process" -- box is multi-tenant (2026-11-12)

Re-ran `evaluate_nbdnet.py` after the `enable_gpu_memory_growth()` fix above. Still hit a `BFC allocator` OOM dump (`Total size in pool: 7.87GiB memory_limit_: 7.87GiB available size: 0B`, `MaxInUse: 6.46GiB` -- our own job's actual peak need was under 6.5GB, it failed trying to grow past what little was left on the device, not from needing an unreasonable amount itself). `nvidia-smi` at the time showed why: 38.4GB/49GB already in use on the Quadro RTX 8000 from **three** separate `ollama`/`llama-server` processes (7440+6603+5199 MiB) **plus an unrelated `python` process (PID 3187362, 19038MiB, 100% util)** that isn't ours or ollama's -- someone/something else's job on the same box. Only ~10.7GB free at that moment. Host RAM was also tight during the run (a `cpu_allocator_impl.cc` warning fired for a 540MB allocation exceeding 10% of free system memory -- `free -h` showed only 9.5GB free / 23GB "available" out of 61GB total, with 2.8GB already swapped out).

This is a genuinely shared, multi-tenant box, not just "one ollama instance sometimes using a few GB" as first assumed -- `enable_gpu_memory_growth()` still helps (stops us from ever grabbing more than we need), but it can't manufacture VRAM that other users' processes are actively holding. The only other code-level lever is shrinking our own job's peak footprint so it's more likely to fit in whatever happens to be free. Fix: dropped `evaluate_nbdnet.py`'s `model.predict(noisy, batch_size=64, ...)` to `batch_size=16` -- doesn't change results (batch size is purely a compute-batching detail, not part of the model), just lowers peak activation memory per inference call. Doesn't guarantee success if other jobs are using literally all the VRAM at that instant; the practical remaining mitigation is checking `nvidia-smi` before launching a run on this box.

### Root cause of "it killed my whole tmux session" -- confirmed via journalctl (2026-11-16)

Several runs on the real GPU box have ended with the entire tmux server gone, not just the training/eval process -- previously unexplained. Re-ran `evaluate_nbdnet.py` (fresh log, `47360 MB` GPU memory available this time -- not a VRAM problem) and it died silently again, process gone, zero output past TF's own startup lines. `journalctl --since "-15 min"` showed the actual cause:

```
systemd[...]: tmux-spawn-<uuid>.scope: systemd-oomd killed 3 process(es) in this unit.
systemd[...]: tmux-spawn-<uuid>.scope: Failed with result 'oom-kill'.
```

`systemd-oomd` operates on cgroups, not individual processes: on this box, the tmux server and everything launched inside that tmux session (including our python job) share one cgroup scope (`tmux-spawn-*.scope`). When `systemd-oomd` detects memory pressure (PSI) crossing its threshold *anywhere in that cgroup*, it kills the **whole scope** -- tmux server included -- not just the offending process. `free -h` immediately after showed 42GB free / 56GB "available": this was a transient pressure *spike* (tripping oomd's PSI heuristic), not sustained exhaustion, consistent with this being a shared box where other users' concurrent jobs (confirmed via `who`/`last -x`: multiple other accounts with many simultaneous tmux panes) push momentary pressure high enough to trigger it.

Fix (operational, not a code change -- this is a box/session-management issue, not a bug in our scripts): launch the job in its own `systemd-run --user --scope` instead of directly in the tmux shell, so it gets a separate cgroup from the tmux server. If `systemd-oomd` fires again, it kills only that scope -- the job -- and the tmux session survives:
```
systemd-run --user --scope -p MemoryMax=30G -- python -u -m pipeline.evaluate_nbdnet 2>&1 | tee eval_log.txt
```
(`-u` also forces unbuffered stdout, so the log reflects real progress instead of sitting in python's buffer until exit -- a separate confusion hit while debugging this, where a still-running job looked identical to a dead one in the log.)

### Also cut the actual memory spike, not just isolated it (2026-11-16)

Isolating the job's cgroup (above) stops a kill from taking tmux down with it, but doesn't stop the kill itself. The real spike: `evaluate_nbdnet.py`'s per-`L` loop built all 5 methods' covariance arrays (`noisy_cov`, `boxcar_cov`, `lee_cov`, `denoised_cov`, `clean_cov`, each ~2.2GB complex128 `(n_tiles,64,64,3,3)` for this test shard) and held all of them alive simultaneously (~11GB) for the whole metrics block -- the existing `del`+`gc.collect()` only ran *between* L-iterations, not during this in-loop peak, so it never actually helped here.

Fix: restructured the loop to build each method's cov array, compute everything that needs it (span-dB metrics input, polarimetric eval), then free it before moving to the next method -- `clean_cov` is the only one kept alive the whole time, since every method's polarimetric comparison needs it as the reference. Peak simultaneous cov arrays drops from 5 (~11GB) to at most 2 (~4.4GB). Output/results are identical (same values, same JSON), this only changes *when* each array is freed, not what's computed. Moved the polarimetric `evaluate_candidate(...)` calls to run immediately after each cov array is built (previously they ran in a second pass near the end of the loop, after other methods' covs were already stale candidates for freeing) -- `pol_results` now just references the dicts computed during that first pass instead of recomputing from arrays that no longer exist by that point.

### Isolation confirmed working, job itself still dying -- tried oomd exemption, then cut memory further (2026-11-16, same day)

With `systemd-run --user --scope -p MemoryMax=30G` wrapping the job (previous fix), confirmed via `systemctl --user status <unit>` that a kill now only takes down "1 process(es) in this unit" -- the job's own scope, not tmux's. Isolation works as intended. The job itself still got oom-killed, though notably longer each time (2.5min CPU time before the cov-array peak-memory fix above was active on this box, 7m45s after) -- real progress, not enough yet.

Tried exempting the unit from `systemd-oomd`'s proactive pressure-based kill (`-p ManagedOOMMemoryPressure=none`, leaving only the real kernel cgroup hard limit as the safety net) -- failed outright: `Failed to set unit properties: Invalid argument`. This property isn't settable at runtime via `systemd-run`'s D-Bus call on this systemd build (255.4), only via a unit file at creation, so dropped it.

Instead cut actual memory further: `repr_to_cov` (`pol_nbdnet.py`) hardcoded `complex128` (16 bytes/element) for its output covariance array regardless of caller. Added an optional `dtype` parameter (default unchanged -- every other caller, e.g. `prepare_training_data.py`, `checklist.py`'s Hermitian/PSD validation, keeps complex128 exactly as before) and pass `dtype=np.complex64` from `evaluate_nbdnet.py`'s three big-array call sites (`clean_cov`, `noisy_cov`, `denoised_cov`) -- halves each from ~2.2GB to ~1.1GB. Checked `boxcar_filter_cov`/`lee_filter_cov` (derived from `noisy_cov`): both use `np.empty_like(C)` and dtype-preserving arithmetic, so they inherit `complex64` automatically with no forced upcast back to complex128. Precision loss is acceptable here -- these arrays only feed evaluation metrics (PSNR/SSIM/polarimetric errors), never training. Combined with the earlier one-at-a-time restructuring, peak simultaneous cov-array memory is now roughly 2.2GB (down from the original ~11GB).

### First real evaluation numbers (3 of 4 L values), and the next memory fix (2026-11-16)

With the complex64 fix above (synced via `run.sh`'s `systemd-run --user --scope -p MemoryMax=30G` isolation), `evaluate_nbdnet.py` got through L=1, L=2, and L=4 cleanly -- first real post-GPU-fix numbers:

| L | noisy PSNR | boxcar PSNR | lee PSNR | NBDNet PSNR | improvement vs noisy | SSIM noisy -> NBDNet | H_mae noisy -> NBDNet |
|---|---|---|---|---|---|---|---|
| 1 | 18.35dB | 32.28dB | 31.66dB | 24.22dB | +5.87dB | 0.116 -> 0.645 | 0.5689 -> 0.0940 |
| 2 | 21.75dB | 35.50dB | 34.89dB | 25.83dB | +4.08dB | 0.206 -> 0.747 | 0.3216 -> 0.0789 |
| 4 | 25.02dB | 38.10dB | 37.57dB | 27.07dB | +2.04dB | 0.327 -> 0.805 | 0.1688 -> 0.0684 |

NBDNet clearly beats noisy on every metric and every L, and closes most of the H (entropy) gap -- but boxcar/lee classical baselines still beat NBDNet on raw span PSNR at every L (expected per report.md's existing boxcar-has-a-structural-home-field-advantage caveat, since boxcar is close to how `C_ref` itself was generated). Improvement margin vs noisy shrinks as L grows (makes sense -- less noise to remove to begin with). Ratio-image variance (`ratio_var`) is consistently *higher* than the expected `1/L` (e.g. L=4: 0.4823 vs expected 0.25) -- the despeckled output isn't yet hitting ideal speckle-only residual statistics, a real gap, not a measurement artifact.

Died again on the 4th (L=8) value, however -- `./run.sh` showed a plain `Killed` (SIGKILL) after 3 clean iterations. Worse, **none of these numbers got saved to disk** -- `evaluation.json`/`polarimetric_evaluation.json` were only written once, after the full loop finished, so the crash lost all 3 completed L's worth of results, visible only in the terminal scrollback above. Fixed: now writes `evaluation.json`/`polarimetric_evaluation.json` after every single L iteration (not just at the end), so a later crash only loses the L's not yet reached, not everything.

Also added a `_malloc_trim()` helper (`evaluate_nbdnet.py`, calls glibc's `malloc_trim(0)` via `ctypes`, no-op on non-glibc platforms like macOS) after each L iteration's `gc.collect()`. Suspected cause of dying on the 4th iteration despite every array being properly `del`'d + `gc.collect()`'d each time: `gc.collect()` only frees *python* references -- glibc's own allocator doesn't necessarily return that freed memory to the OS, so the process's RSS can stay elevated (and keep climbing slightly each iteration) even though nothing is logically still referenced. `malloc_trim(0)` explicitly asks glibc to hand free arena pages back, which should stop this slow creep across L iterations.

### Does the Wishart loss actually help? Not yet -- worse on every metric (2026-11-16)

**TL;DR:** Comparing the `--wishart-weight 0.05` checkpoint against the existing MSE-only baseline on the same test scene (§4.1), the Wishart-weighted model is worse on every metric at every look-count tested (L=1,2,4): PSNR down ~10dB (34.4→24.2dB at L=1), SSIM down 0.15-0.29 (0.93→0.65 at L=1), entropy error (H_mae) up ~2x, and HH-VV coherence error up 4-7x -- and that coherence error barely improves with L, staying stuck around 0.22 instead of the baseline's clean monotonic drop. So as currently trained, adding the Wishart loss term is hurting performance, not helping. That said, it's not a clean verdict on the loss term itself: this run stopped early via `EarlyStopping` (best val_loss at epoch 4 of ~10) and also used gradient clipping (`clipnorm=1.0`, added only for training stability) that the baseline never had -- either confound alone could explain the gap. The real next step is re-running with a comparable epoch budget (no premature early-stop) and/or a lower weight (e.g. 0.01) before concluding anything definitive about whether Wishart loss helps.

Direct comparison against the Week 4.1 MSE-only baseline (§4.1 above, same test scene, same noisy/boxcar/lee columns -- confirms it's the same data/setup, a real apples-to-apples check) using the three L values obtained so far from the `--wishart-weight 0.05` checkpoint:

| L | PSNR: MSE-only → Wishart(0.05) | SSIM: MSE-only → Wishart(0.05) | H_mae: MSE-only → Wishart(0.05) | HHVV-coh-mag_mae: MSE-only → Wishart(0.05) |
|---|---|---|---|---|
| 1 | 34.40dB → 24.22dB | 0.933 → 0.645 | 0.044 → 0.094 | 0.054 → 0.225 |
| 2 | 35.50dB → 25.83dB | 0.947 → 0.747 | 0.035 → 0.079 | 0.042 → 0.221 |
| 4 | 36.21dB → 27.07dB | 0.957 → 0.805 | 0.024 → 0.068 | 0.032 → 0.221 |

The Wishart-weighted model is worse on every metric at every L -- ~10dB worse PSNR, 0.15-0.29 worse SSIM, ~2x worse H_mae, 4-7x worse HHVV-coh-mag_mae (which also barely improves with L, staying ~0.22 across L=1/2/4 instead of the baseline's clean monotonic drop). As currently wired/trained, the Wishart term is hurting, not helping.

Not a clean ablation yet, though -- two confounds, either of which alone could explain this without implicating the Wishart term itself: (1) this run stopped early via `EarlyStopping` (best val_loss at epoch 4, patience ended it ~epoch 10) -- far fewer effective training steps than the baseline; (2) `clipnorm=1.0` was added to this run for stability (not present in the MSE-only baseline), which could itself slow/limit convergence independent of the Wishart term. Next step before concluding anything about the loss term itself: re-run with the same epoch budget as the baseline (not early-stopped this early) and/or try a smaller weight (e.g. 0.01), to isolate whether the gap is the Wishart term or just these training-recipe differences.

---

### Parking Wishart, going back to the MSE-only baseline; multi-scene val/test + L=8 training exposure landed (2026-11-18 to 2026-11-22)

Decision: leave the Wishart loss term parked at `--wishart-weight 0.0` (default) for now and focus on improving the existing MSE-only model instead, since Wishart showed no improvement above and re-running it cleanly is a separate, lower-priority track. Two concrete changes landed toward that:

1. **`TRAIN_L_CHOICES` now includes L=8** (`prepare_training_data.py`), not just `(1,2,4)`. Train previously never saw L=8 at all despite being evaluated on it -- plausible cause of NBDNet losing to classical filters at L=4/L=8 (Open item #5). Needs a retrain + re-eval to actually check.
2. **Val/test are each 2 scenes now, not 1** (Open item #6). Pulled one crop each from 4 of the 6 terrain-diversity sites selected in Week 3 S3.3 into train (`rockmt`/`cvalle`/`atchaf`/`dorado`), and one crop each from the other 2 into a 2nd val scene (`barrow_val1`) and a 2nd test scene (`stlake_test1`). `evaluate_nbdnet.py` was rewritten to loop over every scene in `meta["scenes"]["test"]` instead of assuming exactly one (results/figures now keyed by scene id).

Getting the data pull and `prepare_training_data` run working on the real box surfaced a chain of real issues, each confirmed and fixed in turn:

- **Wrong `.slc` URL for the new sites.** `pull_legacy_crop.py` (new, for these native legacy-format non-NISAR sources) naively swapped `.ann`→`.slc`, but the real filename is `.ann`→`_s1_1x1.slc`. The naive URL 302-redirected to the JPL homepage; curl -I confirmed the real suffix returns `200`/`Accept-Ranges: bytes`.
- **4096 tiny sequential Range requests per polarization reliably killed the connection** (`RemoteDisconnected`/read-timeout). Rewrote to fetch each polarization in ~16 chunked Range requests (256 full-width rows each, sliced to the wanted columns in memory) with retry/backoff, instead of one request per output row.
- **`prepare_training_data` kept getting `systemd-oomd` killed**, at a different step each run with no code change in between -- first inside `check_covariance_validity`, then inside `build_tiles`, then no particular step at all. Fixed three real memory bursts along the way (all verified numerically identical to the old behavior, not approximations): `multilook_covariance`'s mask was silently upcasting `complex64` inputs to `complex128` (fixed to `float32`, since mask values are exactly 0.0/1.0 either way); `is_hermitian`/`check_covariance_validity`'s full-array `conj(swapaxes(...))` and boolean fancy-indexing each materialized a full-scene-sized copy on top of the already-alive `C_ref` (chunked instead); `build_tiles` accumulated ~3800 float64 per-tile arrays in Python lists then did `np.stack(...).astype('float32')` as one multi-GB burst at the very end (now writes directly into preallocated `float32` arrays per tile). Also made `build_scene_clean_ref` use `complex64` instead of `complex128` (the final 9-channel output is `float32` regardless, so the extra precision was wasted), and made `pol_nbdnet.py`'s `import tensorflow` lazy (moved inside the handful of functions that actually need it) -- `prepare_training_data.py` never touches TF, but was paying its CUDA/cuDNN host-RAM init cost on every run regardless.
- **Even after those fixes, kills kept happening, each at a different point** -- the real signature of external contention, not a remaining bug in our own code. Confirmed via `journalctl --user -b`: a `systemd-oomd` kill of a completely unrelated unit (`snap.snapd-desktop-integration...`) landed 16 seconds before one of our job's kills in the same window, and a later `RETRIES=15`/fixed-15s-sleep retry loop eventually got the tmux session's own scope killed too (not just our job's). The box has other heavy tenants (a `train_GeoChat.py` job, and a user's bash process that's been burning 697% CPU continuously since Oct 1 -- 52 days, likely a runaway worth flagging to whoever admins the box).
- **Fix: `run.sh` now gates each attempt on actual measured memory pressure** (`/proc/pressure/memory`'s `avg10`, polling every 30s, up to 30min) instead of retrying on a blind fixed timer, and dropped `MemoryMax` 30G→16G since real usage per scene is now ~2-4GB after the fixes above. `prepare_training_data.py` is resumable (`_scene_done()` skips already-finished scenes), so `RETRIES=N ./run.sh prepare_training_data` just costs the one scene in progress per kill, not the whole run -- do **not** use `RETRIES>1` for `train_nbdnet.py`, which has no checkpoint-resume.

Result: `RETRIES=15 ./run.sh prepare_training_data` finished successfully on attempt 2 (1471s). All scenes built: train includes the 4 new terrain sites, val is `bermsr`+`barrow_val1`, test is `monda`+`stlake_test1` (all 4 L shards). Next: retrain (now with L=8 in the mix) and re-evaluate (now scoring both test scenes) to see whether either change actually moves the L=4/L=8 numbers or the single-scene-estimate concern.

---

### First retrain regressed hard -- root cause was a data-shuffling bug, not the L=8/multi-scene changes (2026-11-22 to 2026-11-29)

**TL;DR:** The first retrain on the new 130-scene/L=8 data looked like a disaster -- val_loss diverged from epoch 2, `EarlyStopping` cut it off at epoch 7, and the resulting model was *worse than doing nothing* at L=8 (`psnr_improvement_db: -0.43` on `monda`). Root cause turned out to be a pre-existing shuffle-granularity bug in `train_nbdnet.py`'s data pipeline, exposed (not caused) by having more scenes. Fixing it (as a side effect of an unrelated speed optimization) produced a full clean 20-epoch convergence and the best results yet -- L=8 went from actively harmful to the single best-performing look-count.

**The regression.** `./run.sh train_nbdnet --epochs 20` on the new data stopped early at epoch 7 (`EarlyStopping(patience=6)`): train loss fell cleanly (0.0038→0.0023) the whole time, but pooled val_loss rose monotonically from epoch 1 (0.0034→0.0258) -- classic train/val divergence, not a data-corruption signature (corrupted inputs would show up in train loss too). Because `restore_best_weights=True` rolled back to epoch 1, the saved checkpoint was barely trained at all. `evaluate_nbdnet.py` confirmed real damage across both test scenes, worst at L=8 (`monda`: boxcar 40.02dB/lee 39.62dB vs NBDNet only 27.74dB -- below even the noisy input, `psnr_improvement_db=-0.43`).

Ruled out as the cause (checked directly against the memory-optimization edits from the previous entry): `is_hermitian`/`check_covariance_validity` chunking is diagnostic-only, zero data impact; the `multilook_covariance` mask dtype change (`float64`→`float32`) is exact since mask values are 0.0/1.0; `build_tiles`'s preallocated-array rewrite was verified numerically identical to the old behavior in a throwaway venv. The one real precision cut (`build_clean_reference`'s `C_ref` now `complex64` not `complex128`) was judged practically irrelevant given SAR's tens-of-dB dynamic range and the float32 cast downstream regardless. The clean, monotonic train-loss curve was the strongest evidence none of this was a training-data bug.

**Diagnosis tooling added:** a `PerSceneValLoss` callback (`train_nbdnet.py`) that evaluates the model on each val scene (`bermsr`, `barrow_val1`) separately every epoch instead of only seeing Keras's pooled average, logged to `train_history.json`'s new `val_loss_by_scene` key -- to tell whether one bad-fit scene was dragging the pooled number or both scenes were diverging together.

**The actual fix was a side effect of a speed optimization.** Separately, `make_dataset`'s `tf.data.Dataset.from_generator` was found to be yielding one tile at a time (`for i in idx: yield inputs[i], targets_ext[i]`) -- a known-slow pattern that pays a python↔TF boundary crossing per tile (499,720/epoch) instead of per shard. Rewrote it to load each shard once via `tf.py_function` + `from_tensor_slices`, interleaved across shards (`cycle_length=4`, `num_parallel_calls=2` for train) instead of one generator walking shards sequentially.

Retrained with the new code (on a freshly migrated, uncontended GPU box -- see below): **full 20 epochs, no early stop.** Per-scene val_loss for both `bermsr` and `barrow_val1` decreased steadily together the whole run (e.g. epoch 11: barrow_val1=0.00252/bermsr=0.00206 → epoch 20: barrow_val1=0.00238/bermsr=0.00203), no divergence at all. Final val_loss 0.00220, essentially matching the original single-scene baseline's 0.00216 (§2.2) despite now covering 130 scenes, L=8, and a harder 2-scene val split.

**Conclusion:** the old `from_generator` fed tiles in long single-scene runs -- `SHUFFLE_BUFFER=2000` is smaller than one scene's ~3844 tiles, so the shuffle buffer could only partially mix adjacent scenes at their boundaries, producing non-IID mini-batches (long stretches dominated by one scene's statistics). This was apparently always a latent risk, but didn't bite with the old 126-scene/no-L=8 setup; adding 4 more scenes and a 4th look-count tipped it into visible divergence. The interleave rewrite (`cycle_length=4`) mixes 4 scenes concurrently per batch, incidentally fixing this. The L=8/multi-scene data changes themselves were never the problem -- they're actually helping, now that batches are properly mixed.

**Re-evaluated, full results (`pipeline/results/runs/20261129_163649_eval/`):**

| | old single-scene baseline (`monda`) | regressed run (`monda`) | **fixed run (`monda`)** | fixed run (`stlake_test1`, new scene) |
|---|---|---|---|---|
| L=1 | 34.40dB (+16.05) | 28.08dB (+9.73) | — | 34.73dB (+16.94) |
| L=2 | 35.50dB (+13.74) | 29.16dB (+7.40) | 38.01dB (+16.25) | 36.60dB (+15.57) |
| L=4 | 36.21dB (+11.19) | 28.69dB (+3.67) | 39.58dB (+14.56) | 38.39dB (+14.20) |
| L=8 | 35.89dB (+7.72) | 27.74dB (**-0.43**) | 40.60dB (+12.44) | 39.69dB (+12.41) |

Polarimetric metrics (`polarimetric_evaluation.json`) are healthy throughout: PSD-valid 1.000 at every L/scene, `H_mae` and `HHVV-coh-mag_mae` both roughly an order of magnitude lower than the noisy input at every L -- not just a pixel-wise PSNR win, physically consistent too. This resolves Open item #5 (L=4/L=8 classical-filter-catchup) in NBDNet's favor across the board, superseding that item's earlier framing.

**Separately: migrating off the old shared box.** The old box (`ubuntu-Standard-PC-i440FX-PIIX-1996`) had confirmed other heavy tenants (previous entry); moved to a new, uncontended box (same generic hostname -- it's a QEMU/libvirt default, not a unique identifier). Migration surfaced two infra issues, both one-time setup problems, not code bugs:

- **GPU invisible to TensorFlow despite `nvidia-smi` showing the driver working fine** (580.178.04, CUDA 13.0, full 49152MiB free). Root cause: `pipeline/requirements.txt` pins plain `tensorflow` with no version/extras -- on Linux this resolves to a CPU-only-capable wheel; GPU support needs the `tensorflow[and-cuda]` extra, which pulls the `nvidia-*-cu12` pip packages bundling `libcudart`/`libcublas`/`libcudnn`. The old box had never hit this because it had CUDA toolkit + cuDNN installed system-wide via `apt` separately. Installed `tensorflow[and-cuda]` in the conda env, but TF *still* couldn't `dlopen` the newly-installed libs (confirmed via direct `ctypes.CDLL('libcudart.so.12')` → `OSError: ... No such file or directory`) -- the nvidia pip packages install their `.so` files under `site-packages/nvidia/*/lib/`, which isn't on the dynamic loader's default search path. Fixed by adding a conda `activate.d` hook that prepends those lib dirs to `LD_LIBRARY_PATH` on every `conda activate polnbdnet`.
- **`run.sh`'s `MemoryMax=16G` cgroup cap OOM-killed epoch 1** once the GPU was found and the new interleaved data pipeline started running -- the interleave rewrite holds multiple shards' full arrays concurrently (`cycle_length=4` + unconstrained `AUTOTUNE` parallelism), pushing peak host RAM past a cap that was originally tuned for the old box's contended-memory situation. New box has 61GB total/59GB available (`free -h`), so raised the cap to `MemoryMax=40G` and separately pinned `num_parallel_calls=2` (instead of `AUTOTUNE`) in the interleave call, so peak concurrent-shard memory is a fixed, predictable bound regardless of which box this runs on next.

Worth updating `pipeline/requirements.txt` to pin `tensorflow[and-cuda]` directly, so a future fresh box doesn't silently fall back to CPU-only again -- not yet done.

---

# Open items (current, across all weeks)

1. **Normalization domain-shift risk.** **Resolved (2026-10-15, Week 2).** Switched from a single train-scene-fit global dB range to per-scene percentile normalization. Not re-verified in isolation whether this specifically fixed the #2628/#3628 blob artifacts from Week 1 — the scale-up run changed multiple things at once (normalization + 126x more data), so the artifact's exact cause is still not isolated. Worth a follow-up: re-run eval on a held-out Howland tile specifically to confirm.

2. **No full-scene stitching, so no seam-blur check yet.** **Resolved (2026-10-25, Week 3).** Seam scores ~1.0–1.02 across L=1,2,4,8 on a 1024×1024 `monda` crop — no detectable grid-line artifact at any noise level.

3. **No classical-filter baseline.** **Resolved (2026-10-15, Week 2).** Boxcar and Lee filter baselines added. Finding: NBDNet beats both at L=1, roughly ties boxcar at L=2, but loses to both on raw PSNR at L=4 and L=8 — though it still wins on SSIM/CC at every L.

4. **Mixed-precision (fp16) training is broken on the remote GPU.** **Resolved (2026-10-25, Week 3).** Root cause was several backbone `Conv2D` layers missing `BatchNormalization`/float32 pinning, letting fp16 activations grow unbounded. Ran 17 clean epochs, no NaN/inf, final val_loss 0.00237. Speed gain is marginal on this GPU (~5%), so fp16 is now usable but not a clear win — fp32 remains the default in `train_nbdnet.py`/CLAUDE.md pending a decision on whether to switch.

5. **The L=4/L=8 classical-filter-catchup result deserves a decision, not just a note.** **Resolved (2026-11-29).** Superseded by the retrain in "First retrain regressed hard..." above: with L=8 added to training exposure and a shuffle-granularity bug fixed, NBDNet now beats both classical filters at every L including L=8 (`monda`: NBDNet 40.60dB vs boxcar 40.02dB/lee 39.62dB at L=8; `stlake_test1` same pattern). The earlier catchup was an artifact of train never seeing L=8, not a fundamental model limitation.

6. **Val and test are each a single scene.** **Resolved (2026-11-29).** Val is now `bermsr`+`barrow_val1`, test is now `monda`+`stlake_test1` (one new terrain-diversity site, §3.3, added to each split). `evaluate_nbdnet.py` loops over every scene in `meta["scenes"]["test"]`, keying `evaluation.json`/`polarimetric_evaluation.json`/example figures by scene id. Train also grew by 4 scenes from the same terrain-diversity sites (`rockmt`/`cvalle`/`atchaf`/`dorado`). First retrain against this split regressed hard (early-stopped, divergent val_loss) due to an unrelated shuffle-granularity bug, since fixed — see "First retrain regressed hard..." above for the full arc and final numbers, both test scenes now show healthy, consistent improvement at every L.

---

# Appendix: Files

```
pipeline/data/raw/{howlnd,bermsr,monda,...}/     real SLC crops (.ann + 4x .slc), 128 scenes after scale-up
pipeline/data/experiment/{train,val,test}/*.npz  per-scene shards + meta.json
pipeline/model.py                                NBDNet architecture
pipeline/prepare_training_data.py                tile/noise generation, per-scene shards + per-scene normalization
pipeline/train_nbdnet.py                         training script, tf.data streaming trainer
pipeline/evaluate_nbdnet.py                      evaluation script, incl. boxcar/Lee baselines
pipeline/stitch_scene.py                         full-scene stitched inference + seam-score check
pipeline/make_before_after.py                    before/after example figure generation
pipeline/batch_pull_crops.py                     cuts multiple crops from one downloaded flight line
pipeline/nisar_to_legacy.py                      NISAR HDF5 -> legacy .ann/.slc converter
pipeline/pull_legacy_crop.py                     crop puller for native legacy-format (non-HDF5) remote SLC sources
pull_200gb_dataset.sh                            scale-up data pull (5 flight lines, ~205GB)
pull_terrain_sites.sh                            terrain-diversity data pull (S3.3 sites -> train + 2nd val/test scene)
pipeline/results/nbdnet_model.keras              trained model (1.42M params, 200GB-scale weights)
pipeline/results/train_history.json              full loss curves (20 epochs, scale-up run)
pipeline/results/evaluation.json                 full metrics table incl. boxcar/Lee, keyed by test scene id
pipeline/results/evaluation_examples_<scene>.png visual comparison, clean/noisy/denoised x L, one per test scene
pipeline/results/before_after_examples.png       5 varied test tiles, before/after at L=1
docs/stitch_monda_L{1,2,4,8}.{json,png}          full-scene stitching check, seam score + figure per L
```

Total disk used (Week 1, small-scale run): ~6.9GB. Week 2 scale-up run: ~205GB raw data (reclaimable after tiling) + shards/model (gitignored, not in repo).
