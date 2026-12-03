# Separating Added Vessel Passages from Ocean Ambient Noise and Mapping Calibrated Relative Acoustic Activity Across Ten South African Hydrophone Stations

**Author:** Samuel Donkor (`samwell`) | **Challenge:** Zindi Underwater Vessel Noise Challenge (French Embassy in South Africa) | **Compliance:** 100% Clean-Room Pipeline (Zero `Test.csv` Fitting or Diagnostics)

- **Research Write-Up PDF (7 pages):** [`runs/writeup_v2/Zindi_Vessel_Noise_Research_WriteUp.pdf`](runs/writeup_v2/Zindi_Vessel_Noise_Research_WriteUp.pdf)
- **Interactive Reproduction Notebook:** [`reproduce_clean_pipeline.ipynb`](reproduce_clean_pipeline.ipynb)

---

## Overview

Passive acoustic monitoring (PAM) along South Africa's coastline confronts two distinct physical estimation problems:

1. **Controlled Vessel-Passage Attribution (`share_added_vessel`):** Isolating the linear energy fraction of a controlled added vessel passage from dynamic ocean ambient noise and non-vessel transients under unknown shallow-water propagation channels.
2. **Ecological Soundscape Mapping (1.72M Uncalibrated Records):** Transforming 110,159 non-overlapping 15-minute windows across 10 coastal stations and 17 hydrophone deployments into an uncertainty-calibrated relative acoustic activity atlas without AIS ground truth or hydrophone sensitivity curves.

Every simulator, analytical feature, neural model, and ensemble in this repository is built strictly from shallow-water acoustics and public training archives, with **zero `Test.csv` statistics, histograms, or tuning**.

---

## Key Findings

- **Low-Frequency Swell-vs-Propulsion Crossover:** Disaggregated error forensics show 54.9% of total squared error originates below 251 Hz (29.5% in 31.6–79.4 Hz), where South Africa's steep ocean-swell slope (−27.3 dB) crosses VTUAD ship-propulsion roll-off (−8.7 dB). Top 1% hardest windows account for 52.4% of MSE, and 73.6% involves ambient-decoy ambiguity or simultaneous overlap (vs 0.1% on quiet windows at RMSE = 0.00187).
- **Clean-Room Progression (`B0` to `C10`):** Combining a 4-mode orthonormal Legendre waveguide simulator, exact `float64` Cholesky Legendre-basis similarity features, and three orthogonal neural families (`WideFreqResNet`, `MultiScaleAxialNet`, `FreqPyramidUNet` with 2D-RoPE) advances from `0.753868` (constant baseline) to **`0.983856` live Public LB** (`C7`, 15.2x RMSE reduction), **`0.93858` LB ROC-AUC** (`C6`), and **`0.98471` 3-regime unseen-station mean** (`C10`, 70% strictly unseen 5-site 50/50 Legendre+RBF-GP simplex + 30% 10-site UNets).
- **Hardware Forensics & Zero-Shot Generalization Gate:** Auditing all 110,159 archive windows uncovered +30 to +33 dB minute-0 SoundTrap ST600 preamplifier wake-up impulses (99.7–99.8% of windows at Cape Recife and Riy Banks; 58–77% of `:00` hourly starts at Richards Bay) plus a +31.9 dB (1,550x) uncalibrated gain span across 14 deployments. Zero-shot gating revealed that scaling self-supervised `SABackgroundNet` (0.31M to 1.09M params) cuts synthetic blob error 2.1x (4.66 to 2.63 dB) yet regresses by 2.61 dB on real unseen vessels (9.66 to 12.27 dB), whereas analytical IRLS AR(1) (3.19 dB) stays 3.8x sharper.
- **Ten-Station Relative Acoustic Atlas & External Validation:** Across 103,219 QC windows, major commercial ports rank #1–#4 (Richards Bay 12.41 dB, Durban 11.19 dB, Sea Point 9.89 dB, Saldanha Bay 9.60 dB), well above St Croix Island MPA (5.55 dB [5.14, 5.98]). Zero-label validation against withheld 10–25 Hz infrasonic blade-rate bands (`r = +0.627`), 12.6–40 kHz snapping-shrimp biophony (`r = −0.403` for LF−HF), and a season-matched **+6.62 dB (4.6x energy)** post-December 2023 Red Sea Cape-rerouting surge on a single continuous Richards Bay hydrophone independently confirms physical validity.

![Ten-Station South African Coastal Soundscape Map and Activity Ranking](runs/writeup_v2/figures/fig3_sa_10site_atlas_and_uncertainty.png)

---

## Headline Benchmark Results (0% `Test.csv`)

| Stage | Clean-Room Model / Ensemble | Sites | Params | `clean_vs` | Live Public LB (1−RMSE) | LB ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| `B0` | Official 0.10 constant baseline | – | 0.0M | 0.75956 | 0.753868 | – |
| `B3` | Factorized LightGBM (window summary) | 5 | 0.1M | 0.79666 | – | – |
| `C1` | `WideFreqResNet` (`clean49`, 15/15 sites) | 5 | 24.7M | 0.97952 | 0.983580 | 0.93511 |
| `C3` | `FreqPyramidUNet` (2D-RoPE, `clean49`) | 10* | 15.6M | 0.98329* | 0.979380 | 0.93169 |
| `C6` | `WideFreqResNet` (`clean53`, no drift) | 5 | 24.7M | 0.98339 | 0.977915 | **0.93858** |
| **`C7`** | **3-Family Balanced Legendre (`qtD5XYKe`)** | 5+10* | 86.7M | 0.98427 | **0.983856** | 0.93324 |
| `C8` | v24 3-Family + `SABackgroundNet` (negative ablation) | 5+10* | 131.6M | 0.98506 | 0.983361 | 0.93620 |
| `C9` | v25 RBF-GP Multipath 3-Family (support truncation) | 5+10* | 81.7M | 0.98328 | 0.980970 | 0.93296 |
| **`C10`** | **Cross-Sim 8-Model (`V8Q3b73K`, #1 3-Regime CV: 0.98471)** | 5+10* | 193.0M | **0.98446** | **0.983351** | 0.93384 |

*\*Asterisks denote 10-site training; all 5-site models have 0% station overlap with `vs` (Durban, Saldanha Bay, Bird Island). Full 9-model x 3-regime cross-simulator matrix is in [`runs/writeup_v2/cross_sim_matrix.csv`](runs/writeup_v2/cross_sim_matrix.csv).*

---

## Repository Structure

```text
.
├── README.md                                  # This file
├── reproduce_clean_pipeline.ipynb             # Interactive reproduction walkthrough
├── src/vnoise/
│   ├── sim_clean.py                           # Clean-room 4-mode Legendre + RBF-GP waveguide simulator
│   ├── libmatch_clean.py                      # Analytical IRLS AR(1), WinSVD & float64 Cholesky WLS features
│   ├── arch_v18.py                            # WideFreqResNet, MultiScaleAxialNet & FreqPyramidUNet (2D-RoPE)
│   ├── sa_bg_net.py                           # Self-supervised calibrated SABackgroundNet (B_hat <= X)
│   └── backgrounds.py, core.py, ...           # Window extraction & shared acoustic utilities
├── scripts/
│   ├── convert_vtuad_seg.py                   # Convert VTUAD v1.3.2 strict WAVs to 2 s 25-band power arrays
│   ├── train_v20_clean.py                     # Clean-room neural training (clean49 / clean53 / clean73)
│   ├── train_sa_bg.py                         # Self-supervised SABackgroundNet training & zero-shot gate
│   ├── eval_cross_sim_clean.py                # 9-model x 3-regime unseen-station benchmark (n = 5,632)
│   ├── build_writeup_evidence.py              # SA archive QC audit & 1,000-day block-bootstrap atlas
│   ├── build_clean_writeup_v2.py              # Disaggregated error forensics & 62-band external validation
│   ├── build_clean_writeup_figures_v2.py      # Generate 4 Nature-style 300-DPI figures
│   └── compile_writeup_pdf.py                 # Compile 7-page Nature-style 2-column PDF
└── runs/
    ├── sa_bg_net/                             # Trained SABackgroundNet-v1 EMA weights & gate JSONs
    ├── writeup/                               # SA archive QC & spatiotemporal bootstrap CSVs
    └── writeup_v2/                            # Clean-room CSVs/JSONs, figures/, Markdown & compiled PDF
```

---

## Compliance & Data Provenance

- **Zero `Test.csv` Fitting or Diagnostics:** Compliant with Zindi organizer rulings (Threads `#35368`, `#36366`, `#36407`). `Test.csv` is strictly inference-only; no test statistics, histograms, blend weights, or per-window archive matches are used anywhere.
- **Datasets Used:**
  1. **South African Real Acoustics Archive** (`South_African_Real_Acoustics.zip`, 10 coastal stations, 17 deployments, 1,715,779 one-minute records; official Zindi challenge release, unpack to `data/sa/`).
  2. **VTUAD Rebuilt v1.3.2 Strict Underwater Acoustic Dataset** (509 vessel clips across 178 hulls and 16 ambient clips; Zenodo DOI [`10.5281/zenodo.23037895`](https://doi.org/10.5281/zenodo.23037895); Licence: **CC BY 4.0**, declared in Zindi Thread `#36063`).

---

## Deterministic Reproduction

### 1. Environment (Python >= 3.10)
```bash
pip install numpy pandas pyarrow torch scipy matplotlib
```
All local evaluations, `SABackgroundNet` training, 10-station day-bootstrap atlas generation, figure rendering, and PDF compilation run deterministically on CPU (`< 1.5 GB` RAM). Neural benchmark training (`20k–36k` steps) runs in ~4–6 hours on a single L4 GPU.

### 2. Prepare Cached Acoustic Arrays (One-Time)
```bash
python3 scripts/convert_vtuad_seg.py
python3 -c "import sys; sys.path.insert(0,'src'); from vnoise import backgrounds as B; B.load()"
```

### 3. Train Clean-Room Models & `SABackgroundNet` (Fixed Seeds)
```bash
# C1: WideFreqResNet (5 clean 15/15 sites -> 0.983580 Public LB)
python3 scripts/train_v20_clean.py \
  --arch res_wide --feat clean49 --no-phys-refiner --no-ov-upweight \
  --steps 28000 --bs 256 --seed 200 --tag v20_clean_wide49_val --out runs/v20_clean_wide49_colab/results

# C3: FreqPyramidUNet (2D-RoPE global attention, 10 sites -> -22% unseen-hull RMSE)
python3 scripts/train_v20_clean.py \
  --arch pyramid_unet --feat clean49 --no-phys-refiner --no-ov-upweight --all-stations \
  --steps 28000 --bs 256 --seed 202 --tag v20_clean_unet49_all --out runs/v20_clean_unet49_all_colab/results

# Self-Supervised Calibrated SABackgroundNet-v1 (0.31M params, 94.8% empirical 95%-CI coverage)
python3 scripts/train_sa_bg.py --device cpu --steps 2500 --bs 64 --seed 2026 --out runs/sa_bg_net

# Additional Cross-Simulator Families (Legendre clean53 + RBF-GP DR clean73)
python3 scripts/train_v20_clean.py --arch res_wide --feat clean53 --site-alpha 0.0 --p-drift 0.0 --no-phys-refiner --no-ov-upweight --steps 36000 --bs 256 --seed 221 --tag v22_clean_wide53_val
python3 scripts/train_v20_clean.py --arch res_wide --feat clean73 --sim-mode dr --zero-bias --site-alpha 0.50 --bg-sd-pow 0.0 --p-drift 0.0 --no-phys-refiner --no-ov-upweight --width 384 --depth 16 --steps 28000 --bs 512 --seed 255 --tag v25_clean_dr_wide73_fast
python3 scripts/train_v20_clean.py --arch ms_axial --feat clean73 --sim-mode dr --zero-bias --site-alpha 0.50 --bg-sd-pow 0.0 --p-drift 0.0 --no-phys-refiner --no-ov-upweight --width 288 --depth 12 --steps 24000 --bs 512 --seed 256 --tag v25_clean_dr_axial73_fast
python3 scripts/train_v20_clean.py --arch pyramid_unet --feat clean73 --sim-mode dr --zero-bias --site-alpha 0.35 --bg-sd-pow 0.0 --p-drift 0.0 --no-phys-refiner --no-ov-upweight --all-stations --steps 20000 --bs 256 --seed 257 --tag v25_clean_dr_unet73_fast
```

### 4. Reproduce All Tables, Figures & 7-Page PDF (CPU)
```bash
python3 scripts/build_writeup_evidence.py
python3 scripts/build_clean_writeup_v2.py
python3 scripts/eval_cross_sim_clean.py
python3 scripts/build_clean_writeup_figures_v2.py && python3 scripts/compile_writeup_pdf.py
```
