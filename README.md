# Underwater Vessel Noise Challenge — 100% Clean-Room Reproducible Code (`samwell`)

## 1. Compliance & Data Provenance (`Threads #35368, #36366, #36407, #36420`)
- **Zero `Test.csv` Fitting / Diagnostics:** `Test.csv` is treated strictly as an inference-only input at evaluation time. No `Test.csv` distributions, histograms, summary statistics, blend weights, or per-window source matches are used anywhere in this repository.
- **Public Datasets Used:**
  1. `South_African_Real_Acoustics.zip` & `Test.csv` / `sample_submission.csv` (Official Zindi competition release, placed under `data/raw/` and unpacked to `data/sa/`).
  2. **VTUAD (rebuilt) v1.3.2 strict-interval recordings** (`509` vessel + `16` ambient clips), Zenodo DOI: `https://doi.org/10.5281/zenodo.23037895` (**CC BY 4.0**, publicly declared on the competition discussion board in Thread `#36063`).

## 2. Environment & Dependencies
Open-source Python (`>=3.10`) packages only (`requirements.txt` equivalent):
```bash
pip install numpy pandas pyarrow torch scipy matplotlib
```
*(All local evaluation, self-supervised `SABackgroundNet`, 10-station South African atlas bootstrapping, and figure generation run deterministically on CPU with `< 1.5 GB` RAM; 28,000-step neural training runs in ~6 hours on a single Colab `L4` GPU.)*

## 3. Exact Step-by-Step Reproduction (Fixed Seeds)

### Step A — Prepare Cached Minute/2s Acoustic Arrays (One-Time)
```bash
# 1. Convert VTUAD v1.3.2 strict WAVs into 2-second 25-band linear power segments:
python3 scripts/convert_vtuad_seg.py

# 2. Cut 15-minute South African background windows (auto-cached on first call to vnoise.backgrounds.load()):
python3 -c "import sys; sys.path.insert(0,'src'); from vnoise import backgrounds as B; B.load()"
```

### Step B — Train Clean-Room Benchmark Models & Self-Supervised `SABackgroundNet`
```bash
# C1: 100% Clean-Room WideFreqResNet on 5 clean 15/15 SA sites -> 0.983580 Public LB (ugNnGWeM)
python3 scripts/train_v20_clean.py \
  --arch res_wide --feat clean49 --no-phys-refiner --no-ov-upweight \
  --steps 28000 --bs 256 --seed 200 --tag v20_clean_wide49_val --out runs/v20_clean_wide49_colab/results

# C3: 100% Clean-Room FreqPyramidUNet (2D-RoPE global attention) -> 0.93763 unseen hulls (-22% RMSE vs C1)
python3 scripts/train_v20_clean.py \
  --arch pyramid_unet --feat clean49 --no-phys-refiner --no-ov-upweight --all-stations \
  --steps 28000 --bs 256 --seed 202 --tag v20_clean_unet49_all --out runs/v20_clean_unet49_all_colab/results

# Self-Supervised Calibrated SA Ocean Background Model (0.31M params, 94.8% empirical 95%-CI coverage):
python3 scripts/train_sa_bg.py --device cpu --steps 2500 --bs 64 --seed 2026 --out runs/sa_bg_net

# C7/C9/C10: Additional Clean-Room Families (WideFreqResNet, MultiScaleAxialNet, FreqPyramidUNet; clean53/clean73, Legendre + RBF-GP DR):
python3 scripts/train_v20_clean.py --arch res_wide --feat clean53 --site-alpha 0.0 --p-drift 0.0 --no-phys-refiner --no-ov-upweight --steps 36000 --bs 256 --seed 221 --tag v22_clean_wide53_val
python3 scripts/train_v20_clean.py --arch res_wide --feat clean73 --sim-mode dr --zero-bias --site-alpha 0.50 --bg-sd-pow 0.0 --p-drift 0.0 --no-phys-refiner --no-ov-upweight --width 384 --depth 16 --steps 28000 --bs 512 --seed 255 --tag v25_clean_dr_wide73_fast
python3 scripts/train_v20_clean.py --arch ms_axial --feat clean73 --sim-mode dr --zero-bias --site-alpha 0.50 --bg-sd-pow 0.0 --p-drift 0.0 --no-phys-refiner --no-ov-upweight --width 288 --depth 12 --steps 24000 --bs 512 --seed 256 --tag v25_clean_dr_axial73_fast
python3 scripts/train_v20_clean.py --arch pyramid_unet --feat clean73 --sim-mode dr --zero-bias --site-alpha 0.35 --bg-sd-pow 0.0 --p-drift 0.0 --no-phys-refiner --no-ov-upweight --all-stations --steps 20000 --bs 256 --seed 257 --tag v25_clean_dr_unet73_fast
```

### Step C — Reproduce All Write-Up Tables, Cross-Simulator Matrix, 10-Station SA Atlas & 300-DPI Figures
```bash
python3 scripts/build_writeup_evidence.py
python3 scripts/build_clean_writeup_v2.py
python3 scripts/eval_cross_sim_clean.py
python3 scripts/build_clean_writeup_figures_v2.py
python3 scripts/compile_writeup_pdf.py
```
Or open `reproduce_clean_pipeline.ipynb` in Jupyter / Google Colab for an interactive walkthrough.
