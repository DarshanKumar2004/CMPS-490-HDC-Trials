# Bit Flip Resilience Utilizing Hyperdimensional Computing
### Simulated Using GOES-16 Satellite X-ray Flux Data
**Darshan Kumar — CMPS 490 Senior Project, University of Louisiana at Lafayette**

---

## Overview

This project evaluates the radiation robustness of Hyperdimensional Computing (HDC) against traditional machine learning models (Random Forest, SVM, Neural Network) under simulated radiation-induced bit flip conditions representative of geostationary orbit. Classification accuracy is measured across two trials using solar flare detection on the GOES-16 X-ray flux dataset.

---

## What Is Missing From This Repository

| Missing File | Why | How to Get It |
|---|---|---|
| `solar_flare_data/goes_xray_2023_6m.csv` | 992 MB — exceeds GitHub's 100 MB limit | Downloaded automatically on first run via SunPy |
| `solar_flare_env/` | Virtual environment — do not commit these | Recreate locally (see setup below) |

---

## Setup

**Requirements:** Python 3.13.2

**1. Clone the repository**
```bash
git clone git@github.com:DarshanKumar2004/CMPS-490-HDC-Trials.git
cd CMPS-490-HDC-Trials
```

**2. Create a virtual environment**
```bash
python -m venv solar_flare_env
```

**3. Activate it**

Windows:
```bash
solar_flare_env\Scripts\activate
```

Mac/Linux:
```bash
source solar_flare_env/bin/activate
```

**4. Install dependencies**
```bash
pip install numpy pandas matplotlib seaborn scikit-learn sunpy
```

---

## Running the Project

Always run from the repository root:

```bash
python solar_flare_poc.py
```

On first run, the script will automatically download ~480 MB of GOES-16 X-ray flux data (January–June 2023) via SunPy. This is cached locally so subsequent runs skip the download.

---

## Menu Options

```
[1] Full Evaluation (6 months, C-class and above)
[2] M-class Only (6 months, M/X flares only)
[3] Fast Test (3 months)
[4] Accumulated Damage Only (re-generates Trial 1 plots from existing CSVs)
[5] Mission Profile Experiment (Trial 2 — 10-year solar cycle simulation)
```

**Option 1/2/3** runs Trial 1 — transient bit flip injection during inference at rates from 0–30%.

**Option 5** runs Trial 2 — cumulative bit flip accumulation in model weights across three 10-year solar cycle mission profiles.

---

## Results

Results are saved to the `results/` folder, organized by trial:

```
results/
├── Trial 1/
│   ├── robustness_curve.png
│   ├── degradation_bars.png
│   ├── relative_degradation.png
│   └── results.csv
└── Trial 2/
    ├── mission_profile_A_Launch_at_Solar_Minimum.png
    ├── mission_profile_B_Launch_at_Solar_Maximum.png
    ├── mission_profile_C_Active_Cycle_plus_SPE_Events.png
    ├── mission_profile_summary.png
    └── results_mission_profile.csv
```

---

## Dataset

**GOES-16 X-ray flux data** (XRSA channel, 1–8 Å)
- Source: NOAA National Centers for Environmental Information
- Period: January–June 2023
- Cadence: 1 minute
- Download: Automatic via [SunPy](https://sunpy.org/)

---

## Advisor

Dr. Sercan Aygun — CMIX Lab, University of Louisiana at Lafayette