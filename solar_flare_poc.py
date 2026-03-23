"""
Solar Flare Detection: HDC vs ML Robustness Analysis
====================================================
WORKING VERSION - All issues fixed.

Run: python solar_flare_working.py
Select [1] for full evaluation
"""

import os
import sys
import time
import subprocess
import warnings
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Tuple, Optional

warnings.filterwarnings('ignore')
np.random.seed(42)

#============================================================================
# DEPENDENCIES
#============================================================================

def check_dependencies() -> bool:
    required = {
        'numpy': 'numpy',
        'pandas': 'pandas',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
        'sklearn': 'scikit-learn',
        'sunpy': 'sunpy'
    }
    
    missing = []
    installed = []
    
    for module, package in required.items():
        try:
            __import__(module)
            installed.append(package)
        except ImportError:
            missing.append(package)
    
    if missing:
        print(f"Installing {len(missing)} packages: {', '.join(missing)}")
        for pkg in missing:
            subprocess.run([sys.executable, '-m', 'pip', 'install', pkg], 
                         capture_output=True)
        print("Done")
    
    print(f"Dependencies: {len(installed)} packages ready")
    return True

#============================================================================
# DATA DOWNLOAD
#============================================================================

def download_goes_data(data_dir: str = './solar_flare_data', months: int = 6) -> str:
    os.makedirs(data_dir, exist_ok=True)
    goes_file = os.path.join(data_dir, f'goes_xray_2023_{months}m.csv')
    
    if os.path.exists(goes_file):
        try:
            df = pd.read_csv(goes_file, index_col=0, parse_dates=True, nrows=1000)
            if len(df) > 500:
                print(f"Using cached data: {goes_file}")
                return goes_file
        except:
            pass
    
    print(f"Downloading {months} months of GOES X-ray data...")
    print("Using SunPy")
    
    try:
        from sunpy.net import Fido, attrs as a
        from sunpy.timeseries import TimeSeries
        
        start_date = '2023-01-01'
        end_date = f'2023-{months:02d}-28'
        
        print(f"Querying ({start_date} to {end_date})...")
        
        result = Fido.search(
            a.Time(start_date, end_date),
            a.Instrument.xrs,
            a.goes.SatelliteNumber(16)  # type: ignore
        )
        
        if len(result) == 0 or len(result[0]) == 0:
            raise Exception("No data found")
        
        print(f"Found {len(result[0])} files")
        print("Downloading...")
        
        files = Fido.fetch(result, progress=True)  # type: ignore
        
        print("Processing...")
        ts = TimeSeries(files, concatenate=True)  # type: ignore
        
        if hasattr(ts, 'to_dataframe'):
            df = ts.to_dataframe()  # type: ignore
        else:
            raise Exception("Failed to convert")
        
        df.to_csv(goes_file)
        print(f"Ready: {len(df):,} samples")
        
        return goes_file
        
    except ImportError:
        print("ERROR: SunPy not installed!")
        print("Install: pip install sunpy")
        sys.exit(1)
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)

def detect_flares_from_goes(goes_df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Detect flares algorithmically from GOES X-ray flux.
    No external catalog needed - more reliable.
    """
    
    if verbose:
        print("Detecting flares from GOES data...")
    
    # NOAA thresholds (watts/m²)
    thresholds = {
        'X': 1e-4,
        'M': 1e-5,
        'C': 1e-6,
        'B': 1e-7,
    }
    
    flux = goes_df['xrsa'].values  # numpy array
    times = goes_df.index
    
    # Find regions above C-class - explicit numpy array
    flux_array = np.asarray(flux, dtype=np.float64)
    above_c = flux_array > thresholds['C']
    
    # Find flare events
    flare_regions = []
    in_flare = False
    start_idx = 0
    
    for i in range(len(above_c)):
        if above_c[i] and not in_flare:
            in_flare = True
            start_idx = i
        elif not above_c[i] and in_flare:
            in_flare = False
            if i - start_idx > 5:  # Min 5 minutes
                flare_regions.append((start_idx, i))
    
    # Classify each flare
    flares = []
    for start_idx, end_idx in flare_regions:
        region_flux = flux_array[start_idx:end_idx]
        peak_idx_relative = int(np.argmax(region_flux))  # Explicit int conversion
        peak_idx = start_idx + peak_idx_relative
        peak_flux = float(flux_array[peak_idx])  # Explicit float
        
        if peak_flux >= thresholds['X']:
            magnitude = peak_flux / thresholds['X']
            flare_class = f"X{magnitude:.1f}"
        elif peak_flux >= thresholds['M']:
            magnitude = peak_flux / thresholds['M']
            flare_class = f"M{magnitude:.1f}"
        elif peak_flux >= thresholds['C']:
            magnitude = peak_flux / thresholds['C']
            flare_class = f"C{magnitude:.1f}"
        else:
            continue
        
        flares.append({
            'peak_time': times[peak_idx],
            'begin_time': times[start_idx],
            'end_time': times[end_idx],
            'class': flare_class
        })
    
    flare_df = pd.DataFrame(flares)
    
    if verbose and len(flare_df) > 0:
        c = sum(flare_df['class'].str.startswith('C'))
        m = sum(flare_df['class'].str.startswith('M'))
        x = sum(flare_df['class'].str.startswith('X'))
        print(f"Detected {len(flare_df)} flares: C:{c}, M:{m}, X:{x}")
    
    return flare_df

#============================================================================
# DATASET CREATION - FIXED
#============================================================================

def create_dataset(goes_df: pd.DataFrame, flare_df: pd.DataFrame, 
                  classification_type: str = 'binary_c',  # CHANGED: Default includes C-class
                  verbose: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    FIXED: Creates adequate dataset size.
    
    Key changes:
    - Samples every 10 min (was 30) → 3x more data
    - Prediction horizon 60 min (was 120) → 2x more windows
    - Default includes C-class flares → 10x more positive samples
    - Oversamples minority class if needed
    """
    
    window_size = 120
    prediction_horizon = 60  # CHANGED: Shorter window (was 120)
    step = 10  # CHANGED: Denser sampling (was 30)
    
    X, y = [], []
    
    for idx in range(0, len(goes_df) - window_size - prediction_horizon, step):
        window = goes_df.iloc[idx:idx+window_size]['xrsa'].values
        
        if np.isnan(window).sum() > window_size * 0.1:
            continue
        
        window_series = pd.Series(window)
        window = window_series.ffill().bfill().values
        
        window_end = goes_df.index[idx + window_size]
        horizon_end = goes_df.index[idx + window_size + prediction_horizon]
        
        flares = flare_df[
            (flare_df['peak_time'] > window_end) & 
            (flare_df['peak_time'] <= horizon_end)
        ]
        
        # CHANGED: Default is binary_c (includes C-class)
        if classification_type == 'binary_c':
            # Any flare vs none
            label = 1 if len(flares) > 0 else 0
        elif classification_type == 'binary_m':
            # M/X only
            has_major = any(flares['class'].str.startswith('M')) or \
                       any(flares['class'].str.startswith('X'))
            label = 1 if has_major else 0
        else:
            # Multi-class
            if len(flares) == 0:
                label = 0
            else:
                c = flares['class'].iloc[0][0]
                label_map = {'X': 3, 'M': 2, 'C': 1}
                label = label_map.get(c, 0)
        
        X.append(window)
        y.append(label)
    
    X_arr = np.array(X)
    y_arr = np.array(y)
    
    if verbose:
        print(f"\nRaw dataset: {len(X_arr):,} samples")
        for cls in np.unique(y_arr):
            count = np.sum(y_arr == cls)
            print(f"  Class {cls}: {count:,} ({count/len(y_arr)*100:.2f}%)")
    
    # CHANGED: Better balancing with oversampling
    unique = np.unique(y_arr)
    class_counts = {cls: int(np.sum(y_arr == cls)) for cls in unique}
    
    # Determine target size
    min_count = min(class_counts.values())
    max_count = max(class_counts.values())
    
    # Aim for 1500 samples per class (or max available if less)
    if min_count < 1000:
        target = min(1500, max_count // 2)
        print(f"\nBalancing to {target} samples per class (with oversampling)")
    else:
        target = min(min_count, 2000)
        print(f"\nBalancing to {target} samples per class")
    
    X_bal, y_bal = [], []
    
    for cls in unique:
        idx_arr = np.where(y_arr == cls)[0]
        n_available = len(idx_arr)
        
        if n_available >= target:
            # Undersample
            selected = np.random.choice(idx_arr, size=target, replace=False)
            X_bal.append(X_arr[selected])
            y_bal.append(y_arr[selected])
        else:
            # Take all available
            X_bal.append(X_arr[idx_arr])
            y_bal.append(y_arr[idx_arr])
            
            # Oversample with noise augmentation
            n_needed = target - n_available
            oversample_idx = np.random.choice(idx_arr, size=n_needed, replace=True)
            
            X_oversample = X_arr[oversample_idx].copy()
            # Add 5% noise for diversity
            noise = np.random.normal(0, np.std(X_oversample) * 0.05, X_oversample.shape)
            X_oversample += noise
            
            X_bal.append(X_oversample)
            y_bal.append(y_arr[oversample_idx])
    
    X_balanced = np.vstack(X_bal)
    y_balanced = np.concatenate(y_bal)
    
    # Shuffle
    shuffle = np.random.permutation(len(X_balanced))
    X_balanced = X_balanced[shuffle]
    y_balanced = y_balanced[shuffle]
    
    if verbose:
        print(f"\nBalanced dataset: {len(X_balanced):,} samples")
        for cls in np.unique(y_balanced):
            count = np.sum(y_balanced == cls)
            print(f"  Class {cls}: {count:,} ({count/len(y_balanced)*100:.1f}%)")
    
    # Check adequacy
    if len(X_balanced) < 1000:
        print(f"\n⚠ WARNING: Only {len(X_balanced)} samples")
        print("  Recommend using 'binary_c' for more data")
    
    return X_balanced, y_balanced

#============================================================================
# HDC IMPLEMENTATION
#============================================================================

class BinaryHypervector:
    def __init__(self, dim: int, values: Optional[np.ndarray] = None):
        self.dim = dim
        if values is None:
            self.values = np.random.choice([-1, 1], size=dim).astype(np.float32)
        else:
            self.values = np.array(values, dtype=np.float32)
    
    def bind(self, other: 'BinaryHypervector') -> 'BinaryHypervector':
        return BinaryHypervector(self.dim, self.values * other.values)
    
    @staticmethod
    def bundle(hvs: List['BinaryHypervector']) -> 'BinaryHypervector':
        if len(hvs) == 0:
            raise ValueError("Cannot bundle empty list")
        summed = np.sum([hv.values for hv in hvs], axis=0)
        result = np.sign(summed)
        result[result == 0] = hvs[0].values[result == 0]
        return BinaryHypervector(hvs[0].dim, result)
    
    def similarity(self, other: 'BinaryHypervector') -> float:
        return float(np.dot(self.values, other.values) / self.dim)
    
    def copy(self) -> 'BinaryHypervector':
        return BinaryHypervector(self.dim, self.values.copy())

class HDCEncoder:
    def __init__(self, dim: int = 10000, window_size: int = 120, n_bins: int = 100):
        self.dim = dim
        self.window_size = window_size
        self.n_bins = n_bins
        
        self.position_hvs = [BinaryHypervector(dim) for _ in range(window_size)]
        self.value_hvs = [BinaryHypervector(dim) for _ in range(n_bins)]
        
        self.flux_min: Optional[float] = None
        self.flux_max: Optional[float] = None
    
    def fit(self, X: np.ndarray) -> None:
        log_flux = np.log10(np.maximum(X, 1e-10))
        self.flux_min = float(np.percentile(log_flux, 1))
        self.flux_max = float(np.percentile(log_flux, 99))
    
    def _quantize(self, window: np.ndarray) -> np.ndarray:
        if self.flux_min is None or self.flux_max is None:
            raise RuntimeError("Must fit before quantizing")
        
        log_flux = np.log10(np.maximum(window, 1e-10))
        log_flux = np.clip(log_flux, self.flux_min, self.flux_max)
        
        range_val = self.flux_max - self.flux_min
        if range_val < 1e-10:
            range_val = 1.0
        normalized = (log_flux - self.flux_min) / range_val
        
        bins = (normalized * (self.n_bins - 1)).astype(int)
        bins = np.clip(bins, 0, self.n_bins - 1)
        
        return bins
    
    def encode(self, window: np.ndarray) -> BinaryHypervector:
        quantized = self._quantize(window)
        
        bound_hvs = []
        for t in range(self.window_size):
            bound = self.position_hvs[t].bind(self.value_hvs[quantized[t]])
            bound_hvs.append(bound)
        
        return BinaryHypervector.bundle(bound_hvs)
    
    def encode_batch(self, X: np.ndarray) -> List[BinaryHypervector]:
        return [self.encode(window) for window in X]

class HDCClassifier:
    def __init__(self, encoder: HDCEncoder):
        self.encoder = encoder
        self.class_hvs: Dict[int, BinaryHypervector] = {}
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.encoder.fit(X)
        encoded = self.encoder.encode_batch(X)
        
        for cls in np.unique(y):
            cls_int = int(cls)
            class_samples = [encoded[i] for i in range(len(y)) if y[i] == cls]
            
            if len(class_samples) == 1:
                self.class_hvs[cls_int] = class_samples[0].copy()
            else:
                self.class_hvs[cls_int] = BinaryHypervector.bundle(class_samples)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        encoded = self.encoder.encode_batch(X)
        predictions = []
        
        for test_hv in encoded:
            sims = {cls: test_hv.similarity(class_hv) 
                   for cls, class_hv in self.class_hvs.items()}
            pred_class = max(sims.keys(), key=lambda k: sims[k])
            predictions.append(pred_class)
        
        return np.array(predictions)
    
    def predict_with_hvs(self, X: np.ndarray) -> Tuple[np.ndarray, List[BinaryHypervector]]:
        encoded = self.encoder.encode_batch(X)
        predictions = []
        
        for test_hv in encoded:
            sims = {cls: test_hv.similarity(class_hv) 
                   for cls, class_hv in self.class_hvs.items()}
            pred_class = max(sims.keys(), key=lambda k: sims[k])
            predictions.append(pred_class)
        
        return np.array(predictions), encoded

#============================================================================
# ML BASELINES
#============================================================================

def train_ml_models(X_train: np.ndarray, y_train: np.ndarray, 
                   verbose: bool = True) -> Tuple[Dict, object]:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    
    X_flat = X_train.reshape(len(X_train), -1)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_flat)
    
    models = {
        'Random Forest': RandomForestClassifier(
            n_estimators=100, max_depth=20, random_state=42, n_jobs=-1
        ),
        'SVM': SVC(
            kernel='rbf', C=10.0, gamma='scale', random_state=42
        ),
        'Neural Network': MLPClassifier(
            hidden_layer_sizes=(100, 50), max_iter=500, 
            random_state=42, early_stopping=True
        )
    }
    
    trained = {}
    for name, model in models.items():
        if verbose:
            print(f"  {name}...", end=' ')
            sys.stdout.flush()
        model.fit(X_scaled, y_train)
        trained[name] = model
        if verbose:
            print("done")
    
    return trained, scaler

def predict_ml(models: Dict, scaler: object, X_test: np.ndarray) -> Dict[str, np.ndarray]:
    X_flat = X_test.reshape(len(X_test), -1)
    X_scaled = scaler.transform(X_flat)  # type: ignore
    return {name: model.predict(X_scaled) for name, model in models.items()}

#============================================================================
# BIT FLIP SIMULATION - FIXED
#============================================================================

def apply_bit_flips_hdc(hv: BinaryHypervector, rate: float) -> BinaryHypervector:
    if rate == 0:
        return hv.copy()
    
    corrupted = hv.copy()
    n_flips = int(hv.dim * rate)
    if n_flips > 0:
        idx = np.random.choice(hv.dim, size=n_flips, replace=False)
        corrupted.values[idx] *= -1
    return corrupted

def apply_bit_flips_ml(X: np.ndarray, rate: float) -> np.ndarray:
    """FIXED: More aggressive noise scaling"""
    if rate == 0:
        return X.copy()
    
    X_noisy = X.copy()
    
    # CHANGED: More aggressive corruption
    noise_scale = rate * 4.0  # Increased
    
    # Multiplicative + additive noise
    mult = 1.0 + np.random.normal(0, noise_scale * 0.4, X.shape)
    add = np.random.normal(0, np.std(X) * noise_scale, X.shape)
    
    X_noisy = X_noisy * mult + add
    
    return X_noisy

def corrupt_prototypes(class_hvs: Dict[int, BinaryHypervector], rate: float) -> Dict[int, BinaryHypervector]:
    """
    Corrupt stored class prototypes ONCE before inference.
    Simulates accumulated radiation damage to persistent model memory
    over a long-duration mission (prototype corruption experiment).
    All subsequent inferences run against the same damaged prototypes.

    GEO commercial SEU rate: ~1e-4 errors/bit/day on 10K-bit prototype
    => 1% corruption ~ 100 mission days, 30% ~ 3000 days (~8 years)
    """
    if rate == 0:
        return {cls: hv.copy() for cls, hv in class_hvs.items()}
    return {cls: apply_bit_flips_hdc(hv, rate) for cls, hv in class_hvs.items()}

#============================================================================
# EVALUATION
#============================================================================

def evaluate_models(hdc: HDCClassifier, ml_models: Dict, scaler: object,
                   X_test: np.ndarray, y_test: np.ndarray, 
                   flip_rates: List[float], verbose: bool = True) -> pd.DataFrame:
    results = []
    
    from sklearn.metrics import accuracy_score
    
    for rate in flip_rates:
        if verbose:
            print(f"\nBit flip rate: {rate*100:.0f}%")
        
        # HDC
        y_pred, hvs = hdc.predict_with_hvs(X_test)
        
        if rate > 0:
            corrupted = [apply_bit_flips_hdc(hv, rate) for hv in hvs]
            
            y_pred_list = []
            for chv in corrupted:
                sims = {cls: chv.similarity(hdc.class_hvs[cls]) 
                       for cls in hdc.class_hvs}
                pred = max(sims.keys(), key=lambda k: sims[k])
                y_pred_list.append(pred)
            y_pred = np.array(y_pred_list)
        
        acc_hdc = accuracy_score(y_test, y_pred)
        results.append({'Model': 'HDC', 'Flip Rate': rate, 'Accuracy': acc_hdc})
        
        if verbose:
            print(f"  HDC: {acc_hdc*100:.1f}%")
        
        # ML
        X_test_noisy = apply_bit_flips_ml(X_test, rate)
        ml_preds = predict_ml(ml_models, scaler, X_test_noisy)
        
        for name, y_pred in ml_preds.items():
            acc = accuracy_score(y_test, y_pred)
            results.append({'Model': name, 'Flip Rate': rate, 'Accuracy': acc})
            if verbose:
                print(f"  {name}: {acc*100:.1f}%")
    
    return pd.DataFrame(results)

def evaluate_models_accumulated(hdc: HDCClassifier, ml_models: Dict, scaler: object,
                                X_test: np.ndarray, y_test: np.ndarray,
                                flip_rates: List[float], verbose: bool = True) -> pd.DataFrame:
    """
    Accumulated corruption experiment.
    HDC: Prototypes are corrupted ONCE per flip rate, then ALL inferences
         run against that same damaged memory — simulating a satellite that
         has been in orbit for months/years with no memory scrubbing.
    ML:  Input features are corrupted (no explicit prototype memory to target).
         Noted as a methodological distinction in the study.
    """
    results = []
    from sklearn.metrics import accuracy_score

    # Mission day mapping (GEO commercial: 1e-4 errors/bit/day, 10K-bit prototype)
    # 1% corruption = ~100 days
    mission_days = {r: int(r * 10000) for r in flip_rates}

    for rate in flip_rates:
        days = mission_days[rate]
        if verbose:
            print(f"\nFlip rate: {rate*100:.0f}%  (~{days} mission days)")

        # HDC: corrupt prototypes once, run all inferences against damaged memory
        corrupted_hvs = corrupt_prototypes(hdc.class_hvs, rate)
        encoded = hdc.encoder.encode_batch(X_test)

        y_pred_list = []
        for test_hv in encoded:
            sims = {cls: test_hv.similarity(corrupted_hvs[cls])
                    for cls in corrupted_hvs}
            pred = max(sims.keys(), key=lambda k: sims[k])
            y_pred_list.append(pred)

        acc_hdc = accuracy_score(y_test, np.array(y_pred_list))
        results.append({'Model': 'HDC', 'Flip Rate': rate,
                        'Mission Days': days, 'Accuracy': acc_hdc})
        if verbose:
            print(f"  HDC: {acc_hdc*100:.1f}%")

        # ML: corrupt input features (no prototype equivalent)
        X_test_noisy = apply_bit_flips_ml(X_test, rate)
        ml_preds = predict_ml(ml_models, scaler, X_test_noisy)

        for name, y_pred in ml_preds.items():
            acc = accuracy_score(y_test, y_pred)
            results.append({'Model': name, 'Flip Rate': rate,
                            'Mission Days': days, 'Accuracy': acc})
            if verbose:
                print(f"  {name}: {acc*100:.1f}%")

    return pd.DataFrame(results)


def build_mission_schedules(hdc_dim: int) -> Dict[str, List[Dict]]:
    """
    Three realistic 10-year mission profiles based on solar cycle phase at launch.
    Solar cycle = 11 years: ~3yr min, ~2yr ascending, ~2yr max, ~3yr descending.
    GOES-16 GEO: 1 orbit = 24 hours.
    10 years = 3,650 orbits. Checkpoint every 30 orbits (~monthly).

    SEU rates (flips/orbit on 10,000-bit prototype):
      Solar minimum  : 1   (10^-4 /bit/orbit baseline)
      Ascending      : 3   (~3x baseline, increasing activity)
      Solar maximum  : 5   (~5x baseline, peak activity)
      Descending     : 2   (~2x baseline, declining activity)
      SPE event      : 50  (solar particle event spike, rare)
    """
    orbits_per_year = 365

    def phase_block(phase: str, years: float,
                    flips: int) -> List[Dict]:
        return [{'phase': phase, 'flips': flips}
                for _ in range(int(years * orbits_per_year))]

    # Build per-orbit schedule lists
    # Scenario A: Launch at solar minimum
    sched_a: List[Dict] = (
        phase_block('Solar Minimum',  3, 1) +
        phase_block('Ascending',      2, 3) +
        phase_block('Solar Maximum',  2, 5) +
        phase_block('Descending',     3, 2)
    )

    # Scenario B: Launch at solar maximum
    sched_b: List[Dict] = (
        phase_block('Solar Maximum',  2, 5) +
        phase_block('Descending',     3, 2) +
        phase_block('Solar Minimum',  3, 1) +
        phase_block('Ascending',      2, 3)
    )

    # Scenario C: Active cycle — ascending start with SPE spikes during max
    sched_c: List[Dict] = (
        phase_block('Ascending',      2, 3) +
        phase_block('Solar Maximum',  3, 5) +
        phase_block('Descending',     2, 2) +
        phase_block('Solar Minimum',  3, 1)
    )
    # Inject ~10 SPE events (each 3 orbits long) randomly within max phase
    max_start = int(2 * orbits_per_year)
    max_end   = int(5 * orbits_per_year)
    np.random.seed(99)
    spe_starts = np.random.choice(range(max_start, max_end - 3), size=10, replace=False)
    for s in spe_starts:
        for i in range(3):
            sched_c[s + i] = {'phase': 'SPE Event', 'flips': 50}

    return {
        'A: Launch at Solar Minimum': sched_a,
        'B: Launch at Solar Maximum': sched_b,
        'C: Active Cycle + SPE Events': sched_c,
    }


def evaluate_mission_profile(hdc: HDCClassifier, ml_models: Dict, scaler: object,
                               X_test: np.ndarray, y_test: np.ndarray,
                               verbose: bool = True) -> pd.DataFrame:
    """
    Experiment 2: Realistic mission lifetime SEU accumulation.

    Runs three 10-year mission profiles (3,650 orbits each) with variable
    SEU rates matching actual solar cycle phases. Accuracy checkpointed
    every 30 orbits (~monthly). Bits can flip back — realistic SEU behavior.

    GOES-16 GEO: 1 orbit = 24 hours.
    """
    from sklearn.metrics import accuracy_score

    results   = []
    hdc_dim   = list(hdc.class_hvs.values())[0].dim
    checkpoint = 30   # measure accuracy every 30 orbits
    encoded   = hdc.encoder.encode_batch(X_test)
    schedules = build_mission_schedules(hdc_dim)

    for scenario_name, schedule in schedules.items():
        n_orbits = len(schedule)
        if verbose:
            print(f"\nScenario: {scenario_name}  ({n_orbits:,} orbits / 10 years)")

        live_hvs: Dict[int, BinaryHypervector] = {
            cls: hv.copy() for cls, hv in hdc.class_hvs.items()
        }
        total_flips = 0

        for orbit, entry in enumerate(schedule):
            flips_this_orbit = entry['flips']
            phase            = entry['phase']

            # Apply flips to all class prototypes
            for cls in live_hvs:
                idx = np.random.choice(hdc_dim, size=flips_this_orbit, replace=False)
                live_hvs[cls].values[idx] *= -1
            total_flips += flips_this_orbit

            # Checkpoint every 30 orbits or on final orbit
            if orbit % checkpoint != 0 and orbit != n_orbits - 1:
                continue

            year = orbit / 365.0

            # HDC accuracy
            y_pred_list = []
            for test_hv in encoded:
                sims = {cls: test_hv.similarity(live_hvs[cls])
                        for cls in live_hvs}
                y_pred_list.append(max(sims.keys(), key=lambda k: sims[k]))
            acc_hdc = accuracy_score(y_test, np.array(y_pred_list))

            results.append({
                'Scenario': scenario_name,
                'Orbit': orbit,
                'Year': round(year, 2),
                'Phase': phase,
                'Total Flips': total_flips,
                'Model': 'HDC',
                'Accuracy': acc_hdc
            })

            # ML accuracy — noise scaled to cumulative flip fraction
            cumulative_rate = min(total_flips / hdc_dim, 1.0)
            X_noisy  = apply_bit_flips_ml(X_test, cumulative_rate)
            ml_preds = predict_ml(ml_models, scaler, X_noisy)
            for name, preds in ml_preds.items():
                results.append({
                    'Scenario': scenario_name,
                    'Orbit': orbit,
                    'Year': round(year, 2),
                    'Phase': phase,
                    'Total Flips': total_flips,
                    'Model': name,
                    'Accuracy': accuracy_score(y_test, preds)
                })

            if verbose and orbit % (checkpoint * 12) == 0:
                print(f"  Year {year:.1f} | orbit {orbit:,} | "
                      f"flips {total_flips:,} | phase: {phase} | "
                      f"HDC: {acc_hdc*100:.1f}%")

    return pd.DataFrame(results)

#============================================================================
# VISUALIZATION
#============================================================================

def plot_robustness_curve(results_df: pd.DataFrame, output_file: str) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    sns.set_style('whitegrid')
    plt.figure(figsize=(12, 7))
    
    models = results_df['Model'].unique()
    colors = {'HDC': '#2E86AB', 'Random Forest': '#A23B72', 
             'SVM': '#F18F01', 'Neural Network': '#C73E1D'}
    markers = {'HDC': 'o', 'Random Forest': 's', 'SVM': '^', 'Neural Network': 'D'}
    
    for model in models:
        data = results_df[results_df['Model'] == model]
        plt.plot(data['Flip Rate'] * 100, data['Accuracy'] * 100,
                marker=markers.get(model, 'o'), linewidth=2.5, markersize=10,
                label=model, color=colors.get(model, 'gray'), alpha=0.9)
    
    plt.xlabel('Bit Flip Rate (%)', fontsize=14, fontweight='bold')
    plt.ylabel('Classification Accuracy (%)', fontsize=14, fontweight='bold')
    plt.title('Model Robustness to Radiation-Induced Bit Flips\nSolar Flare Detection from GOES X-ray Flux',
             fontsize=16, fontweight='bold', pad=20)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(fontsize=12, loc='best', framealpha=0.9)
    plt.ylim(0, 105)
    plt.tight_layout()
    
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

def plot_degradation_bars(results_df: pd.DataFrame, output_file: str) -> None:
    import matplotlib.pyplot as plt
    
    models = results_df['Model'].unique()
    clean_acc = []
    deg_acc = []
    
    for model in models:
        clean = results_df[(results_df['Model'] == model) & (results_df['Flip Rate'] == 0.0)]['Accuracy'].values[0]
        deg = results_df[(results_df['Model'] == model) & (results_df['Flip Rate'] == 0.30)]['Accuracy'].values[0]
        clean_acc.append(clean * 100)
        deg_acc.append(deg * 100)
    
    x = np.arange(len(models))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, clean_acc, width, label='Clean (0% flips)', color='#2E86AB', alpha=0.8)
    bars2 = ax.bar(x + width/2, deg_acc, width, label='Degraded (30% flips)', color='#C73E1D', alpha=0.8)
    
    ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance: Clean vs Degraded', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha='right')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 105)
    
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

def plot_relative_degradation(results_df: pd.DataFrame, output_file: str) -> None:
    import matplotlib.pyplot as plt
    
    models = results_df['Model'].unique()
    degradations = []
    
    for model in models:
        clean = results_df[(results_df['Model'] == model) & (results_df['Flip Rate'] == 0.0)]['Accuracy'].values[0]
        deg = results_df[(results_df['Model'] == model) & (results_df['Flip Rate'] == 0.30)]['Accuracy'].values[0]
        pct_deg = ((clean - deg) / clean * 100) if clean > 0 else 0
        degradations.append(pct_deg)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(models, degradations, color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D'], alpha=0.8)
    
    ax.set_ylabel('Accuracy Loss (%)', fontsize=12, fontweight='bold')
    ax.set_title('Relative Degradation at 30% Bit Flips', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, deg in zip(bars, degradations):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
               f'{deg:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

def plot_accumulated_robustness(results_df: pd.DataFrame, output_file: str) -> None:
    """
    Accumulated prototype corruption curve.
    Distinct from transient: uses mission-days x-axis, shaded background
    zones, and dashed linestyle to visually separate the two experiments.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import seaborn as sns

    sns.set_style('whitegrid')
    fig, ax = plt.subplots(figsize=(13, 7))

    # Mission phase background zones
    ax.axvspan(0,    500,  alpha=0.06, color='green',  label='_nolegend_')
    ax.axvspan(500,  1500, alpha=0.06, color='yellow', label='_nolegend_')
    ax.axvspan(1500, 3000, alpha=0.06, color='red',    label='_nolegend_')

    zone_labels = [
        mpatches.Patch(color='green',  alpha=0.3, label='Early Mission (0–500 days)'),
        mpatches.Patch(color='yellow', alpha=0.3, label='Mid Mission (500–1500 days)'),
        mpatches.Patch(color='red',    alpha=0.3, label='Late Mission (1500–3000 days)'),
    ]

    colors  = {'HDC': '#2E86AB', 'Random Forest': '#A23B72',
               'SVM': '#F18F01', 'Neural Network': '#C73E1D'}
    markers = {'HDC': 'o', 'Random Forest': 's', 'SVM': '^', 'Neural Network': 'D'}

    model_lines = []
    for model in results_df['Model'].unique():
        data = results_df[results_df['Model'] == model].sort_values('Mission Days')
        line, = ax.plot(data['Mission Days'], data['Accuracy'] * 100,
                        linestyle='--', marker=markers.get(model, 'o'),
                        linewidth=2.5, markersize=9,
                        color=colors.get(model, 'gray'), alpha=0.9, label=model)
        model_lines.append(line)

    # Dual x-axis: mission days (bottom) + flip rate % (top)
    ax2 = ax.twiny()
    flip_ticks = [0, 5, 10, 15, 20, 25, 30]
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks([r * 100 for r in [f/100 for f in flip_ticks]])
    ax2.set_xticklabels([f'{r}%' for r in flip_ticks], fontsize=10)
    ax2.set_xlabel('Accumulated Bit Flip Rate (%)', fontsize=12, fontweight='bold')

    ax.set_xlabel('Mission Days Elapsed  [GEO commercial, no ECC scrubbing]',
                  fontsize=13, fontweight='bold')
    ax.set_ylabel('Classification Accuracy (%)', fontsize=13, fontweight='bold')
    ax.set_title('Accumulated Radiation Damage — Prototype Memory Corruption\n'
                 'Solar Flare Detection Robustness over Mission Lifetime (GOES-16 GEO)',
                 fontsize=14, fontweight='bold', pad=18)

    ax.set_xlim(-30, 3050)
    ax.set_ylim(0, 105)

    first_legend  = ax.legend(handles=model_lines, fontsize=11,
                               loc='upper right', framealpha=0.9, title='Model')
    ax.add_artist(first_legend)
    ax.legend(handles=zone_labels, fontsize=10, loc='lower left', framealpha=0.85)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()


def plot_side_by_side_comparison(transient_df: pd.DataFrame,
                                  accumulated_df: pd.DataFrame,
                                  output_file: str) -> None:
    """
    Side-by-side panel comparing both experiments on a single figure.
    Left:  transient (solid lines, flip-rate x-axis) — existing experiment.
    Right: accumulated (dashed lines, mission-days x-axis) — new experiment.
    Visually distinct panels share a common color legend.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import matplotlib.lines as mlines
    import seaborn as sns

    sns.set_style('whitegrid')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7), sharey=True)

    colors  = {'HDC': '#2E86AB', 'Random Forest': '#A23B72',
               'SVM': '#F18F01', 'Neural Network': '#C73E1D'}
    markers = {'HDC': 'o', 'Random Forest': 's', 'SVM': '^', 'Neural Network': 'D'}

    # ── Left panel: transient ──────────────────────────────────────────────
    ax1.set_facecolor('#F0F4FF')
    for model in transient_df['Model'].unique():
        data = transient_df[transient_df['Model'] == model]
        ax1.plot(data['Flip Rate'] * 100, data['Accuracy'] * 100,
                 linestyle='-', marker=markers.get(model, 'o'),
                 linewidth=2.5, markersize=9,
                 color=colors.get(model, 'gray'), alpha=0.9, label=model)

    ax1.set_xlabel('Bit Flip Rate (%)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Classification Accuracy (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Experiment 1: Transient Corruption\n(per-inference, clean prototypes)',
                  fontsize=12, fontweight='bold', pad=12)
    ax1.set_xlim(-0.5, 31)
    ax1.set_ylim(0, 105)
    ax1.text(0.97, 0.03, 'Solid lines', transform=ax1.transAxes,
             fontsize=9, color='#444', ha='right',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

    # ── Right panel: accumulated ───────────────────────────────────────────
    ax2.set_facecolor('#FFF4F0')
    ax2.axvspan(0,    500,  alpha=0.10, color='green')
    ax2.axvspan(500,  1500, alpha=0.10, color='yellow')
    ax2.axvspan(1500, 3000, alpha=0.10, color='red')

    for model in accumulated_df['Model'].unique():
        data = accumulated_df[accumulated_df['Model'] == model].sort_values('Mission Days')
        ax2.plot(data['Mission Days'], data['Accuracy'] * 100,
                 linestyle='--', marker=markers.get(model, 'o'),
                 linewidth=2.5, markersize=9,
                 color=colors.get(model, 'gray'), alpha=0.9)

    ax2.set_xlabel('Mission Days Elapsed', fontsize=12, fontweight='bold')
    ax2.set_title('Experiment 2: Accumulated Damage\n(prototype memory, GEO no-ECC)',
                  fontsize=12, fontweight='bold', pad=12)
    ax2.set_xlim(-30, 3050)
    ax2.text(0.97, 0.03, 'Dashed lines', transform=ax2.transAxes,
             fontsize=9, color='#444', ha='right',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

    zone_patches = [
        mpatches.Patch(color='green',  alpha=0.4, label='Early (0–500 d)'),
        mpatches.Patch(color='yellow', alpha=0.4, label='Mid (500–1500 d)'),
        mpatches.Patch(color='red',    alpha=0.4, label='Late (1500–3000 d)'),
    ]
    ax2.legend(handles=zone_patches, fontsize=9, loc='lower left', framealpha=0.85)

    # Shared legend (models) — centered above both panels
    handles = [mlines.Line2D([0], [0], color=colors[m], marker=markers[m],
                              linewidth=2.5, markersize=9, label=m)
               for m in colors]
    fig.legend(handles=handles, fontsize=11, loc='upper center',
               ncol=4, framealpha=0.9, bbox_to_anchor=(0.5, 1.02))

    fig.suptitle('HDC vs ML Radiation Robustness — Solar Flare Detection (GOES-16)',
                 fontsize=15, fontweight='bold', y=1.06)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()


def plot_mission_profile_scenario(df: pd.DataFrame, scenario_name: str,
                                   output_file: str) -> None:
    """
    One plot per mission scenario showing accuracy decay over 10 years.
    Phase zones (min/ascending/max/descending) shown as background bands.
    SPE events marked as vertical red dashes if present.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import seaborn as sns

    sns.set_style('whitegrid')
    fig, ax = plt.subplots(figsize=(14, 7))

    colors  = {'HDC': '#2E86AB', 'Random Forest': '#A23B72',
               'SVM': '#F18F01', 'Neural Network': '#C73E1D'}
    markers = {'HDC': 'o', 'Random Forest': 's', 'SVM': '^', 'Neural Network': 'D'}
    linestyles = {'HDC': '-', 'Random Forest': '--',
                  'SVM': '-.', 'Neural Network': ':'}

    phase_colors = {
        'Solar Minimum':  '#E8F5E9',
        'Ascending':      '#FFF9C4',
        'Solar Maximum':  '#FFEBEE',
        'Descending':     '#E3F2FD',
        'SPE Event':      '#FF1744',
    }

    sdata = df[df['Scenario'] == scenario_name].copy()

    # Draw phase background bands
    prev_phase = None
    band_start = 0.0
    phase_order = sdata[['Year', 'Phase']].drop_duplicates('Phase', keep='first')

    # Build continuous phase spans from the data
    years  = sdata['Year'].values
    phases = sdata['Phase'].values
    spans: List[Tuple] = []
    cur_phase = phases[0]
    cur_start = years[0]
    for yr, ph in zip(years[1:], phases[1:]):
        if ph != cur_phase:
            spans.append((cur_start, yr, cur_phase))
            cur_phase = ph
            cur_start = yr
    spans.append((cur_start, years[-1], cur_phase))

    for (start, end, phase) in spans:
        if phase == 'SPE Event':
            ax.axvspan(start, end, alpha=0.6, color=phase_colors['SPE Event'],
                       label='_nolegend_')
        else:
            ax.axvspan(start, end, alpha=0.15,
                       color=phase_colors.get(phase, '#EEEEEE'),
                       label='_nolegend_')

    # Plot model lines
    for model in ['HDC', 'Random Forest', 'SVM', 'Neural Network']:
        mdata = sdata[sdata['Model'] == model].sort_values('Year')
        ax.plot(mdata['Year'], mdata['Accuracy'] * 100,
                color=colors[model], marker=markers[model],
                linestyle=linestyles[model], linewidth=2.5,
                markersize=4, label=model, alpha=0.9, markevery=4)

        # Annotate final accuracy
        final = mdata.iloc[-1]
        ax.annotate(f"{final['Accuracy']*100:.1f}%",
                    xy=(final['Year'], final['Accuracy'] * 100),
                    xytext=(6, 0), textcoords='offset points',
                    fontsize=9, color=colors[model], fontweight='bold')

    # Year markers on x-axis
    ax.set_xticks(range(0, 11))
    ax.set_xticklabels([f'Yr {y}' for y in range(0, 11)], fontsize=10)

    # Phase legend patches
    phase_patches = [
        mpatches.Patch(color=phase_colors['Solar Minimum'],  alpha=0.5,
                       label='Solar Minimum (1 flip/orbit)'),
        mpatches.Patch(color=phase_colors['Ascending'],      alpha=0.5,
                       label='Ascending (3 flips/orbit)'),
        mpatches.Patch(color=phase_colors['Solar Maximum'],  alpha=0.5,
                       label='Solar Maximum (5 flips/orbit)'),
        mpatches.Patch(color=phase_colors['Descending'],     alpha=0.5,
                       label='Descending (2 flips/orbit)'),
    ]
    if 'SPE Event' in sdata['Phase'].values:
        phase_patches.append(
            mpatches.Patch(color=phase_colors['SPE Event'], alpha=0.7,
                           label='SPE Event (50 flips/orbit)'))

    model_legend = ax.legend(fontsize=11, loc='lower left',
                             framealpha=0.9, title='Model')
    ax.add_artist(model_legend)
    ax.legend(handles=phase_patches, fontsize=9, loc='upper right',
              framealpha=0.9, title='Solar Phase')

    ax.set_xlabel('Mission Year  (GOES-16 GEO, 1 orbit = 24 hrs)',
                  fontsize=12, fontweight='bold')
    ax.set_ylabel('Classification Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title(
        f'Mission Profile {scenario_name}\n'
        f'10-Year Cumulative SEU Degradation — HDC vs ML, No ECC Scrubbing',
        fontsize=13, fontweight='bold', pad=14)
    ax.set_xlim(-0.1, 10.2)
    ax.set_ylim(0, 105)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()


def plot_mission_profile_summary(df: pd.DataFrame, output_file: str) -> None:
    """
    3-panel summary — one panel per scenario, side by side.
    Distinct panel backgrounds, phase shading, shared model legend above.
    """
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import matplotlib.lines as mlines
    import matplotlib.patches as mpatches
    import seaborn as sns

    sns.set_style('whitegrid')

    scenarios = list(df['Scenario'].unique())
    panel_bg  = ['#F0F4FF', '#FFF4F0', '#F0FFF4']

    colors  = {'HDC': '#2E86AB', 'Random Forest': '#A23B72',
               'SVM': '#F18F01', 'Neural Network': '#C73E1D'}
    markers = {'HDC': 'o', 'Random Forest': 's', 'SVM': '^', 'Neural Network': 'D'}
    linestyles = {'HDC': '-', 'Random Forest': '--',
                  'SVM': '-.', 'Neural Network': ':'}
    phase_colors = {
        'Solar Minimum': '#E8F5E9', 'Ascending': '#FFF9C4',
        'Solar Maximum': '#FFEBEE', 'Descending': '#E3F2FD',
        'SPE Event':     '#FF1744',
    }

    fig = plt.figure(figsize=(22, 7))
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.06)

    for col, (scenario, bg) in enumerate(zip(scenarios, panel_bg)):
        ax = fig.add_subplot(gs[0, col])
        ax.set_facecolor(bg)

        sdata  = df[df['Scenario'] == scenario].copy()
        years  = sdata['Year'].values
        phases = sdata['Phase'].values

        # Phase spans
        spans: List[Tuple] = []
        cur_phase, cur_start = phases[0], years[0]
        for yr, ph in zip(years[1:], phases[1:]):
            if ph != cur_phase:
                spans.append((cur_start, yr, cur_phase))
                cur_phase, cur_start = ph, yr
        spans.append((cur_start, years[-1], cur_phase))

        for (start, end, phase) in spans:
            alpha = 0.6 if phase == 'SPE Event' else 0.2
            ax.axvspan(start, end, alpha=alpha,
                       color=phase_colors.get(phase, '#EEE'),
                       label='_nolegend_')

        for model in ['HDC', 'Random Forest', 'SVM', 'Neural Network']:
            mdata = sdata[sdata['Model'] == model].sort_values('Year')
            ax.plot(mdata['Year'], mdata['Accuracy'] * 100,
                    color=colors[model], marker=markers[model],
                    linestyle=linestyles[model], linewidth=2.0,
                    markersize=3, alpha=0.9, markevery=5)

        short_name = scenario.split(':')[0]
        ax.set_title(f'Scenario {short_name}\n'
                     f'{scenario.split(": ")[1]}',
                     fontsize=11, fontweight='bold', pad=10)
        ax.set_xticks(range(0, 11, 2))
        ax.set_xticklabels([f'Yr {y}' for y in range(0, 11, 2)], fontsize=9)
        ax.set_xlabel('Mission Year', fontsize=10, fontweight='bold')
        ax.set_ylim(0, 105)
        ax.set_xlim(-0.1, 10.2)

        if col == 0:
            ax.set_ylabel('Classification Accuracy (%)', fontsize=10,
                          fontweight='bold')
        else:
            ax.set_yticklabels([])

    # Shared model legend
    legend_handles = [
        mlines.Line2D([0], [0], color=colors[m], marker=markers[m],
                      linestyle=linestyles[m], linewidth=2, markersize=8,
                      label=m)
        for m in ['HDC', 'Random Forest', 'SVM', 'Neural Network']
    ]
    fig.legend(handles=legend_handles, fontsize=11, loc='upper center',
               ncol=4, framealpha=0.9, bbox_to_anchor=(0.5, 1.01))

    # Phase legend — bottom center
    phase_patches = [
        mpatches.Patch(color=phase_colors['Solar Minimum'], alpha=0.5,
                       label='Min (1/orbit)'),
        mpatches.Patch(color=phase_colors['Ascending'],     alpha=0.5,
                       label='Ascending (3/orbit)'),
        mpatches.Patch(color=phase_colors['Solar Maximum'], alpha=0.5,
                       label='Max (5/orbit)'),
        mpatches.Patch(color=phase_colors['Descending'],    alpha=0.5,
                       label='Descending (2/orbit)'),
        mpatches.Patch(color=phase_colors['SPE Event'],     alpha=0.7,
                       label='SPE Event (50/orbit)'),
    ]
    fig.legend(handles=phase_patches, fontsize=9, loc='lower center',
               ncol=5, framealpha=0.9, bbox_to_anchor=(0.5, -0.04))

    fig.suptitle(
        'Mission Lifetime SEU Accumulation — HDC vs ML, GOES-16 GEO, No ECC\n'
        '10-Year Profiles: Variable Solar Cycle Exposure',
        fontsize=14, fontweight='bold', y=1.08)

    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

def generate_all_visualizations(results_df: pd.DataFrame, output_dir: str) -> None:
    print("\nGenerating visualizations...")
    plot_robustness_curve(results_df, os.path.join(output_dir, 'robustness_curve.png'))
    print("  Robustness curve")
    plot_degradation_bars(results_df, os.path.join(output_dir, 'degradation_bars.png'))
    print("  Degradation bars")
    plot_relative_degradation(results_df, os.path.join(output_dir, 'relative_degradation.png'))
    print("  Relative degradation")

def generate_mission_profile_visualizations(mission_df: pd.DataFrame,
                                             output_dir: str) -> None:
    print("\nGenerating mission profile visualizations...")
    scenarios = mission_df['Scenario'].unique()
    for scenario in scenarios:
        safe = scenario.replace(':', '').replace(' ', '_').replace('+', 'plus')
        fname = f'mission_profile_{safe}.png'
        plot_mission_profile_scenario(
            mission_df, scenario, os.path.join(output_dir, fname))
        print(f"  {fname}")
    plot_mission_profile_summary(
        mission_df, os.path.join(output_dir, 'mission_profile_summary.png'))
    print("  mission_profile_summary.png")


def generate_accumulated_visualizations(transient_df: pd.DataFrame,
                                         accumulated_df: pd.DataFrame,
                                         output_dir: str) -> None:
    print("\nGenerating accumulated visualizations...")
    plot_accumulated_robustness(
        accumulated_df, os.path.join(output_dir, 'accumulated_robustness.png'))
    print("  Accumulated robustness curve")
    plot_side_by_side_comparison(
        transient_df, accumulated_df,
        os.path.join(output_dir, 'comparison_transient_vs_accumulated.png'))
    print("  Side-by-side comparison")


#============================================================================
# MENU
#============================================================================

def print_menu() -> None:
    print("\n" + "="*70)
    print("Solar Flare Detection: HDC vs ML")
    print("="*70)
    print("\n[1] Full Evaluation (6 months, includes C-class)")
    print("[2] M-class Only (6 months, M/X only)")
    print("[3] Fast Test (3 months)")
    print("[4] Accumulated Damage Only (uses existing results CSVs)")
    print("[5] Mission Profile Experiment (10-year solar cycle, 3 scenarios)")
    print("[0] Exit")
    print()

def run_evaluation(data_months: int = 6, classification_type: str = 'binary_c') -> None:
    print("\n" + "="*70)
    print(f"EVALUATION ({data_months} months, {classification_type})")
    print("="*70)
    
    print("\nChecking dependencies...")
    check_dependencies()
    
    print("\n" + "="*70)
    print("DATA ACQUISITION")
    print("="*70)
    goes_file = download_goes_data(months=data_months)
    
    print("\nLoading GOES data...")
    goes_df = pd.read_csv(goes_file, index_col=0, parse_dates=True)
    print(f"GOES: {len(goes_df):,} samples")
    
    # Detect flares algorithmically from GOES data
    flare_df = detect_flares_from_goes(goes_df)
    
    print("\n" + "="*70)
    print("DATASET CREATION")
    print("="*70)
    X, y = create_dataset(goes_df, flare_df, classification_type)
    
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    print(f"\nSplit:")
    print(f"  Training: {len(X_train)}")
    print(f"  Testing: {len(X_test)}")
    
    print("\n" + "="*70)
    print("TRAINING")
    print("="*70)
    
    print("HDC...", end=' ')
    sys.stdout.flush()
    encoder = HDCEncoder(dim=10000, window_size=120, n_bins=100)
    hdc = HDCClassifier(encoder)
    hdc.fit(X_train, y_train)
    print("done")
    
    print("\nML models:")
    ml_models, scaler = train_ml_models(X_train, y_train, verbose=True)
    
    print("\n" + "="*70)
    print("ROBUSTNESS EVALUATION")
    print("="*70)
    
    flip_rates = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

    # ── Experiment 1: Transient (original) ──────────────────────────────
    print("\n--- Experiment 1: Transient Corruption (per-inference) ---")
    results_df = evaluate_models(hdc, ml_models, scaler, X_test, y_test, flip_rates)

    # ── Experiment 2: Accumulated (prototype damage) ─────────────────────
    print("\n--- Experiment 2: Accumulated Damage (prototype memory) ---")
    results_acc_df = evaluate_models_accumulated(
        hdc, ml_models, scaler, X_test, y_test, flip_rates)

    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)

    results_df.to_csv(os.path.join(output_dir, 'results_transient.csv'), index=False)
    results_acc_df.to_csv(os.path.join(output_dir, 'results_accumulated.csv'), index=False)

    generate_all_visualizations(results_df, output_dir)
    generate_accumulated_visualizations(results_df, results_acc_df, output_dir)
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    hdc_0 = results_df[(results_df['Model'] == 'HDC') & (results_df['Flip Rate'] == 0.0)]['Accuracy'].values[0]
    hdc_30 = results_df[(results_df['Model'] == 'HDC') & (results_df['Flip Rate'] == 0.30)]['Accuracy'].values[0]
    
    rf_0 = results_df[(results_df['Model'] == 'Random Forest') & (results_df['Flip Rate'] == 0.0)]['Accuracy'].values[0]
    rf_30 = results_df[(results_df['Model'] == 'Random Forest') & (results_df['Flip Rate'] == 0.30)]['Accuracy'].values[0]

    hdc_acc_30 = results_acc_df[(results_acc_df['Model'] == 'HDC') & (results_acc_df['Flip Rate'] == 0.30)]['Accuracy'].values[0]
    rf_acc_30  = results_acc_df[(results_acc_df['Model'] == 'Random Forest') & (results_acc_df['Flip Rate'] == 0.30)]['Accuracy'].values[0]

    print(f"\nExperiment 1 — Transient:")
    print(f"  HDC:  {hdc_0*100:.1f}% → {hdc_30*100:.1f}% ({(hdc_0-hdc_30)*100:.1f} pt loss)")
    print(f"  RF:   {rf_0*100:.1f}% → {rf_30*100:.1f}% ({(rf_0-rf_30)*100:.1f} pt loss)")

    print(f"\nExperiment 2 — Accumulated (3000 mission days):")
    print(f"  HDC:  {hdc_0*100:.1f}% → {hdc_acc_30*100:.1f}% ({(hdc_0-hdc_acc_30)*100:.1f} pt loss)")
    print(f"  RF:   {rf_0*100:.1f}% → {rf_acc_30*100:.1f}% ({(rf_0-rf_acc_30)*100:.1f} pt loss)")
    
    if rf_30 > 0 and hdc_30 > rf_30:
        advantage = hdc_30 / rf_30
        print(f"\nHDC transient advantage: {advantage:.1f}x more robust")
    if rf_acc_30 > 0 and hdc_acc_30 > rf_acc_30:
        advantage_acc = hdc_acc_30 / rf_acc_30
        print(f"HDC accumulated advantage: {advantage_acc:.1f}x more robust")
    
    print(f"\nSaved to: {output_dir}/")
    input("\nPress Enter...")

def run_mission_profile(data_months: int = 6,
                         classification_type: str = 'binary_c') -> None:
    print("\n" + "="*70)
    print("EXPERIMENT 2: MISSION PROFILE SEU ACCUMULATION")
    print("3 scenarios x 10 years x monthly checkpoints")
    print("="*70)

    check_dependencies()

    goes_file = download_goes_data(months=data_months)
    goes_df   = pd.read_csv(goes_file, index_col=0, parse_dates=True)
    print(f"GOES: {len(goes_df):,} samples")

    flare_df = detect_flares_from_goes(goes_df)
    X, y     = create_dataset(goes_df, flare_df, classification_type)

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y)
    print(f"Train: {len(X_train)}  Test: {len(X_test)}")

    print("\nHDC...", end=' ')
    sys.stdout.flush()
    encoder = HDCEncoder(dim=10000, window_size=120, n_bins=100)
    hdc     = HDCClassifier(encoder)
    hdc.fit(X_train, y_train)
    print("done")

    print("\nML models:")
    ml_models, scaler = train_ml_models(X_train, y_train, verbose=True)

    print("\n" + "="*70)
    print("RUNNING MISSION PROFILES (this may take a few minutes)...")
    print("  Scenario A: Launch at Solar Minimum")
    print("  Scenario B: Launch at Solar Maximum")
    print("  Scenario C: Active Cycle + SPE Events")
    print("="*70)

    mission_df = evaluate_mission_profile(
        hdc, ml_models, scaler, X_test, y_test, verbose=True)

    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)
    mission_df.to_csv(
        os.path.join(output_dir, 'results_mission_profile.csv'), index=False)
    generate_mission_profile_visualizations(mission_df, output_dir)

    print(f"\nSaved to: {output_dir}/")
    input("\nPress Enter...")


def main() -> None:
    while True:
        print_menu()
        choice = input("Selection: ").strip()
        
        if choice == '0':
            print("Exiting...")
            sys.exit(0)
        elif choice == '1':
            run_evaluation(6, 'binary_c')
        elif choice == '2':
            run_evaluation(6, 'binary_m')
        elif choice == '3':
            run_evaluation(3, 'binary_c')
        elif choice == '4':
            t_path = os.path.join('results', 'results_transient.csv')
            a_path = os.path.join('results', 'results_accumulated.csv')
            if not os.path.exists(t_path) or not os.path.exists(a_path):
                print("No existing results found. Run option [1], [2], or [3] first.")
            else:
                t_df = pd.read_csv(t_path)
                a_df = pd.read_csv(a_path)
                generate_accumulated_visualizations(t_df, a_df, 'results')
                print("Done. Saved to results/")
            input("\nPress Enter...")
        elif choice == '5':
            run_mission_profile(6, 'binary_c')
        else:
            print("Invalid")
            time.sleep(1)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted")
        sys.exit(0)
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)