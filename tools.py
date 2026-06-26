# tools.py  --  XRD Analysis Tools (Optimized)
# v3 changes:
#   - NameError fix: hardcoded REFERENCE_DATABASE defined first, loader called after
#   - tool_phase_match: two-stage OPXRD search (22k real patterns) + CIF fallback
#   - OPXRDMatcher integrated at module level (lazy-loaded on first use)
#   - Intensity list passed through from detect_peaks for better OPXRD scoring

import numpy as np
import pandas as pd
import json
import os
from pathlib import Path
from scipy.signal import find_peaks, savgol_filter
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit
from langchain.tools import tool

# ── Module-level cache so each tool doesn't re-read the file ──
_XRD_CACHE: dict = {}   # { filepath: (two_theta, intensity_bg, intensity_raw) }

# ── Lazy OPXRD matcher (initialized on first tool_phase_match call) ───
_OPXRD_MATCHER = None
_OPXRD_INDEX   = "opxrd_index.json"

def _get_matcher():
    global _OPXRD_MATCHER
    if _OPXRD_MATCHER is not None:
        return _OPXRD_MATCHER
    if os.path.exists(_OPXRD_INDEX):
        try:
            from opxrd_matcher import OPXRDMatcher
            _OPXRD_MATCHER = OPXRDMatcher(_OPXRD_INDEX)
            return _OPXRD_MATCHER
        except Exception as e:
            print(f"[WARN] OPXRDMatcher init failed: {e} -- falling back to reference_db.json")
    return None


# ─────────────────────────────────────────────────────────────
#  SHARED LOADER  (handles CSV / TSV / JSON / .opxrd)
# ─────────────────────────────────────────────────────────────
def _load_xrd(filepath: str):
    """
    Load XRD data from:
      - CSV / TSV (any delimiter, with or without header)
      - JSON  -- supports multiple layouts (see below)
      - .opxrd -- OriginPro JSON export

    Returns:
        two_theta (np.ndarray), intensity_bg (np.ndarray), intensity_raw (np.ndarray)
    """
    if filepath in _XRD_CACHE:
        return _XRD_CACHE[filepath]

    filepath = str(Path(filepath).resolve())
    ext = Path(filepath).suffix.lower()

    # ── JSON / .opxrd branch ─────────────────────────────────
    if ext in ('.json', '.opxrd'):
        with open(filepath, 'r', encoding='utf-8') as f:
            raw = json.load(f)

        two_theta, intensity_raw = _parse_json_xrd(raw)

    # ── Text / CSV / TSV branch ──────────────────────────────
    else:
        two_theta, intensity_raw = _parse_text_xrd(filepath)

    # ── Background subtraction (iterative polynomial) ────────
    intensity_bg = _subtract_background(two_theta, intensity_raw)

    result = (two_theta, intensity_bg, intensity_raw)
    _XRD_CACHE[filepath] = result
    return result


def _parse_json_xrd(raw):
    """
    Handle multiple real-world JSON layouts from OriginPro / lab software.

    Supported layouts
    ─────────────────
    Layout A -- parallel arrays (most common OriginPro export)
        { "two_theta": [...], "intensity": [...] }
        { "angle":     [...], "counts":    [...] }
        { "x": [...], "y": [...] }

    Layout B -- array of row objects
        [ {"two_theta": 20.0, "intensity": 100}, ... ]
        [ {"angle": 20.0, "counts": 100}, ... ]

    Layout C -- nested under a key
        { "data": { "two_theta": [...], "intensity": [...] } }
        { "XRD":  [ {"angle": ..., "counts": ...}, ... ]   }

    Layout D -- OriginPro .opxrd style
        { "Sheets": [ { "Columns": [ {"Name":"A","Data":[...]}, ... ] } ] }
    """
    ANGLE_KEYS = {'two_theta', 'twotheta', '2theta', 'angle', '2Theta', 'x', 'X', 'two_theta_values'}
    INTENSITY_KEYS = {'intensity', 'counts', 'count', 'y', 'Y', 'I', 'signal', 'intensities'}

    def _try_parallel(obj):
        keys = {k.lower(): k for k in obj.keys()}
        ak = next((keys[k] for k in keys if k in {a.lower() for a in ANGLE_KEYS}), None)
        ik = next((keys[k] for k in keys if k in {i.lower() for i in INTENSITY_KEYS}), None)
        if ak and ik:
            return np.array(obj[ak], dtype=float), np.array(obj[ik], dtype=float)
        return None

    def _try_row_objects(lst):
        if not isinstance(lst, list) or not isinstance(lst[0], dict):
            return None
        keys = {k.lower(): k for k in lst[0].keys()}
        ak = next((keys[k] for k in keys if k in {a.lower() for a in ANGLE_KEYS}), None)
        ik = next((keys[k] for k in keys if k in {i.lower() for i in INTENSITY_KEYS}), None)
        if ak and ik:
            two_theta = np.array([r[ak] for r in lst], dtype=float)
            intensity = np.array([r[ik] for r in lst], dtype=float)
            return two_theta, intensity
        return None

    # Layout D -- OriginPro Sheets/Columns
    if isinstance(raw, dict) and 'Sheets' in raw:
        sheet = raw['Sheets'][0]
        cols = sheet.get('Columns', sheet.get('columns', []))
        if len(cols) >= 2:
            return np.array(cols[0]['Data'], dtype=float), np.array(cols[1]['Data'], dtype=float)

    # Layout A -- top-level parallel arrays
    if isinstance(raw, dict):
        result = _try_parallel(raw)
        if result:
            return result

    # Layout C -- nested dict
    if isinstance(raw, dict):
        for val in raw.values():
            if isinstance(val, dict):
                result = _try_parallel(val)
                if result:
                    return result
            if isinstance(val, list) and len(val) > 0:
                result = _try_row_objects(val)
                if result:
                    return result

    # Layout B -- top-level list of row objects
    if isinstance(raw, list):
        result = _try_row_objects(raw)
        if result:
            return result
        # Plain 2-column array: [[angle, intensity], ...]
        if isinstance(raw[0], (list, tuple)) and len(raw[0]) == 2:
            arr = np.array(raw, dtype=float)
            return arr[:, 0], arr[:, 1]

    raise ValueError(
        "Could not parse JSON structure. Expected keys like "
        "'two_theta'/'angle'/'x' and 'intensity'/'counts'/'y'. "
        f"Got top-level keys: {list(raw.keys()) if isinstance(raw, dict) else type(raw)}"
    )


def _parse_text_xrd(filepath: str):
    """Load CSV/TSV -- tries comma, tab, whitespace."""
    for sep in [',', '\t', r'\s+']:
        try:
            df = pd.read_csv(
                filepath, sep=sep, comment='#',
                header=None, engine='python'
            )
            df = df.iloc[:, :2].apply(pd.to_numeric, errors='coerce').dropna()
            if len(df) > 10:
                return df.iloc[:, 0].values, df.iloc[:, 1].values
        except Exception:
            continue
    raise ValueError(f"Could not parse text file: {filepath}")


def _subtract_background(two_theta, intensity_raw):
    """
    Background subtraction -- SNIP algorithm (Statistics-sensitive Non-linear
    Iterative Peak-clipping). Vectorized with numpy for speed.
    """
    intensity = np.clip(intensity_raw, 0, None).astype(float)

    # Variance-stabilizing transform
    working = np.log(np.log(np.sqrt(intensity + 1) + 1) + 1)

    # Vectorized SNIP: use shifted arrays instead of Python inner loop
    for width in range(1, 25):
        avg = (np.roll(working, width) + np.roll(working, -width)) / 2
        # Fix edge effects from np.roll wrapping
        avg[:width]  = working[:width]
        avg[-width:] = working[-width:]
        working = np.minimum(working, avg)

    # Inverse transform
    background = (np.exp(np.exp(working) - 1) - 1) ** 2 - 1
    background = np.clip(background, 0, None)

    return np.clip(intensity - background, 0, None)


# ─────────────────────────────────────────────────────────────
#  TOOL 1: Peak Detection
# ─────────────────────────────────────────────────────────────
@tool
def tool_detect_peaks(filepath: str) -> str:
    """
    Load XRD data (CSV, TSV, JSON, or .opxrd) and detect diffraction peaks.
    Input:  filepath -- path to XRD data file
    Output: detected peak positions (2theta) and intensities
    """
    try:
        two_theta, intensity_bg, intensity_raw = _load_xrd(filepath)
    except Exception as e:
        return f"[ERROR] Could not load file: {e}"

    # Savitzky-Golay smoothing -- preserves peak shape better than Gaussian
    try:
        smoothed = savgol_filter(intensity_bg, window_length=11, polyorder=3)
    except Exception:
        smoothed = gaussian_filter1d(intensity_bg, sigma=3)

    smoothed = np.clip(smoothed, 0, None)

    prominence_threshold = max(smoothed) * 0.06   # 6% of max -- catches weak peaks
    peaks, props = find_peaks(
        smoothed,
        prominence=prominence_threshold,
        distance=15,
        width=3
    )

    if len(peaks) == 0:
        return "[RESULT] No peaks detected -- check file format or lower prominence threshold."

    result = f"[RESULT] Detected {len(peaks)} XRD peaks:\n"
    for i, idx in enumerate(peaks):
        result += f"  Peak {i+1}: 2θ = {two_theta[idx]:.3f}°  |  Intensity = {intensity_raw[idx]:.1f} counts\n"

    # Also export comma-separated list for phase_match tool
    positions = ','.join(f"{two_theta[idx]:.3f}" for idx in peaks)
    result += f"\nPeak positions (for phase matching): {positions}"
    return result


# ─────────────────────────────────────────────────────────────
#  TOOL 2: Scherrer Analysis  (Pseudo-Voigt + instrumental correction)
# ─────────────────────────────────────────────────────────────
def _pseudo_voigt(x, amp, center, sigma, eta, offset):
    """
    Pseudo-Voigt profile: linear mix of Gaussian and Lorentzian.
    eta = 0 → pure Gaussian, eta = 1 → pure Lorentzian
    Real XRD peaks sit between these two -- PV is more accurate than pure Gaussian.
    """
    gaussian = np.exp(-0.5 * ((x - center) / sigma) ** 2)
    lorentzian = 1.0 / (1.0 + ((x - center) / sigma) ** 2)
    return amp * (eta * lorentzian + (1 - eta) * gaussian) + offset


# Instrumental broadening from LaB6 standard -- typical lab diffractometer
# If you have a real LaB6 measurement, replace this value
INSTRUMENTAL_FWHM_DEG = 0.05   # degrees (reasonable estimate for most lab XRDs)

@tool
def tool_scherrer(filepath: str) -> str:
    """
    Crystallite size via Scherrer equation.
    Uses Pseudo-Voigt curve fitting for FWHM -- falls back to point-counting.
    Applies instrumental broadening correction (LaB6 estimate: 0.05°).
    Input:  filepath -- path to XRD data file
    Output: crystallite size per peak + average
    """
    try:
        two_theta, intensity_bg, _ = _load_xrd(filepath)
    except Exception as e:
        return f"[ERROR] Could not load file: {e}"

    try:
        smoothed = savgol_filter(intensity_bg, window_length=11, polyorder=3)
    except Exception:
        smoothed = gaussian_filter1d(intensity_bg, sigma=3)

    smoothed = np.clip(smoothed, 0, None)
    prominence_threshold = max(smoothed) * 0.06
    peaks, _ = find_peaks(smoothed, prominence=prominence_threshold, distance=15, width=3)

    if len(peaks) == 0:
        return "[RESULT] No peaks found for Scherrer analysis."

    K   = 0.9
    lam = 0.15406   # Cu Kα in nm
    step = two_theta[1] - two_theta[0]

    sizes  = []
    result = "Scherrer Analysis (Pseudo-Voigt fit, instrumental correction applied):\n"
    result += f"  Instrumental broadening (β_inst): {INSTRUMENTAL_FWHM_DEG}° (LaB6 estimate)\n\n"

    for idx in peaks:
        pos = two_theta[idx]
        window = min(150, int(3.0 / step))
        lo = max(0, idx - window)
        hi = min(len(two_theta), idx + window)
        x_win = two_theta[lo:hi]
        y_win = smoothed[lo:hi]

        method = "Pseudo-Voigt fit"
        fwhm   = None

        # ── Pseudo-Voigt fit ─────────────────────────────────
        try:
            p0 = [smoothed[idx], pos, 0.15, 0.5, np.percentile(y_win, 5)]
            bounds = (
                [0,    pos - 1.5, 0.01, 0.0, 0],
                [np.inf, pos + 1.5, 3.0,  1.0, np.inf]
            )
            popt, pcov = curve_fit(
                _pseudo_voigt, x_win, y_win,
                p0=p0, bounds=bounds, maxfev=8000
            )
            _, _, sigma, eta, _ = popt
            # FWHM differs between Gaussian and Lorentzian components
            # For PV: approximate FWHM = 2σ√(2ln2) * correction
            fwhm_g = 2.3548 * abs(sigma)
            fwhm_l = 2.0    * abs(sigma)
            fwhm   = eta * fwhm_l + (1 - eta) * fwhm_g

            # Check fit quality (parameter covariance)
            perr = np.sqrt(np.diag(pcov))
            if perr[1] > 1.0:   # center uncertainty > 1° → bad fit
                raise RuntimeError("Fit quality poor")

        except Exception:
            # ── Fallback: point-counting FWHM ───────────────
            half_max = smoothed[idx] / 2.0
            l, r = idx, idx
            while l > 0               and smoothed[l] > half_max: l -= 1
            while r < len(smoothed)-1 and smoothed[r] > half_max: r += 1
            fwhm   = two_theta[r] - two_theta[l]
            method = "fallback (point-counting)"

        # ── Instrumental broadening correction (quadrature) ──
        beta_inst = INSTRUMENTAL_FWHM_DEG
        fwhm_corr = np.sqrt(max(fwhm**2 - beta_inst**2, (fwhm * 0.5)**2))

        beta  = np.radians(fwhm_corr)
        theta = np.radians(pos / 2.0)
        D     = (K * lam) / (beta * np.cos(theta))

        sizes.append(D)
        result += (
            f"  2θ = {pos:.3f}°\n"
            f"    Raw FWHM      : {fwhm:.4f}°\n"
            f"    Corrected FWHM: {fwhm_corr:.4f}°\n"
            f"    Crystallite D : {D:.2f} nm   [{method}]\n\n"
        )

    if sizes:
        result += f"Average crystallite size: {np.mean(sizes):.2f} nm\n"
        result += f"Std deviation           : {np.std(sizes):.2f} nm\n"
        if INSTRUMENTAL_FWHM_DEG == 0.05:
            result += "Note: Using estimated instrumental broadening (0.05°). For higher accuracy, measure a LaB6 standard.\n"

    return result


# ─────────────────────────────────────────────────────────────
#  TOOL 3: Phase Matching  (intensity-weighted, 30% threshold)
# ─────────────────────────────────────────────────────────────
REFERENCE_DATABASE = {
    "α-Al₂O₃ (Corundum)": {
        "peaks":     [25.58, 35.15, 37.78, 43.35, 52.55, 57.49, 61.30, 66.52, 68.21],
        "intensity": [  100,    90,    45,    65,    30,    45,    55,    35,    40],
        "space_group": "R3̄c", "a": 0.4758, "c": 1.2991, "reference": "JCPDS 46-1212"
    },
    "γ-Al₂O₃": {
        "peaks":     [19.4, 31.9, 37.3, 39.5, 45.6, 60.7, 67.1],
        "intensity": [ 20,   40,  100,   30,   70,   50,   30],
        "space_group": "Fd3̄m", "a": 0.7911, "c": None, "reference": "JCPDS 10-0425"
    },
    "Al (FCC)": {
        "peaks":     [38.47, 44.74, 65.13, 78.23, 82.44],
        "intensity": [  100,    47,    22,    24,     7],
        "space_group": "Fm3̄m", "a": 0.4049, "c": None, "reference": "JCPDS 04-0787"
    },
    "Al(OH)₃ (Gibbsite)": {
        "peaks":     [18.28, 20.38, 27.89, 36.55, 40.50],
        "intensity": [  100,    60,    80,    30,    35],
        "space_group": "P1", "a": 0.8684, "c": 0.5078, "reference": "JCPDS 33-0018"
    },
    "AlOOH (Boehmite)": {
        "peaks":     [14.5, 28.2, 38.4, 48.8, 55.1, 64.7],
        "intensity": [  80,  100,   60,   40,   30,   25],
        "space_group": "Cmcm", "a": 0.2868, "c": 1.2214, "reference": "JCPDS 21-1307"
    },
    "α-Mg (HCP)": {
        "peaks":     [32.0, 34.0, 36.0, 47.0, 57.4, 63.2, 67.0, 70.0],
        "intensity": [  65,  100,   50,   35,   30,   20,   25,   30],
        "space_group": "P6₃/mmc", "a": 0.3209, "c": 0.5211, "reference": "JCPDS 35-0821"
    },
    "MgO (Periclase)": {
        "peaks":     [36.9, 42.9, 62.3, 74.7, 78.6],
        "intensity": [  10,  100,   50,   10,   12],
        "space_group": "Fm3̄m", "a": 0.4211, "c": None, "reference": "JCPDS 79-0612"
    },
    "Mg(OH)₂ (Brucite)": {
        "peaks":     [18.6, 32.8, 37.9, 50.8, 58.6, 62.0, 68.3],
        "intensity": [  100,  15,   35,   10,   25,   15,   10],
        "space_group": "P3̄m1", "a": 0.3147, "c": 0.4769, "reference": "JCPDS 75-1527"
    },
    "ZnO (Wurtzite)": {
        "peaks":     [31.8, 34.4, 36.3, 47.5, 56.6, 62.9, 67.9],
        "intensity": [  57,  44,  100,   23,   32,   29,   23],
        "space_group": "P6₃mc", "a": 0.3249, "c": 0.5206, "reference": "JCPDS 36-1451"
    },
    "TiO₂ (Rutile)": {
        "peaks":     [27.4, 36.1, 39.2, 41.2, 44.0, 54.3, 56.6, 62.7, 64.0, 69.0],
        "intensity": [  100,  60,   20,   20,   10,   80,   60,   20,   20,   20],
        "space_group": "P4₂/mnm", "a": 0.4594, "c": 0.2958, "reference": "JCPDS 21-1276"
    },
    "TiO₂ (Anatase)": {
        "peaks":     [25.3, 37.8, 48.1, 53.9, 55.1, 62.7, 68.8, 75.1],
        "intensity": [  100,  35,   70,   40,   40,   20,   25,   15],
        "space_group": "I4₁/amd", "a": 0.3785, "c": 0.9514, "reference": "JCPDS 21-1272"
    },
    "Fe₂O₃ (Hematite)": {
        "peaks":     [24.1, 33.2, 35.6, 40.9, 49.5, 54.1, 57.6, 62.4, 64.0],
        "intensity": [  22,  100,   70,   22,   33,   43,   35,   50,   22],
        "space_group": "R3̄c", "a": 0.5034, "c": 1.3752, "reference": "JCPDS 33-0664"
    },
    "Si (cubic)": {
        "peaks":     [28.4, 47.3, 56.1, 69.1, 76.4, 88.0],
        "intensity": [  100,  55,   30,    6,   11,   12],
        "space_group": "Fd3̄m", "a": 0.5431, "c": None, "reference": "JCPDS 27-1402"
    },
}

# ── Load reference_db.json directly (no separate loader module needed) ──
# Must be AFTER hardcoded dict is defined -- no NameError on fallback
def _load_reference_db_json(path: str = "reference_db.json") -> dict:
    """
    Load reference_db.json and convert to REFERENCE_DATABASE format.
    Returns empty dict on any failure so the hardcoded fallback is preserved.
    """
    import json as _json
    from pathlib import Path as _Path
    _p = _Path(path)
    if not _p.exists():
        return {}
    try:
        with open(_p, 'r', encoding='utf-8') as _f:
            _raw = _json.load(_f)
        _phases = _raw.get("phases", {})
        if not _phases:
            return {}
        _out = {}
        for _name, _data in _phases.items():
            _out[_name] = {
                "peaks":      _data["peaks"],
                "intensity":  _data["intensity"],
                "reference":  _data.get("jcpds", "--"),
                "space_group": _data.get("space_group", None),
                "a":          _data.get("a", None),
                "c":          _data.get("c", None),
            }
        return _out
    except Exception as _e:
        print(f"[DB] reference_db.json parse error: {_e}")
        return {}

_loaded_json = _load_reference_db_json()
if _loaded_json:
    REFERENCE_DATABASE = _loaded_json
    print(f"[DB] Loaded reference_db.json: {len(REFERENCE_DATABASE)} phases")
else:
    print(f"[DB] reference_db.json not found or empty -- using hardcoded DB ({len(REFERENCE_DATABASE)} phases)")


# ─────────────────────────────────────────────────────────────
#  TOOL 3: Phase Matching  (OPXRD primary + CIF fallback)
# ─────────────────────────────────────────────────────────────
@tool
def tool_phase_match(peak_list: str) -> str:
    """
    Match detected XRD peaks against the OPXRD database (22,000+ real patterns).
    Falls back to 18-phase CIF reference database if OPXRD index not available.

    Input:  peak_list -- comma-separated values: '2theta1,2theta2,...'
            Optionally append intensities: '33.5:100,37.0:60,60.0:45'
            (colon-separated 2theta:intensity pairs improve scoring accuracy)
    Output: top matching phases with scores and metadata
    """
    # ── Parse input ──────────────────────────────────────────
    detected_2t, detected_ints = [], []
    try:
        for token in peak_list.split(','):
            token = token.strip()
            if ':' in token:
                t, i = token.split(':', 1)
                detected_2t.append(float(t.strip()))
                detected_ints.append(float(i.strip()))
            else:
                detected_2t.append(float(token))
    except ValueError:
        return "[ERROR] Provide peaks as '33.5,37.0,60.0' or '33.5:100,37.0:60'"

    if not detected_2t:
        return "[ERROR] No peaks provided."

    # ── Try OPXRD two-stage search first ─────────────────────
    matcher = _get_matcher()
    if matcher is not None:
        return _opxrd_phase_match(matcher, detected_2t, detected_ints or None)

    # ── Fallback: CIF reference database ─────────────────────
    return _cif_phase_match(detected_2t)


def _opxrd_phase_match(matcher, detected_2t: list, detected_ints: list) -> str:
    """Phase matching via OPXRD 22k-pattern database."""
    results = matcher.search(
        detected_peaks=detected_2t,
        detected_intensities=detected_ints,
        top_k=10,
        min_score=0.35,
    )

    if not results:
        # OPXRD search found nothing → try CIF fallback
        cif_result = _cif_phase_match(detected_2t)
        return (
            "[OPXRD] No patterns matched in OPXRD database (score < 0.35).\n"
            "Falling back to CIF reference database:\n\n"
            + cif_result
        )

    out = f"[OPXRD] Phase Identification -- {len(results)} matches from 22,020 patterns:\n"
    out += "─" * 55 + "\n"

    for i, r in enumerate(results[:5], 1):
        out += (
            f"\n  Rank {i}: {r['composition']}\n"
            f"    Combined score  : {r['combined']:.3f}  "
            f"(peak={r['peak_overlap']:.3f}, intensity={r['intensity_sim']:.3f})\n"
            f"    Peaks matched   : {r['matched_peaks']} "
            f"(query {r['det_coverage']:.0%} | ref {r['ref_coverage']:.0%})\n"
            f"    Elements        : {', '.join(r['elements']) or '--'}\n"
            f"    Space groups    : {', '.join(r['spacegroups']) or '--'}\n"
            f"    Facility        : {r['facility']}\n"
            f"    Simulated       : {r['is_simulated']}\n"
            f"    Filepath        : {r['filepath']}\n"
        )

    # Cross-validate top OPXRD hit against CIF database
    top_comp = results[0].get('composition', '')
    if top_comp and top_comp != 'unknown':
        out += "\n─── CIF Cross-Validation ───────────────────────────\n"
        out += _cif_phase_match(detected_2t, label=f"Verifying: {top_comp}")

    # Flag mixed-phase samples
    unique_comps = list({r['composition'] for r in results[:3]})
    if len(unique_comps) > 1:
        out += f"\n⚠ Multiple compositions in top matches: {', '.join(unique_comps)}\n"
        out += "  Sample may contain mixed phases.\n"

    return out


def _cif_phase_match(detected_2t: list, label: str = "CIF Reference DB") -> str:
    """Phase matching via hardcoded/loaded CIF reference database."""
    tolerance = 0.5
    scores = []

    for phase_name, data in REFERENCE_DATABASE.items():
        ref_peaks = data["peaks"]
        ref_ints  = data["intensity"]

        matched_indices = [
            i for i, rp in enumerate(ref_peaks)
            if any(abs(dp - rp) <= tolerance for dp in detected_2t)
        ]
        if not matched_indices:
            continue

        coverage_pct = len(matched_indices) / len(ref_peaks) * 100
        if coverage_pct < 35.0:
            continue

        strongest_idx     = ref_ints.index(max(ref_ints))
        strongest_present = strongest_idx in matched_indices
        total_int         = sum(ref_ints)
        matched_int       = sum(ref_ints[i] for i in matched_indices)
        intensity_score   = matched_int / total_int * 100
        # +10 bonus if strongest peak present, -15 penalty if absent (asymmetric is intentional:
        # missing the dominant peak is a strong signal of wrong phase)
        strongest_bonus = 10.0 if strongest_present else -15.0
        combined = 0.50 * coverage_pct + 0.40 * intensity_score + strongest_bonus

        scores.append({
            "name": phase_name, "matched": len(matched_indices),
            "total": len(ref_peaks), "coverage": coverage_pct,
            "intensity_score": intensity_score, "combined": combined,
            "strongest_match": strongest_present, "data": data,
        })

    scores.sort(key=lambda x: x["combined"], reverse=True)

    if not scores:
        return (
            f"[{label}] No phase matched above 35% threshold.\n"
            "Possible: unlisted phase, peak shift from strain, or too few peaks."
        )

    result = f"[{label}] Top {min(3, len(scores))} matches:\n"
    for s in scores[:3]:
        d = s["data"]
        result += (
            f"\n  {s['name']}\n"
            f"    Coverage  : {s['matched']}/{s['total']} ({s['coverage']:.1f}%)\n"
            f"    Int score : {s['intensity_score']:.1f}%  |  Combined: {s['combined']:.1f}%\n"
            f"    Strongest : {'✓' if s['strongest_match'] else '✗ missing'}\n"
        )
        if d.get("space_group"):
            result += f"    Space grp : {d['space_group']}\n"
        result += f"    Reference : {d.get('reference', d.get('jcpds', '--'))}\n"

    if len(scores) > 1:
        result += "\n  Note: Multiple phases -- sample may be mixed.\n"
    return result


# ─────────────────────────────────────────────────────────────
#  TOOL 4: Report Generator
# ─────────────────────────────────────────────────────────────
_REPORT_GENERATED = False   # module-level flag -- reset via reset_report_flag() between runs

def reset_report_flag():
    """Call this between multiple run_agent() calls in the same Python session."""
    global _REPORT_GENERATED
    _REPORT_GENERATED = False

@tool
def tool_generate_report(summary: str) -> str:
    """
    Save the final XRD analysis to a timestamped report file. Call ONCE only.
    Input:  summary -- full analysis text
    Output: confirmation with filename
    """
    global _REPORT_GENERATED
    if _REPORT_GENERATED:
        return "[SKIP] Report already generated this session -- not saving again."
    _REPORT_GENERATED = True

    from datetime import datetime

    # Deduplicate lines
    seen, clean = set(), []
    for line in summary.split('\n'):
        s = line.strip()
        if s not in seen or s == '':
            seen.add(s)
            clean.append(line)
    summary = '\n'.join(clean)

    filename = f"xrd_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    header = (
        "=" * 60 + "\n"
        "            XRD ANALYSIS REPORT\n"
        f"            Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        "=" * 60 + "\n\n"
    )

    with open(filename, 'w', encoding='utf-8') as f:
        f.write(header + summary)

    return f"[DONE] Report saved as: {filename}"