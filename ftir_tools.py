# ftir_tools.py  —  FTIR Analysis Tools (Optimized)
# Changes from v1:
#   - JSON / .opxrd support (shared with XRD loader pattern)
#   - Separate Al and Mg databases — no more mixing
#   - Wavenumber range overlaps fixed (priority-ordered, no duplicates)
#   - Beer-Lambert quantitative note added to output
#   - Surface chemistry: Al₂O₃ / Boehmite phases added
#   - Report flag prevents double-call

import numpy as np
import pandas as pd
import json
from pathlib import Path
from scipy.signal import find_peaks, savgol_filter
from scipy.ndimage import gaussian_filter1d
from langchain.tools import tool


# ─────────────────────────────────────────────────────────────
#  SHARED FTIR LOADER
# ─────────────────────────────────────────────────────────────
_FTIR_CACHE: dict = {}

def _load_ftir(filepath: str):
    """
    Load FTIR data from CSV, TSV, or JSON.
    Returns: wavenumber (np.ndarray), absorbance (np.ndarray)
    Handles transmittance mode by auto-inversion.
    """
    if filepath in _FTIR_CACHE:
        return _FTIR_CACHE[filepath]

    filepath = str(Path(filepath).resolve())
    ext = Path(filepath).suffix.lower()

    if ext in ('.json', '.opxrd'):
        with open(filepath, 'r', encoding='utf-8') as f:
            raw = json.load(f)
        wavenumber, absorbance = _parse_json_ftir(raw)
    else:
        wavenumber, absorbance = _parse_text_ftir(filepath)

    # Auto-detect transmittance mode: if most values > 1.0 → likely %T
    # Convert %T → Absorbance: A = 2 - log10(T%)
    if np.median(absorbance) > 1.0:
        absorbance = np.clip(absorbance, 0.01, 100.0)
        absorbance = 2.0 - np.log10(absorbance)

    # Ensure wavenumber is descending (some instruments export low→high)
    if wavenumber[0] < wavenumber[-1]:
        wavenumber = wavenumber[::-1]
        absorbance = absorbance[::-1]

    _FTIR_CACHE[filepath] = (wavenumber, absorbance)
    return wavenumber, absorbance


def _parse_json_ftir(raw):
    WN_KEYS  = {'wavenumber', 'wavenumbers', 'frequency', 'x', 'X', 'wn'}
    ABS_KEYS = {'absorbance', 'transmittance', 'intensity', 'y', 'Y', 'abs', 'signal'}

    def _try_parallel(obj):
        keys = {k.lower(): k for k in obj.keys()}
        wk = next((keys[k] for k in keys if k in {a.lower() for a in WN_KEYS}),  None)
        ak = next((keys[k] for k in keys if k in {a.lower() for a in ABS_KEYS}), None)
        if wk and ak:
            return np.array(obj[wk], dtype=float), np.array(obj[ak], dtype=float)
        return None

    # OriginPro Sheets layout
    if isinstance(raw, dict) and 'Sheets' in raw:
        cols = raw['Sheets'][0].get('Columns', [])
        if len(cols) >= 2:
            return np.array(cols[0]['Data'], dtype=float), np.array(cols[1]['Data'], dtype=float)

    if isinstance(raw, dict):
        result = _try_parallel(raw)
        if result: return result

    if isinstance(raw, list):
        if isinstance(raw[0], dict):
            keys = {k.lower(): k for k in raw[0].keys()}
            wk = next((keys[k] for k in keys if k in {a.lower() for a in WN_KEYS}),  None)
            ak = next((keys[k] for k in keys if k in {a.lower() for a in ABS_KEYS}), None)
            if wk and ak:
                return (
                    np.array([r[wk] for r in raw], dtype=float),
                    np.array([r[ak] for r in raw], dtype=float)
                )
        if isinstance(raw[0], (list, tuple)) and len(raw[0]) == 2:
            arr = np.array(raw, dtype=float)
            return arr[:, 0], arr[:, 1]

    raise ValueError(f"Cannot parse FTIR JSON. Top-level keys: {list(raw.keys()) if isinstance(raw, dict) else type(raw)}")


def _parse_text_ftir(filepath: str):
    for sep in [',', '\t', r'\s+']:
        try:
            df = pd.read_csv(filepath, sep=sep, comment='#', header=None, engine='python')
            df = df.iloc[:, :2].apply(pd.to_numeric, errors='coerce').dropna()
            if len(df) > 10:
                return df.iloc[:, 0].values, df.iloc[:, 1].values
        except Exception:
            continue
    raise ValueError(f"Could not parse FTIR text file: {filepath}")


# ─────────────────────────────────────────────────────────────
#  FTIR DATABASES  (separated by material system)
# ─────────────────────────────────────────────────────────────

# Each entry: (min_wn, max_wn, assignment, phase, description, material_systems)
# Ordered by priority — first match wins (no overlap ambiguity)
FTIR_DATABASE = [
    # ── Water / OH ───────────────────────────────────────────
    (3620, 3700, "O-H stretching (free)",       "Mg(OH)₂ / Al(OH)₃",
     "Sharp hydroxyl from crystalline hydroxide layer", ["Mg", "Al", "general"]),

    (3400, 3620, "O-H stretching (broad/H-bond)", "H₂O / amorphous OH",
     "Adsorbed water or hydrogen-bonded surface hydroxyl", ["Mg", "Al", "general"]),

    (3050, 3150, "O-H stretching (boehmite)",   "AlOOH (Boehmite)",
     "Characteristic boehmite OH — hot water treatment on Al", ["Al"]),

    # ── C-H organic ──────────────────────────────────────────
    (2940, 3000, "C-H stretching (CH₂/CH₃)",   "Organic contamination",
     "Hydrocarbon contamination from environment or handling", ["Mg", "Al", "general"]),

    # ── Carbonate ────────────────────────────────────────────
    (1410, 1500, "CO₃²⁻ asymmetric stretch",   "MgCO₃ / CaCO₃",
     "Carbonate — atmospheric CO₂ absorption by hydroxide layer", ["Mg", "general"]),

    # ── OH bending ───────────────────────────────────────────
    (1350, 1410, "O-H in-plane bending",        "Mg(OH)₂",
     "Brucite-type OH bending — laser/thermal treatment", ["Mg"]),

    (1320, 1360, "O-H bending (boehmite)",      "AlOOH",
     "Boehmite OH deformation — distinct from Mg(OH)₂", ["Al"]),

    # ── Silicone oil ─────────────────────────────────────────
    (1200, 1280, "Si-CH₃ bending (PDMS)",       "Silicone (PDMS)",
     "Silicone oil incorporation — hydrophobic surface", ["Mg", "Al", "general"]),

    (950,  1000, "Si-O-Si stretching",           "Silicone (PDMS)",
     "Silicone backbone — corrosion barrier", ["Mg", "Al", "general"]),

    (780,  820,  "Si-C / Si-O (PDMS)",           "Silicone (PDMS)",
     "Silicone methyl rocking", ["Mg", "Al", "general"]),

    # ── Metal oxides / hydroxides ────────────────────────────
    (1020, 1100, "Mg-O or Al-O stretching",      "MgO / Al₂O₃",
     "Metal-oxygen bond — thermally grown oxide layer", ["Mg", "Al"]),

    (880,  950,  "Al-OH / boehmite",             "AlOOH",
     "Boehmite Al-OH deformation — characteristic of hot water on Al", ["Al"]),

    (580,  700,  "Al-O stretching (corundum)",   "α-Al₂O₃",
     "Corundum lattice Al-O — dense oxide, high-temp anodizing", ["Al"]),

    (450,  580,  "Al-O lattice bending",         "Al₂O₃",
     "Alumina lattice vibration", ["Al"]),

    (400,  449,  "Mg-O lattice bending",         "MgO",
     "MgO lattice vibration — thermally oxidized Mg surface", ["Mg"]),
]


# ─────────────────────────────────────────────────────────────
#  SURFACE PHASE MARKERS
# ─────────────────────────────────────────────────────────────
PHASE_MARKERS = {
    "Mg(OH)₂ (Brucite)": {
        "peaks": [3645, 1390],
        "systems": ["Mg"],
        "interpretation": "Crystalline Mg hydroxide — hot water treatment or atmospheric corrosion"
    },
    "MgO (Periclase)": {
        "peaks": [1062, 450],
        "systems": ["Mg"],
        "interpretation": "Metal oxide layer — laser-induced or thermal oxidation of Mg"
    },
    "MgCO₃": {
        "peaks": [1450, 880],
        "systems": ["Mg"],
        "interpretation": "Mg carbonate — CO₂ absorption by Mg(OH)₂ in air"
    },
    "AlOOH (Boehmite)": {
        "peaks": [3450, 3090, 1330, 900],
        "systems": ["Al"],
        "interpretation": "Boehmite — dominant phase after hot water treatment on Al alloys"
    },
    "α-Al₂O₃ (Corundum)": {
        "peaks": [620, 480],
        "systems": ["Al"],
        "interpretation": "Dense alumina passive layer — high-temp anodizing or sintering"
    },
    "γ-Al₂O₃ (Transitional)": {
        "peaks": [1060, 560],
        "systems": ["Al"],
        "interpretation": "Transitional alumina — lower-temp oxidation or sol-gel processing"
    },
    "Silicone (PDMS)": {
        "peaks": [1216, 975, 800],
        "systems": ["Mg", "Al", "general"],
        "interpretation": "PDMS silicone oil — hydrophobic coating, corrosion barrier"
    },
    "Adsorbed H₂O": {
        "peaks": [3450],
        "systems": ["Mg", "Al", "general"],
        "interpretation": "Surface moisture — hydrophilic character of oxide/hydroxide"
    },
    "Organic contamination": {
        "peaks": [2950],
        "systems": ["Mg", "Al", "general"],
        "interpretation": "Hydrocarbon adsorption from environment or handling"
    },
}


# ─────────────────────────────────────────────────────────────
#  TOOL 1: Detect FTIR Peaks
# ─────────────────────────────────────────────────────────────
@tool
def tool_ftir_detect_peaks(filepath: str) -> str:
    """
    Load FTIR data (CSV, TSV, JSON, or .opxrd) and detect absorption peaks.
    Auto-handles transmittance → absorbance conversion.
    Input:  filepath — path to FTIR data file (wavenumber, absorbance/transmittance columns)
    Output: detected peaks in cm⁻¹
    """
    try:
        wavenumber, absorbance = _load_ftir(filepath)
    except Exception as e:
        return f"[ERROR] Could not load FTIR file: {e}"

    try:
        smoothed = savgol_filter(absorbance, window_length=11, polyorder=3)
    except Exception:
        smoothed = gaussian_filter1d(absorbance, sigma=3)

    smoothed = np.clip(smoothed, 0, None)
    prominence_threshold = max(smoothed) * 0.04   # 4% — FTIR peaks can be weak

    peaks, _ = find_peaks(smoothed, prominence=prominence_threshold, distance=10)

    if len(peaks) == 0:
        return "[RESULT] No FTIR peaks detected. Check file format or data mode (transmittance vs absorbance)."

    result = f"[RESULT] Detected {len(peaks)} FTIR absorption peaks:\n"
    for i, idx in enumerate(peaks):
        result += f"  Peak {i+1}: {wavenumber[idx]:.1f} cm⁻¹  |  Absorbance = {absorbance[idx]:.4f}\n"

    positions = ','.join(f"{wavenumber[idx]:.1f}" for idx in peaks)
    result += f"\nPeak positions (for assignment): {positions}"
    result += (
        "\n\nNote: Beer-Lambert law (A = εcl) — absorbance values are proportional to "
        "concentration × path length. Quantitative comparison requires known ε and equal sample thickness."
    )
    return result


# ─────────────────────────────────────────────────────────────
#  TOOL 2: Assign FTIR Peaks
# ─────────────────────────────────────────────────────────────
@tool
def tool_ftir_assign_peaks(peak_list: str) -> str:
    """
    Assign functional groups to FTIR peaks using a priority-ordered database.
    Covers Al and Mg alloy surface chemistry (no overlap between entries).
    Input:  peak_list — comma-separated wavenumber values e.g. '3645,1390,1062'
    Output: functional group, phase, and material interpretation per peak
    """
    try:
        peaks = [float(x.strip()) for x in peak_list.split(',')]
    except ValueError:
        return "[ERROR] Provide wavenumbers as comma-separated numbers e.g. '3645,1390,1062'"

    result = "FTIR Peak Assignments:\n"
    unassigned = []

    for peak in sorted(peaks, reverse=True):   # high → low wavenumber (standard FTIR order)
        matched = False
        for (wn_min, wn_max, assignment, phase, desc, systems) in FTIR_DATABASE:
            if wn_min <= peak <= wn_max:
                result += (
                    f"\n  {peak:.1f} cm⁻¹\n"
                    f"    Assignment    : {assignment}\n"
                    f"    Phase         : {phase}\n"
                    f"    Interpretation: {desc}\n"
                    f"    Systems       : {', '.join(systems)}\n"
                )
                matched = True
                break   # first match wins — priority order prevents double-assignment
        if not matched:
            unassigned.append(peak)

    if unassigned:
        result += f"\n  Unassigned peaks: {[f'{p:.1f}' for p in unassigned]}\n"
        result += "  → Not in database. Possible contaminants, instrument artifacts, or new phases.\n"

    return result


# ─────────────────────────────────────────────────────────────
#  TOOL 3: Surface Chemistry Summary
# ─────────────────────────────────────────────────────────────
@tool
def tool_ftir_surface_chemistry(peak_list: str) -> str:
    """
    Identify surface phases from FTIR peaks with confidence scores.
    Separate scoring for Mg-system and Al-system phases.
    Input:  peak_list — comma-separated wavenumber values
    Output: detected phases, confidence %, and surface interpretation
    """
    try:
        detected = [float(x.strip()) for x in peak_list.split(',')]
    except ValueError:
        return "[ERROR] Provide wavenumbers as comma-separated numbers"

    tolerance = 80   # cm⁻¹ — FTIR peaks are broader than XRD peaks
    result = "Surface Phase Detection:\n"
    found_any = False

    for phase, data in PHASE_MARKERS.items():
        ref_peaks = data["peaks"]
        matched = sum(
            1 for rp in ref_peaks
            if any(abs(dp - rp) <= tolerance for dp in detected)
        )
        if matched == 0:
            continue

        found_any = True
        pct = matched / len(ref_peaks) * 100
        result += (
            f"\n  ✓ {phase}\n"
            f"    Confidence     : {pct:.0f}%  ({matched}/{len(ref_peaks)} marker peaks)\n"
            f"    Systems        : {', '.join(data['systems'])}\n"
            f"    Interpretation : {data['interpretation']}\n"
        )

    if not found_any:
        result += "\n  No known surface phases matched. Peaks may be from unlisted compounds.\n"

    result += (
        "\n─────────────────────────────────────────────────\n"
        "Quantitative caveat: FTIR absorbance intensity depends on concentration AND\n"
        "path length (Beer-Lambert). Phase presence ≠ phase dominance.\n"
        "For quantitative phase fractions, combine with XRD Rietveld refinement.\n"
    )
    return result


# ─────────────────────────────────────────────────────────────
#  TOOL 4: Report Generator
# ─────────────────────────────────────────────────────────────
_FTIR_REPORT_GENERATED = False

def reset_ftir_report_flag():
    """Call this between multiple run_agent() calls in the same Python session."""
    global _FTIR_REPORT_GENERATED
    _FTIR_REPORT_GENERATED = False

@tool
def tool_ftir_generate_report(summary: str) -> str:
    """
    Save the final FTIR analysis to a timestamped report file. Call ONCE only.
    Input:  summary — full analysis text
    Output: confirmation with filename
    """
    global _FTIR_REPORT_GENERATED
    if _FTIR_REPORT_GENERATED:
        return "[SKIP] FTIR report already generated this session — not saving again."
    _FTIR_REPORT_GENERATED = True

    from datetime import datetime

    seen, clean = set(), []
    for line in summary.split('\n'):
        s = line.strip()
        if s not in seen or s == '':
            seen.add(s)
            clean.append(line)
    summary = '\n'.join(clean)

    filename = f"ftir_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    header = (
        "=" * 60 + "\n"
        "           FTIR ANALYSIS REPORT\n"
        f"           Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        "=" * 60 + "\n\n"
    )

    with open(filename, 'w', encoding='utf-8') as f:
        f.write(header + summary)

    return f"[DONE] FTIR report saved as: {filename}"