# db_tools.py  —  OPXRD Database Agent Tools
import json
import os
import re
from pathlib import Path
from langchain.tools import tool

INDEX_PATH = "opxrd_index.json"

_INDEX: list[dict] | None = None

def _load_index() -> list[dict]:
    global _INDEX
    if _INDEX is not None:
        return _INDEX
    if not os.path.exists(INDEX_PATH):
        raise FileNotFoundError(
            f"Index file '{INDEX_PATH}' not found. "
            "Run db_builder.py first to build the index."
        )
    with open(INDEX_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
    _INDEX = data["records"]
    return _INDEX


@tool
def tool_db_search(query: str) -> str:
    """
    Search the OPXRD XRD database by composition, element, facility, or spacegroup.
    Query formats: "PbI2", "element:Fe", "facility:EMPA", or combined with | e.g. "PbI2 | facility:EMPA".
    Returns matching records with filepaths for use with tool_db_analyze.
    """
    try:
        records = _load_index()
    except FileNotFoundError as e:
        return f"[ERROR] {e}"

    parts = [p.strip() for p in re.split(r'[|;,]', query) if p.strip()]

    def _match(record: dict, part: str) -> bool:
        part_lower = part.lower()

        if part_lower.startswith("element:"):
            el = part[8:].strip().lower()   # FIX: case-insensitive element match
            return el in [e.lower() for e in record.get("elements", [])]

        if part_lower.startswith("spacegroup:"):
            sg = part[11:].strip()
            return sg in record.get("spacegroups", [])

        if part_lower.startswith("facility:"):
            fac = part[9:].strip().upper()
            return record.get("facility", "").upper() == fac

        if part_lower.startswith("simulated:"):
            val = part[10:].strip().lower()
            want = val in ('true', '1', 'yes')
            return record.get("is_simulated") == want

        searchable = " ".join([
            " ".join(record.get("compositions", [])),
            " ".join(record.get("elements", [])),
            record.get("institution", ""),
            " ".join(record.get("spacegroups", [])),
        ]).lower()
        return part_lower in searchable

    results = [r for r in records if all(_match(r, p) for p in parts)]

    if not results:
        # Show available compositions so the LLM knows what to search for
        all_comps = sorted({c for r in records for c in r.get("compositions", []) if c})
        comp_preview = ", ".join(f"'{c}'" for c in all_comps[:40])
        if len(all_comps) > 40:
            comp_preview += f" ... (+{len(all_comps)-40} more)"
        return (
            f"[RESULT] No matches found for: '{query}'\n"
            f"Database has {len(records):,} records total.\n"
            f"Available compositions ({len(all_comps)} unique):\n  {comp_preview}\n"
            "Tip: Use element: prefix e.g. 'element:Al', or search exact composition name from the list above."
        )

    out = f"[RESULT] Found {len(results):,} matches for '{query}':\n"
    
    # ── Result [1]: Prominent Filepath ──
    r1 = results[0]
    comp1 = ", ".join(r1["compositions"]) if r1["compositions"] else "unknown composition"
    out += (
        f"\n  [1] {r1['facility']} | {comp1}\n"
        f"       Elements     : {', '.join(r1['elements'] or ['—'])}\n"
        f"       Space group  : {', '.join(r1['spacegroups'] or ['—'])}\n"
        f"       Points       : {r1['n_points']}  |  2θ: {r1['two_theta_min']}–{r1['two_theta_max']}°\n"
        f"    ═══ ANALYZE THIS FILE ═══\n"
        f"    tool_db_analyze(\"{r1['filepath']}\")\n"
        f"    ═════════════════════════\n"
    )

    # ── Results [2]-[10]: Summary List (No Filepaths) ──
    if len(results) > 1:
        out += "\nOther matching records (refine search to analyze these):\n"
        for i, r in enumerate(results[1:10], 2):
            comp_str = ", ".join(r["compositions"]) if r["compositions"] else "unknown composition"
            out += f"  [{i}] {r['facility']} | {comp_str}\n"

    if len(results) > 10:
        out += f"\n  ... and {len(results)-10:,} more. Refine your query to narrow results.\n"

    return out


@tool
def tool_db_info(query: str = "") -> str:
    """
    Get overview statistics of the OPXRD database.
    Call with any string. Returns total records, facilities, top compositions, element coverage.
    """
    try:
        records = _load_index()
    except FileNotFoundError as e:
        return f"[ERROR] {e}"

    fac_counts: dict[str, int] = {}
    comp_counts: dict[str, int] = {}
    el_counts:   dict[str, int] = {}
    real_count   = 0
    sim_count    = 0
    no_comp      = 0

    REAL_ELEMENTS = {
        'H','He','Li','Be','B','C','N','O','F','Ne','Na','Mg','Al','Si','P','S',
        'Cl','Ar','K','Ca','Sc','Ti','V','Cr','Mn','Fe','Co','Ni','Cu','Zn','Ga',
        'Ge','As','Se','Br','Kr','Rb','Sr','Y','Zr','Nb','Mo','Tc','Ru','Rh','Pd',
        'Ag','Cd','In','Sn','Sb','Te','I','Xe','Cs','Ba','La','Ce','Pr','Nd','Pm',
        'Sm','Eu','Gd','Tb','Dy','Ho','Er','Tm','Yb','Lu','Hf','Ta','W','Re','Os',
        'Ir','Pt','Au','Hg','Tl','Pb','Bi','Po','At','Rn','Fr','Ra','Ac','Th','Pa','U'
    }

    for r in records:
        fac = r.get("facility", "unknown")
        fac_counts[fac] = fac_counts.get(fac, 0) + 1

        if r.get("is_simulated") is True:
            sim_count += 1
        elif r.get("is_simulated") is False:
            real_count += 1

        comps = r.get("compositions", [])
        if not comps:
            no_comp += 1
        for c in comps:
            comp_counts[c] = comp_counts.get(c, 0) + 1

        for el in r.get("elements", []):
            if el in REAL_ELEMENTS:
                el_counts[el] = el_counts.get(el, 0) + 1

    top_comps = sorted(comp_counts.items(), key=lambda x: x[1], reverse=True)[:15]
    top_els   = sorted(el_counts.items(),   key=lambda x: x[1], reverse=True)[:20]

    out = (
        f"OPXRD Database Overview\n"
        f"{'='*45}\n"
        f"Total records  : {len(records):,}\n"
        f"Real measured  : {real_count:,}\n"
        f"Simulated      : {sim_count:,}\n"
        f"No composition : {no_comp:,} (lattice-only metadata)\n"
        f"\nFacilities:\n"
    )
    for fac, cnt in sorted(fac_counts.items(), key=lambda x: x[1], reverse=True):
        out += f"  {fac:<10}: {cnt:,} files\n"

    out += f"\nTop 15 Compositions:\n"
    for comp, cnt in top_comps:
        out += f"  {comp:<20}: {cnt:,}\n"

    out += f"\nTop 20 Elements (by occurrence):\n"
    out += "  " + ", ".join(f"{el}({cnt})" for el, cnt in top_els) + "\n"

    out += (
        f"\nSearch with: tool_db_search('Al2O3')\n"
        f"             tool_db_search('element:Fe')\n"
        f"             tool_db_search('facility:CNRS | element:Ba')\n"
    )
    return out


@tool
def tool_db_analyze(filepath: str) -> str:
    """
    Run full XRD analysis on a specific file from the OPXRD database.
    Input: exact filepath string from tool_db_search results.
    Output: peak detection, Scherrer crystallite size, and phase matching results.
    """
    filepath_norm = os.path.normpath(filepath)
    try:
        records = _load_index()
        known_paths_norm = {os.path.normpath(r["filepath"]): r["filepath"] for r in records}
        if filepath_norm not in known_paths_norm:
            return (
                f"[ERROR] '{os.path.basename(filepath)}' not found in index.\n"
                f"Call tool_db_search first and use the exact filepath shown."
            )
        filepath = known_paths_norm[filepath_norm]
    except Exception as e:
        return f"[ERROR] Index lookup failed: {e}"

    from tools import _load_xrd, _subtract_background
    from scipy.signal import savgol_filter, find_peaks
    from scipy.ndimage import gaussian_filter1d
    from scipy.optimize import curve_fit
    import numpy as np

    try:
        two_theta, intensity_bg, intensity_raw = _load_xrd(filepath)
    except Exception as e:
        return f"[ERROR] Could not load file: {e}"

    try:
        records = _load_index()
        meta = next((r for r in records if r["filepath"] == filepath), {})
    except Exception:
        meta = {}

    result = f"Analysis: {Path(filepath).name}\n"
    result += f"Facility    : {meta.get('facility', 'unknown')}\n"
    result += f"Institution : {meta.get('institution', 'unknown')}\n"
    result += f"Composition : {', '.join(meta.get('compositions', [])) or 'unknown'}\n"
    result += f"Space group : {', '.join(meta.get('spacegroups', [])) or 'unknown'}\n"
    result += f"Simulated   : {meta.get('is_simulated')}\n"
    result += f"Wavelength  : {meta.get('wavelength_A', '?')} Å\n"
    result += "\n"

    try:
        smoothed = savgol_filter(intensity_bg, window_length=11, polyorder=3)
    except Exception:
        smoothed = gaussian_filter1d(intensity_bg, sigma=3)
    smoothed = np.clip(smoothed, 0, None)

    prom_thresh = max(smoothed) * 0.01
    peaks, _ = find_peaks(smoothed, prominence=prom_thresh, distance=10, width=2)

    if len(peaks) == 0:
        return result + "[RESULT] No peaks detected."

    result += f"Peaks detected: {len(peaks)}\n"
    positions = []
    for idx in peaks:
        result += f"  2θ = {two_theta[idx]:.3f}°  |  I = {intensity_raw[idx]:.1f}\n"
        positions.append(two_theta[idx])

    from tools import REFERENCE_DATABASE

    K = 0.9
    sizes = []
    result += "\nScherrer Analysis:\n"
    step = two_theta[1] - two_theta[0]

    # Use wavelength from metadata — synchrotron data is NOT Cu Kα
    wavelength_A = float(meta.get("wavelength_A") or 1.54056)
    lam = wavelength_A / 10.0          # Å → nm
    is_synchrotron = abs(wavelength_A - 1.54056) > 0.05
    INST_FWHM = 0.01 if is_synchrotron else 0.05

    if is_synchrotron:
        result += f"  Wavelength: {wavelength_A:.4f} Å (synchrotron)  INST_FWHM={INST_FWHM}°\n"
    else:
        result += f"  Wavelength: {wavelength_A:.4f} Å (lab, Cu Kα)  INST_FWHM={INST_FWHM}°\n"

    for idx in peaks:
        pos = two_theta[idx]
        window = min(150, int(3.0 / step))
        lo, hi = max(0, idx - window), min(len(two_theta), idx + window)
        x_win, y_win = two_theta[lo:hi], smoothed[lo:hi]

        try:
            def _pv(x, amp, center, sigma, eta, offset):
                g = np.exp(-0.5 * ((x - center) / sigma) ** 2)
                l = 1.0 / (1.0 + ((x - center) / sigma) ** 2)
                return amp * (eta * l + (1 - eta) * g) + offset

            p0 = [smoothed[idx], pos, 0.15, 0.5, np.percentile(y_win, 5)]
            bounds = ([0, pos-1.5, 0.01, 0, 0], [np.inf, pos+1.5, 3.0, 1.0, np.inf])
            popt, _ = curve_fit(_pv, x_win, y_win, p0=p0, bounds=bounds, maxfev=8000)
            _, _, sigma, eta, _ = popt
            fwhm = eta * 2 * abs(sigma) + (1 - eta) * 2.3548 * abs(sigma)
        except Exception:
            half = smoothed[idx] / 2
            l, r = idx, idx
            while l > 0 and smoothed[l] > half: l -= 1
            while r < len(smoothed)-1 and smoothed[r] > half: r += 1
            fwhm = two_theta[r] - two_theta[l]

        fwhm_c = np.sqrt(max(fwhm**2 - INST_FWHM**2, (fwhm * 0.5)**2))
        D = (K * lam) / (np.radians(fwhm_c) * np.cos(np.radians(pos / 2)))
        sizes.append(D)
        result += f"  2θ={pos:.3f}°  FWHM={fwhm:.4f}°  D={D:.2f} nm\n"

    if sizes:
        result += f"  Average D: {np.mean(sizes):.2f} ± {np.std(sizes):.2f} nm\n"

    # Phase matching via d-spacing (wavelength-independent, works for synchrotron + lab)
    def _two_theta_to_d(two_theta_deg, lam_A):
        theta_rad = np.radians(two_theta_deg / 2.0)
        sin_val = np.sin(theta_rad)
        if sin_val < 1e-9:
            return float('inf')
        return lam_A / (2.0 * sin_val)

    result += "\nPhase Matching:\n"
    if not positions:
        result += "  No peaks to match.\n"
    else:
        # Convert detected peaks to d-spacings using actual data wavelength
        detected_d = [_two_theta_to_d(p, wavelength_A) for p in positions]

        # Convert reference peaks to d-spacings (reference DB is always Cu Kα)
        CU_KA = 1.54056
        tol_d = 0.05   # Å — d-spacing tolerance (wavelength-independent)
        scores = []

        for phase_name, data in REFERENCE_DATABASE.items():
            ref_peaks = data["peaks"]
            ref_ints  = data["intensity"]
            ref_d     = [_two_theta_to_d(rp, CU_KA) for rp in ref_peaks]

            matched = [
                i for i, rd in enumerate(ref_d)
                if any(abs(dd - rd) <= tol_d for dd in detected_d)
            ]
            if not matched:
                continue
            cov = len(matched) / len(ref_peaks) * 100
            if cov < 30.0:
                continue
            int_score = sum(ref_ints[i] for i in matched) / sum(ref_ints) * 100
            strongest = ref_ints.index(max(ref_ints)) in matched
            # +10 bonus if strongest peak present, -15 penalty if absent
            strongest_bonus = 10 if strongest else -15
            combined  = 0.5 * cov + 0.4 * int_score + strongest_bonus
            scores.append((phase_name, cov, int_score, combined, strongest, data))

        scores.sort(key=lambda x: x[3], reverse=True)

        if is_synchrotron:
            result += f"  Note: Synchrotron data (λ={wavelength_A:.4f} Å) — matching via d-spacing (Bragg's law), not 2θ.\n\n"

        if not scores:
            result += "  No reference phase matched above 30% threshold.\n"
        else:
            for name, cov, int_s, comb, strong, d in scores[:3]:
                result += (
                    f"  {name}\n"
                    f"    Coverage: {cov:.1f}%  |  Intensity: {int_s:.1f}%  "
                    f"|  Score: {comb:.1f}%  |  Strongest peak: {'✓' if strong else '✗'}\n"
                    f"    Ref: {d['reference']}\n"
                )

    known = meta.get("compositions", [])
    if known:
        result += f"\nKnown composition (from dataset label): {', '.join(known)}\n"
        matched_known = any(
            any(k.lower() in name.lower() for name in [s[0] for s in scores])
            for k in known
        )
        result += f"Phase match vs label: {'✓ consistent' if matched_known else '✗ mismatch — may need wider reference DB'}\n"

    return result