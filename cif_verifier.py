# cif_verifier.py  —  Verify detected peaks against a CIF reference
#
# After OPXRDMatcher identifies a likely phase (e.g. "PbI2"),
# this computes the theoretical pattern from your reference_db.json
# and scores the match properly — used as a second-pass confirmation.

import json
import os
import numpy as np


_REF_DB_PATH = os.path.join(os.path.dirname(__file__), "reference_db.json")
_REF_CACHE: dict = {}


def _load_ref_db(path: str = _REF_DB_PATH) -> dict:
    global _REF_CACHE
    if _REF_CACHE:
        return _REF_CACHE
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for name, info in data.get("phases", {}).items():
        _REF_CACHE[name] = info
    return _REF_CACHE


def _find_phase(phase_query: str, db: dict) -> tuple:
    """
    Find a phase in the reference DB by fuzzy name match.
    Returns (canonical_name, phase_data) or (None, None).
    """
    q = phase_query.lower().replace(" ", "").replace("₂", "2").replace("₃", "3")
    for name, data in db.items():
        canon = name.lower().replace(" ", "").replace("₂", "2").replace("₃", "3")
        if q in canon or canon in q:
            return name, data
    return None, None


def verify_phase_against_cif(
        detected_peaks: list,
        phase_name: str,
        detected_intensities: list = None,
        tolerance: float = 0.6,
        wavelength_correction: float = 0.0,
) -> dict:
    """
    Verify detected peaks against a CIF-derived reference phase.

    Args:
        detected_peaks:        list of detected 2θ positions
        phase_name:            e.g. "PbI2", "TiO2 Rutile", "Al2O3"
        detected_intensities:  optional, same length as detected_peaks
        tolerance:             matching window in degrees (default 0.6° for
                               wavelength-blend instruments like EMPA)
        wavelength_correction: shift to apply to reference peaks (degrees)
                               e.g. +0.04 to correct CuKa1→CuKa blend offset

    Returns:
        dict with keys: phase, found, coverage, intensity_sim, combined,
                        matched_peaks, missing_peaks, extra_peaks, verdict
    """
    db = _load_ref_db()
    canon_name, phase_data = _find_phase(phase_name, db)

    if phase_data is None:
        return {
            "phase":   phase_name,
            "found":   False,
            "error":   f"Phase '{phase_name}' not found in reference_db.json. "
                       f"Available: {', '.join(list(db.keys())[:8])}...",
            "verdict": "UNKNOWN — not in reference DB",
        }

    ref_peaks = [p + wavelength_correction for p in phase_data["peaks"]]
    ref_ints  = phase_data["intensity"]
    detected  = sorted(detected_peaks)

    # ── Match peaks ───────────────────────────────────────────
    matched, missing, extra = [], [], []
    used_ref = set()

    for dp in detected:
        best_j, best_diff = None, tolerance
        for j, rp in enumerate(ref_peaks):
            if j not in used_ref and abs(dp - rp) < best_diff:
                best_j, best_diff = j, abs(dp - rp)
        if best_j is not None:
            matched.append({
                "detected": dp,
                "reference": ref_peaks[best_j],
                "diff": round(best_diff, 4),
                "ref_intensity": ref_ints[best_j],
            })
            used_ref.add(best_j)
        else:
            extra.append(dp)

    for j, rp in enumerate(ref_peaks):
        if j not in used_ref:
            missing.append({"position": rp, "intensity": ref_ints[j]})

    # ── Scores ────────────────────────────────────────────────
    coverage = len(matched) / len(ref_peaks) if ref_peaks else 0.0

    # Check if strongest reference peak is matched
    max_ref_int   = max(ref_ints) if ref_ints else 1
    strongest_idx = ref_ints.index(max_ref_int)
    strongest_hit = strongest_idx in used_ref

    # Intensity cosine similarity on matched pairs
    intensity_sim = 0.5
    if detected_intensities is not None and matched:
        max_di = max(detected_intensities) or 1.0
        det_norm = [i / max_di * 100 for i in detected_intensities]
        peak_to_int = dict(zip(detected, det_norm))

        dv = np.array([peak_to_int.get(m["detected"], 0) for m in matched])
        rv = np.array([m["ref_intensity"] for m in matched])
        nd, nr = np.linalg.norm(dv), np.linalg.norm(rv)
        if nd > 0 and nr > 0:
            intensity_sim = float(np.clip(np.dot(dv, rv) / (nd * nr), 0, 1))

    combined = 0.7 * coverage + 0.3 * intensity_sim

    # ── Verdict ───────────────────────────────────────────────
    if coverage >= 0.6 and strongest_hit:
        verdict = "✓ CONFIRMED"
    elif coverage >= 0.4:
        verdict = "~ PROBABLE (moderate coverage)"
    elif coverage >= 0.2:
        verdict = "? POSSIBLE (low coverage)"
    else:
        verdict = "✗ NOT CONFIRMED"

    return {
        "phase":          canon_name,
        "found":          True,
        "coverage":       round(coverage, 3),
        "intensity_sim":  round(intensity_sim, 3),
        "combined":       round(combined, 3),
        "strongest_peak": "✓ present" if strongest_hit else "✗ missing",
        "matched_peaks":  matched,
        "missing_peaks":  missing,
        "extra_peaks":    extra,
        "verdict":        verdict,
        "jcpds":          phase_data.get("jcpds", "—"),
    }


def format_verification(result: dict) -> str:
    """Format verify_phase_against_cif() result as a readable string."""
    if not result.get("found"):
        return f"[CIF Verify] {result.get('error', 'Unknown error')}"

    out  = f"[CIF Verify] {result['phase']}  ({result['jcpds']})\n"
    out += f"  Verdict         : {result['verdict']}\n"
    out += f"  Coverage        : {result['coverage']*100:.1f}%"
    out += f"  ({len(result['matched_peaks'])}/{len(result['matched_peaks'])+len(result['missing_peaks'])} ref peaks matched)\n"
    out += f"  Intensity sim   : {result['intensity_sim']*100:.1f}%\n"
    out += f"  Combined score  : {result['combined']*100:.1f}%\n"
    out += f"  Strongest peak  : {result['strongest_peak']}\n"

    if result["matched_peaks"]:
        out += "  Matched peaks:\n"
        for m in result["matched_peaks"]:
            out += (f"    detected {m['detected']:.3f}° ↔ "
                    f"ref {m['reference']:.3f}°  "
                    f"(Δ={m['diff']:.3f}°, ref_I={m['ref_intensity']:.0f})\n")

    if result["missing_peaks"]:
        strong_missing = [m for m in result["missing_peaks"] if m["intensity"] >= 30]
        if strong_missing:
            out += "  Strong ref peaks NOT detected:\n"
            for m in strong_missing:
                out += f"    {m['position']:.3f}°  (ref_I={m['intensity']:.0f})\n"

    return out