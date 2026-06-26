# validate_ftir_efficiency.py
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d

# ── Ground truth from paper Fig 4(ii) ─────────────────────────
PAPER_FTIR_PEAKS = {
    "O-H stretch (Mg(OH)2)":  3645,
    "O-H bending (laser)":    1390,
    "Si-CH3 (silicone)":      1216,
    "Mg-O stretch (MgO)":     1062,
    "Si-O-Si":                 975,
    "Si-O/Si-C":               759,
}

PAPER_PHASES = ["Mg(OH)₂", "MgO", "Silicone oil (PDMS)"]
TOLERANCE = 80  # cm-1

PHASE_MARKERS = {
    "Mg(OH)₂":            [3645, 1390],
    "MgO":                [1062, 450],
    "Silicone oil (PDMS)":[1216, 975, 759],
}


def run_detection(filepath):
    data = pd.read_csv(filepath, comment='#')
    data.columns = ['wavenumber', 'absorbance']
    wn  = data['wavenumber'].values
    ab  = data['absorbance'].values
    sm  = gaussian_filter1d(ab, sigma=3)
    peaks, _ = find_peaks(sm, prominence=0.05, distance=15)
    return wn, ab, sm, peaks, wn[peaks]


def peak_accuracy(detected, paper_peaks_dict, tol=TOLERANCE):
    paper_vals = list(paper_peaks_dict.values())
    tp = sum(1 for dp in detected if any(abs(dp - pp) <= tol for pp in paper_vals))
    fp = sum(1 for dp in detected if not any(abs(dp - pp) <= tol for pp in paper_vals))
    fn = sum(1 for pp in paper_vals if not any(abs(dp - pp) <= tol for dp in detected))

    precision = tp / (tp + fp + 1e-9)
    recall    = tp / (tp + fn + 1e-9)
    f1        = 2 * precision * recall / (precision + recall + 1e-9)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision * 100, 2),
        "recall":    round(recall    * 100, 2),
        "f1":        round(f1        * 100, 2),
    }


def phase_accuracy(detected, phase_markers, tol=TOLERANCE):
    scores = {}
    for phase, ref_peaks in phase_markers.items():
        matched = sum(
            1 for rp in ref_peaks
            if any(abs(dp - rp) <= tol for dp in detected)
        )
        scores[phase] = round((matched / len(ref_peaks)) * 100, 1)
    overall = round(sum(scores.values()) / len(scores), 2)
    return scores, overall


def validate_ftir(filepath):
    print("\n" + "=" * 55)
    print("   FTIR AGENT VALIDATION REPORT")
    print("   Paper: AZ31 Mg alloy (Sheheryar et al., 2025)")
    print("=" * 55)

    wn, ab, sm, peak_idx, detected = run_detection(filepath)

    print(f"\n[1] PEAK DETECTION ACCURACY")
    pm = peak_accuracy(detected, PAPER_FTIR_PEAKS)
    print(f"    True positives  : {pm['tp']}")
    print(f"    False positives : {pm['fp']}")
    print(f"    False negatives : {pm['fn']}")
    print(f"    Precision       : {pm['precision']}%")
    print(f"    Recall          : {pm['recall']}%")
    print(f"    F1 Score        : {pm['f1']}%")

    print(f"\n[2] FUNCTIONAL GROUP ASSIGNMENT ACCURACY")
    assigned = 0
    for pp_name, pp_val in PAPER_FTIR_PEAKS.items():
        hit = any(abs(dp - pp_val) <= TOLERANCE for dp in detected)
        status = "✓ Found" if hit else "✗ Missed"
        print(f"    {status}  {pp_val} cm⁻¹ — {pp_name}")
        if hit:
            assigned += 1
    assign_acc = round((assigned / len(PAPER_FTIR_PEAKS)) * 100, 2)
    print(f"    Assignment accuracy: {assign_acc}%")

    print(f"\n[3] SURFACE PHASE IDENTIFICATION")
    phase_scores, overall_phase = phase_accuracy(detected, PHASE_MARKERS)
    for phase, score in phase_scores.items():
        print(f"    {phase:<30}: {score}%")
    print(f"    Overall phase accuracy: {overall_phase}%")

    print(f"\n[4] OVERALL FTIR AGENT EFFICIENCY")
    efficiency = round(
        (pm['f1']       * 0.40) +
        (assign_acc     * 0.35) +
        (overall_phase  * 0.25), 2
    )
    print(f"    Weighted efficiency score : {efficiency}%")
    print(f"    (Peak F1 x0.40 + Assignment x0.35 + Phase ID x0.25)")
    print("\n" + "=" * 55)
    return efficiency


if __name__ == "__main__":
    validate_ftir("az31_ftir_data.csv")