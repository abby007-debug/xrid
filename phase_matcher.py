# Reference XRD database — hardcoded for now (Phase 3 will query real COD/Materials Project)
# Source: JCPDS card data for common materials

REFERENCE_DATABASE = {
    "ZnO (Hexagonal - Wurtzite)": {
        "peaks": [31.77, 34.42, 36.25, 47.54, 56.60, 62.86, 67.96],
        "hkl":   ["100", "002", "101", "102", "110", "103", "112"],
        "space_group": "P6₃mc",
        "a": 0.3250,  # nm
        "c": 0.5207,  # nm
        "reference": "JCPDS 36-1451"
    },
    "TiO2 (Anatase)": {
        "peaks": [25.28, 37.80, 48.05, 53.89, 55.06, 62.69, 68.76, 75.03],
        "hkl":   ["101", "004", "200", "105", "211", "204", "116", "215"],
        "space_group": "I4₁/amd",
        "a": 0.3785,
        "c": 0.9514,
        "reference": "JCPDS 21-1272"
    },
    "TiO2 (Rutile)": {
        "peaks": [27.44, 36.08, 39.18, 41.22, 44.05, 54.32, 56.60, 62.74, 64.04, 69.01],
        "hkl":   ["110", "101", "200", "111", "210", "211", "220", "002", "310", "301"],
        "space_group": "P4₂/mnm",
        "a": 0.4594,
        "c": 0.2959,
        "reference": "JCPDS 21-1276"
    },
    "Al2O3 (Corundum)": {
        "peaks": [25.57, 35.15, 37.77, 43.35, 52.54, 57.49, 66.52, 68.21, 76.87],
        "hkl":   ["012", "104", "110", "113", "024", "116", "214", "300", "119"],
        "space_group": "R3̄c",
        "a": 0.4758,
        "c": 1.2991,
        "reference": "JCPDS 46-1212"
    },
    "Si (Cubic)": {
        "peaks": [28.44, 47.30, 56.12, 69.13, 76.37],
        "hkl":   ["111", "220", "311", "400", "331"],
        "space_group": "Fd3̄m",
        "a": 0.5431,
        "c": None,
        "reference": "JCPDS 27-1402"
    },
    "SnO2 (Cassiterite)": {
        "peaks": [26.61, 33.89, 37.94, 51.78, 54.76, 57.82, 61.88, 64.71, 65.94, 71.27, 78.70],
        "hkl":   ["110", "101", "200", "211", "220", "002", "310", "112", "301", "202", "321"],
        "space_group": "P4₂/mnm",
        "a": 0.4738,
        "c": 0.3187,
        "reference": "JCPDS 41-1445"
    },
}


def match_phase(detected_peaks, tolerance=0.5):
    """
    Compares detected peaks against reference database.

    tolerance: max allowed difference in 2theta (degrees) to count as a match
    Returns a ranked list of matching phases.
    """
    scores = []

    for phase_name, phase_data in REFERENCE_DATABASE.items():
        ref_peaks = phase_data["peaks"]
        matched_detected = []
        matched_ref = []

        for det_peak in detected_peaks:
            for ref_peak in ref_peaks:
                if abs(det_peak - ref_peak) <= tolerance:
                    matched_detected.append(det_peak)
                    matched_ref.append(ref_peak)
                    break  # one match per detected peak

        match_count = len(matched_detected)
        match_percent = (match_count / len(ref_peaks)) * 100

        if match_count > 0:
            scores.append({
                "phase": phase_name,
                "matched_peaks": match_count,
                "total_ref_peaks": len(ref_peaks),
                "match_percent": round(match_percent, 1),
                "matched_positions": matched_detected,
                "hkl_planes": phase_data["hkl"],
                "space_group": phase_data["space_group"],
                "lattice_a": phase_data["a"],
                "lattice_c": phase_data["c"],
                "reference": phase_data["reference"],
            })

    # Sort by match percentage descending
    scores.sort(key=lambda x: x["match_percent"], reverse=True)
    return scores


def print_match_results(scores):
    print("\n===== Phase Identification =====")
    if not scores:
        print("No matching phase found in database.")
        return

    for i, s in enumerate(scores[:3]):  # top 3 matches
        print(f"\nRank {i+1}: {s['phase']}")
        print(f"  Match      : {s['matched_peaks']}/{s['total_ref_peaks']} peaks ({s['match_percent']}%)")
        print(f"  Space group: {s['space_group']}")
        print(f"  Lattice a  : {s['lattice_a']} nm")
        if s['lattice_c']:
            print(f"  Lattice c  : {s['lattice_c']} nm")
        print(f"  Reference  : {s['reference']}")