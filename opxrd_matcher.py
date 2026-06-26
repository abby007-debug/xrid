# opxrd_matcher.py  —  Two-stage OPXRD search engine
#
# ARCHITECTURE:
#   Stage 1 — Metadata pre-filter (instant, no file I/O)
#              Filter by: composition, element, facility, wavelength range
#   Stage 2 — Peak matching on shortlisted files (actual XRD data)
#              Score = 0.7 * peak_overlap + 0.3 * intensity_cosine
#
# WHY TWO STAGES:
#   Index has 22,020 records but NO peak data stored (only metadata).
#   Doing peak-match on all 22k files = 22k file reads = too slow.
#   Metadata filter narrows to ~10–200 candidates, then we peak-match those.
#   This gives real scientific matching without brute-force I/O.

import json
import os
import numpy as np
from pathlib import Path
from scipy.signal import find_peaks, savgol_filter
from scipy.ndimage import gaussian_filter1d


# ── Peak cache so repeated analyses don't re-read files ──────
_PEAK_CACHE: dict = {}   # filepath -> (peaks_2theta, peaks_intensity)


class OPXRDMatcher:

    def __init__(self,
                 index_path: str = "opxrd_index.json",
                 tolerance_deg: float = 0.5,
                 max_candidates: int = 150):
        """
        Args:
            index_path:     path to opxrd_index.json
            tolerance_deg:  2theta matching window (degrees)
            max_candidates: max files to load in Stage 2
        """
        self.tolerance      = tolerance_deg
        self.max_candidates = max_candidates
        self._records       = None
        self._index_path    = index_path
        self._load_index()

    # ─────────────────────────────────────────────────────────
    #  INDEX LOADING
    # ─────────────────────────────────────────────────────────
    def _load_index(self):
        if not os.path.exists(self._index_path):
            raise FileNotFoundError(
                f"OPXRD index not found: {self._index_path}\n"
                "Run db_builder.py to build it first."
            )
        with open(self._index_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self._records = data["records"]
        print(f"[OPXRDMatcher] {len(self._records):,} records loaded from index.")

    # ─────────────────────────────────────────────────────────
    #  STAGE 1: METADATA PRE-FILTER
    # ─────────────────────────────────────────────────────────
    def _metadata_filter(self,
                         detected_min: float,
                         detected_max: float,
                         elements: list = None,
                         compositions: list = None,
                         facility: str = None,
                         simulated: bool = None) -> list:
        """
        Fast metadata-only filter — no file I/O.
        Returns shortlisted records sorted by how many metadata criteria match.
        """
        shortlist = []

        for r in self._records:
            # ── Wavelength compatibility ──────────────────────
            wl = float(r.get("wavelength_A", 1.54056))
            # Skip synchrotron data if user data is lab (Cu Ka) and vice versa
            # Allow ±0.1 Å tolerance for slight variations in lab sources
            # (We handle synchrotron separately via d-spacing conversion)

            # ── 2theta range overlap check ────────────────────
            rec_min = r.get("two_theta_min", 0)
            rec_max = r.get("two_theta_max", 180)
            # Record must cover at least 50% of the detected range
            overlap = min(detected_max, rec_max) - max(detected_min, rec_min)
            coverage = overlap / max((detected_max - detected_min), 1.0)
            if coverage < 0.3:
                continue

            # ── Optional metadata filters ─────────────────────
            score = 0.0

            if facility:
                if r.get("facility", "").upper() != facility.upper():
                    continue   # hard filter

            if simulated is not None:
                if r.get("is_simulated") != simulated:
                    continue   # hard filter

            # Soft scoring — compositions
            rec_comps = [c.lower() for c in r.get("compositions", [])]
            if compositions:
                for c in compositions:
                    if any(c.lower() in rc for rc in rec_comps):
                        score += 3.0   # strong bonus for composition match

            # Soft scoring — elements
            rec_els = [e.lower() for e in r.get("elements", [])]
            if elements:
                matched_els = sum(1 for e in elements if e.lower() in rec_els)
                score += matched_els * 1.5

            # Bonus for 2theta coverage
            score += coverage

            shortlist.append((score, r))

        # Sort by metadata score, return top N
        shortlist.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in shortlist[:self.max_candidates]]

    # ─────────────────────────────────────────────────────────
    #  STAGE 2: PEAK EXTRACTION FROM FILE
    # ─────────────────────────────────────────────────────────
    def _extract_peaks(self, filepath: str) -> tuple:
        """
        Load XRD file, detect peaks, return (peak_2theta, peak_intensity).
        Uses module-level cache to avoid re-reading files.
        """
        if filepath in _PEAK_CACHE:
            return _PEAK_CACHE[filepath]

        try:
            # Load raw data
            two_theta, intensity = self._load_raw(filepath)

            # Background subtraction
            intensity_bg = self._subtract_bg(two_theta, intensity)

            # Smooth
            try:
                smoothed = savgol_filter(intensity_bg, window_length=11, polyorder=3)
            except Exception:
                smoothed = gaussian_filter1d(intensity_bg, sigma=3)
            smoothed = np.clip(smoothed, 0, None)

            if len(smoothed) == 0 or max(smoothed) == 0:
                _PEAK_CACHE[filepath] = ([], [])
                return [], []

            # Peak detection
            prom = max(smoothed) * 0.04
            peaks, _ = find_peaks(smoothed, prominence=prom, distance=10, width=2)

            if len(peaks) == 0:
                _PEAK_CACHE[filepath] = ([], [])
                return [], []

            peak_2theta = [float(two_theta[i]) for i in peaks]
            peak_ints   = [float(intensity[i])  for i in peaks]

            # Normalize intensities 0–100
            max_i = max(peak_ints) or 1.0
            peak_ints = [v / max_i * 100 for v in peak_ints]

            _PEAK_CACHE[filepath] = (peak_2theta, peak_ints)
            return peak_2theta, peak_ints

        except Exception:
            _PEAK_CACHE[filepath] = ([], [])
            return [], []

    def _load_raw(self, filepath: str) -> tuple:
        """Load 2theta, intensity from JSON or text file."""
        ext = Path(filepath).suffix.lower()

        if ext in ('.json', '.opxrd'):
            with open(filepath, 'r', encoding='utf-8') as f:
                raw = json.load(f)
            # OPXRD JSON layouts
            if isinstance(raw, dict):
                ANGLE_KEYS = ('two_theta', 'twotheta', '2theta', 'angle', 'tth', 'x')
                INTENSITY_KEYS = ('intensity', 'counts', 'count', 'I', 'signal', 'intensities', 'y')
                for xkey in ANGLE_KEYS:
                    for ykey in INTENSITY_KEYS:
                        if xkey in raw and ykey in raw:
                            return np.array(raw[xkey], dtype=float), np.array(raw[ykey], dtype=float)
                # Nested under 'data'
                if 'data' in raw:
                    d = raw['data']
                    if isinstance(d, dict):
                        keys = list(d.keys())
                        if len(keys) >= 2:
                            return np.array(d[keys[0]], dtype=float), np.array(d[keys[1]], dtype=float)
                    if isinstance(d, list) and len(d) > 0:
                        arr = np.array(d, dtype=float)
                        if arr.ndim == 2 and arr.shape[1] >= 2:
                            return arr[:, 0], arr[:, 1]
            if isinstance(raw, list):
                arr = np.array(raw, dtype=float)
                if arr.ndim == 2:
                    return arr[:, 0], arr[:, 1]
            raise ValueError(f"Cannot parse JSON XRD: {filepath}")

        else:
            import pandas as pd
            for sep in [',', '\t', r'\s+']:
                try:
                    df = pd.read_csv(filepath, sep=sep, comment='#',
                                     header=None, engine='python')
                    df = df.iloc[:, :2].apply(pd.to_numeric, errors='coerce').dropna()
                    if len(df) > 10:
                        return df.iloc[:, 0].values, df.iloc[:, 1].values
                except Exception:
                    continue
            raise ValueError(f"Cannot parse text XRD: {filepath}")

    def _subtract_bg(self, two_theta, intensity):
        """
        SNIP background subtraction (vectorized) — same algorithm as tools.py
        for consistency between direct XRD analysis and OPXRD matching.
        """
        y = np.clip(intensity, 0, None).astype(float)
        working = np.log(np.log(np.sqrt(y + 1) + 1) + 1)
        for width in range(1, 25):
            avg = (np.roll(working, width) + np.roll(working, -width)) / 2
            avg[:width]  = working[:width]
            avg[-width:] = working[-width:]
            working = np.minimum(working, avg)
        background = (np.exp(np.exp(working) - 1) - 1) ** 2 - 1
        background = np.clip(background, 0, None)
        return np.clip(y - background, 0, None)

    # ─────────────────────────────────────────────────────────
    #  STAGE 2: PEAK MATCHING SCORE
    # ─────────────────────────────────────────────────────────
    def _peak_score(self, detected_2t: list, detected_ints: list,
                    ref_2t: list, ref_ints: list,
                    ref_wavelength_A: float = 1.54056,
                    query_wavelength_A: float = 1.54056) -> dict:
        """
        Score how well detected peaks match a reference pattern.

        If wavelengths differ, convert both to d-spacing first (Bragg's law).
        Score = 0.7 * peak_overlap + 0.3 * intensity_cosine_similarity
        """
        if not ref_2t or not detected_2t:
            return {"combined": 0.0, "peak_overlap": 0.0, "intensity_sim": 0.5}

        # Convert to d-spacing if wavelengths differ by more than 0.02 Å
        def to_d(two_theta_list, lam_A):
            result = []
            for t in two_theta_list:
                try:
                    s = np.sin(np.radians(t / 2.0))
                    if s > 1e-6:
                        result.append(lam_A / (2.0 * s))
                except Exception:
                    pass
            return result

        use_d_spacing = abs(ref_wavelength_A - query_wavelength_A) > 0.02

        if use_d_spacing:
            det_vals = to_d(detected_2t, query_wavelength_A)
            ref_vals = to_d(ref_2t, ref_wavelength_A)
            tol = 0.05   # d-spacing tolerance in Å
        else:
            det_vals = detected_2t
            ref_vals = ref_2t
            tol = self.tolerance

        # Optimal bipartite matching via Hungarian algorithm
        # Greedy nearest-first can mis-assign when peaks are close together
        from scipy.optimize import linear_sum_assignment

        n_det = len(det_vals)
        n_ref = len(ref_vals)

        # Build cost matrix: distance if within tolerance, else large penalty
        LARGE = 1e6
        cost = np.full((n_det, n_ref), LARGE)
        for i, dv in enumerate(det_vals):
            for j, rv in enumerate(ref_vals):
                dist = abs(dv - rv)
                if dist <= tol:
                    cost[i, j] = dist

        row_ind, col_ind = linear_sum_assignment(cost)
        # Keep only pairs that were actually within tolerance
        matched_det = [r for r, c in zip(row_ind, col_ind) if cost[r, c] < LARGE]
        matched_ref = [c for r, c in zip(row_ind, col_ind) if cost[r, c] < LARGE]

        if not matched_det:
            return {"combined": 0.0, "peak_overlap": 0.0, "intensity_sim": 0.5}

        # Peak overlap = harmonic mean of detection coverage and reference coverage
        det_cov = len(matched_det) / len(det_vals)
        ref_cov = len(matched_ref) / len(ref_vals)
        peak_overlap = 2 * det_cov * ref_cov / (det_cov + ref_cov + 1e-9)

        # Intensity cosine similarity on matched pairs
        intensity_sim = 0.5  # neutral if no intensity data
        if ref_ints and len(ref_ints) == len(ref_2t):
            dv_vec = np.array([detected_ints[i] for i in matched_det], dtype=float)
            rv_vec = np.array([ref_ints[j]      for j in matched_ref], dtype=float)
            nd, nr = np.linalg.norm(dv_vec), np.linalg.norm(rv_vec)
            if nd > 0 and nr > 0:
                intensity_sim = float(np.clip(np.dot(dv_vec, rv_vec) / (nd * nr), 0, 1))

        combined = 0.7 * peak_overlap + 0.3 * intensity_sim
        return {
            "combined":      round(combined,      4),
            "peak_overlap":  round(peak_overlap,  4),
            "intensity_sim": round(intensity_sim, 4),
            "matched_peaks": len(matched_det),
            "det_coverage":  round(det_cov,       4),
            "ref_coverage":  round(ref_cov,       4),
        }

    # ─────────────────────────────────────────────────────────
    #  PUBLIC API
    # ─────────────────────────────────────────────────────────
    def search(self,
               detected_peaks: list,
               detected_intensities: list = None,
               query_wavelength_A: float = 1.54056,
               elements: list = None,
               compositions: list = None,
               facility: str = None,
               simulated: bool = None,
               top_k: int = 10,
               min_score: float = 0.35) -> list:
        """
        Two-stage search:
          Stage 1: metadata filter → shortlist
          Stage 2: peak-match shortlisted files

        Args:
            detected_peaks:       list of 2theta values from tool_detect_peaks
            detected_intensities: list of raw intensities (optional, improves scoring)
            query_wavelength_A:   wavelength of the query data (default Cu Ka)
            elements:             element filter list e.g. ['Pb', 'I']
            compositions:         composition filter e.g. ['PbI2']
            facility:             facility filter e.g. 'EMPA'
            simulated:            True/False/None filter
            top_k:                max results to return
            min_score:            minimum combined score threshold

        Returns:
            list of dicts sorted by score descending
        """
        if not detected_peaks:
            return []

        detected_peaks = sorted(detected_peaks)
        det_min, det_max = min(detected_peaks), max(detected_peaks)

        # Normalize detected intensities 0–100
        if detected_intensities:
            max_i = max(detected_intensities) or 1.0
            detected_intensities = [v / max_i * 100 for v in detected_intensities]

        # ── Stage 1: metadata filter ──────────────────────────
        candidates = self._metadata_filter(
            detected_min=det_min,
            detected_max=det_max,
            elements=elements,
            compositions=compositions,
            facility=facility,
            simulated=simulated,
        )

        if not candidates:
            return []

        # ── Stage 2: peak matching ────────────────────────────
        results = []
        for record in candidates:
            filepath = record.get("filepath", "")
            
            # Check for pre-computed peaks in the index
            if "peaks" in record and "peak_ints" in record:
                ref_2t   = record["peaks"]
                ref_ints = record["peak_ints"]
            else:
                if not filepath or not os.path.exists(filepath):
                    continue
                ref_2t, ref_ints = self._extract_peaks(filepath)

            if not ref_2t:
                continue

            ref_wl = float(record.get("wavelength_A", 1.54056))
            score = self._peak_score(
                detected_peaks, detected_intensities or [],
                ref_2t, ref_ints,
                ref_wavelength_A=ref_wl,
                query_wavelength_A=query_wavelength_A,
            )

            if score["combined"] >= min_score:
                results.append({
                    **score,
                    "facility":    record.get("facility", "unknown"),
                    "composition": ", ".join(record.get("compositions", [])) or "unknown",
                    "elements":    record.get("elements", []),
                    "spacegroups": record.get("spacegroups", []),
                    "wavelength_A": ref_wl,
                    "n_points":    record.get("n_points", 0),
                    "is_simulated": record.get("is_simulated"),
                    "institution": record.get("institution", ""),
                    "filepath":    filepath,
                })

        results.sort(key=lambda x: x["combined"], reverse=True)
        return results[:top_k]

    def format_results(self, results: list) -> str:
        """Format search results for LLM consumption."""
        if not results:
            return "[RESULT] No OPXRD matches found above score threshold."

        out = f"OPXRD Pattern Matches (top {len(results)}):\n"
        out += "─" * 50 + "\n"
        for i, r in enumerate(results, 1):
            out += (
                f"\n  Rank {i}\n"
                f"    Score         : {r['combined']:.3f}  "
                f"(peak_overlap={r['peak_overlap']:.3f}, intensity_sim={r['intensity_sim']:.3f})\n"
                f"    Composition   : {r['composition']}\n"
                f"    Elements      : {', '.join(r['elements']) or '—'}\n"
                f"    Space groups  : {', '.join(r['spacegroups']) or '—'}\n"
                f"    Facility      : {r['facility']}\n"
                f"    Matched peaks : {r['matched_peaks']} "
                f"(det coverage={r['det_coverage']:.0%}, ref coverage={r['ref_coverage']:.0%})\n"
                f"    Simulated     : {r['is_simulated']}\n"
                f"    Filepath      : {r['filepath']}\n"
            )
        return out