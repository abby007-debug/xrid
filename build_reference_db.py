import json
import numpy as np
from pathlib import Path


class OPXRDMatcher:

    def __init__(self, index_file):
        with open(index_file, "r", encoding="utf8") as f:
            self.db = json.load(f)

    def similarity_score(self, unknown_peaks, reference_peaks, tolerance=0.5):

        matches = 0

        for p in unknown_peaks:
            for r in reference_peaks:
                if abs(p - r) <= tolerance:
                    matches += 1
                    break

        if len(reference_peaks) == 0:
            return 0

        return matches / len(reference_peaks)

    def search(self, unknown_peaks, top_k=10):

        results = []

        for sample in self.db:

            ref_peaks = sample.get("peaks", [])

            score = self.similarity_score(
                unknown_peaks,
                ref_peaks
            )

            if score > 0:
                results.append({
                    "score": score,
                    "sample": sample
                })

        results.sort(
            key=lambda x: x["score"],
            reverse=True
        )

        return results[:top_k]