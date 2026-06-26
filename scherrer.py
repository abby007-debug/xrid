import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d


def compute_fwhm(two_theta, intensity, peak_index):
    """
    Calculates Full Width at Half Maximum (FWHM) for a given peak.
    peak_index: index in the two_theta/intensity arrays
    """
    peak_intensity = intensity[peak_index]
    half_max = peak_intensity / 2.0

    # Search left of peak
    left = peak_index
    while left > 0 and intensity[left] > half_max:
        left -= 1

    # Search right of peak
    right = peak_index
    while right < len(intensity) - 1 and intensity[right] > half_max:
        right += 1

    fwhm_deg = two_theta[right] - two_theta[left]
    return fwhm_deg


def scherrer_size(fwhm_deg, two_theta_deg, wavelength=0.15406, K=0.9):
    """
    Scherrer equation: D = K*lambda / (beta * cos(theta))

    fwhm_deg     : FWHM in degrees
    two_theta_deg: peak position in degrees (2theta)
    wavelength   : X-ray wavelength in nm (Cu Kalpha = 0.15406 nm)
    K            : shape factor (0.9 for spherical crystallites)

    Returns crystallite size D in nanometers.
    """
    beta = np.radians(fwhm_deg)           # convert FWHM to radians
    theta = np.radians(two_theta_deg / 2) # 2theta -> theta in radians
    D = (K * wavelength) / (beta * np.cos(theta))
    return D


def calculate_all_sizes(two_theta, intensity, peak_indices, peak_positions):
    """
    Runs Scherrer for every detected peak and returns results as a list of dicts.
    """
    results = []
    smoothed = gaussian_filter1d(intensity, sigma=2)

    for idx, pos in zip(peak_indices, peak_positions):
        fwhm = compute_fwhm(two_theta, smoothed, idx)
        size = scherrer_size(fwhm, pos)
        results.append({
            'two_theta': round(pos, 3),
            'fwhm_deg': round(fwhm, 4),
            'crystallite_size_nm': round(size, 2)
        })

    return results


def print_scherrer_results(results):
    print("\n===== Scherrer Analysis =====")
    print(f"{'#':<5} {'2θ':<12} {'FWHM (°)':<14} {'Size (nm)':<12}")
    print("-" * 43)
    for i, r in enumerate(results):
        print(f"{i+1:<5} {r['two_theta']:<12} {r['fwhm_deg']:<14} {r['crystallite_size_nm']:<12}")

    avg_size = sum(r['crystallite_size_nm'] for r in results) / len(results)
    print(f"\nAverage crystallite size: {avg_size:.2f} nm")
    return avg_size