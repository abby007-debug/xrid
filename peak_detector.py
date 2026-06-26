import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d


def load_xrd_data(filepath):
    """
    Supports .csv, .xy, .txt formats.
    Assumes two columns: 2theta, intensity
    """
    try:
        # Try comma-separated first
        data = pd.read_csv(filepath, comment='#')
    except Exception:
        # Fallback: space/tab separated
        data = pd.read_csv(filepath, sep=r'\s+', comment='#', header=None)

    # Rename columns regardless of original names
    data.columns = ['two_theta', 'intensity']
    return data['two_theta'].values, data['intensity'].values


def smooth_data(intensity, sigma=2):
    """
    Gaussian smoothing to reduce noise before peak detection.
    sigma: higher = more smoothing
    """
    return gaussian_filter1d(intensity, sigma=sigma)


def detect_peaks(two_theta, intensity, prominence=500, min_distance=10):
    """
    Main peak detection function.

    prominence: minimum height above surroundings (tune this for your data)
    min_distance: minimum gap between peaks (in data points)
    """
    smoothed = smooth_data(intensity)

    peaks, properties = find_peaks(
        smoothed,
        prominence=prominence,
        distance=min_distance
    )

    peak_positions = two_theta[peaks]       # 2theta values of peaks
    peak_intensities = intensity[peaks]     # raw intensities at those positions

    return peaks, peak_positions, peak_intensities, properties


def print_results(peak_positions, peak_intensities):
    print("\n===== Detected XRD Peaks =====")
    print(f"{'#':<5} {'2θ (deg)':<15} {'Intensity':<15}")
    print("-" * 35)
    for i, (pos, intensity) in enumerate(zip(peak_positions, peak_intensities)):
        print(f"{i+1:<5} {pos:<15.3f} {intensity:<15.1f}")
    print(f"\nTotal peaks found: {len(peak_positions)}")


def plot_xrd(two_theta, intensity, peaks, peak_positions, peak_intensities):
    smoothed = smooth_data(intensity)

    fig, ax = plt.subplots(figsize=(12, 5))

    # Raw data
    ax.plot(two_theta, intensity, color='lightsteelblue', linewidth=0.8,
            label='Raw data', alpha=0.7)

    # Smoothed data
    ax.plot(two_theta, smoothed, color='steelblue', linewidth=1.2,
            label='Smoothed')

    # Peak markers
    ax.plot(peak_positions, peak_intensities, 'rv', markersize=10,
            label=f'Peaks ({len(peaks)} found)', zorder=5)

    # Annotate each peak with its 2theta value
    for pos, inten in zip(peak_positions, peak_intensities):
        ax.annotate(f'{pos:.2f}°',
                    xy=(pos, inten),
                    xytext=(0, 12),
                    textcoords='offset points',
                    ha='center',
                    fontsize=8,
                    color='darkred')

    ax.set_xlabel('2θ (degrees)', fontsize=12)
    ax.set_ylabel('Intensity (a.u.)', fontsize=12)
    ax.set_title('XRD Pattern — Peak Detection', fontsize=13)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# ─── Main ───────────────────────────────────────────────────────
if __name__ == "__main__":
    # Change this to your actual file path
    FILE = "sample_xrd.csv"

    two_theta, intensity = load_xrd_data(FILE)

    peaks, peak_positions, peak_intensities, props = detect_peaks(
        two_theta,
        intensity,
        prominence=500,   # << tune this
        min_distance=10   # << tune this
    )

    print_results(peak_positions, peak_intensities)
    plot_xrd(two_theta, intensity, peaks, peak_positions, peak_intensities)

    # run this once to generate fake ZnO-like data
    import numpy as np
    import pandas as pd

    two_theta = np.linspace(20, 80, 3000)
    intensity = np.random.normal(200, 30, len(two_theta))

    # Add fake ZnO peaks at known 2theta positions
    peaks_at = [31.7, 34.4, 36.2, 47.5, 56.6, 62.8, 67.9]
    for p in peaks_at:
        mask = np.abs(two_theta - p) < 0.5
        intensity[mask] += np.random.normal(3000, 100) * np.exp(
            -0.5 * ((two_theta[mask] - p) / 0.15) ** 2
        )

    pd.DataFrame({'2theta': two_theta, 'intensity': intensity}).to_csv('sample_xrd.csv', index=False)
    print("sample_xrd.csv created!")