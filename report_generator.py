from datetime import datetime


def generate_report(peak_positions, scherrer_results, phase_matches, avg_size, output_file="xrd_report.txt"):
    lines = []
    lines.append("=" * 55)
    lines.append("         XRD ANALYSIS REPORT")
    lines.append(f"         Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 55)

    # Detected peaks
    lines.append("\n[1] DETECTED PEAKS")
    lines.append(f"    Total peaks found: {len(peak_positions)}")
    for i, pos in enumerate(peak_positions):
        lines.append(f"    Peak {i+1}: 2θ = {pos:.3f}°")

    # Scherrer
    lines.append("\n[2] SCHERRER ANALYSIS (Crystallite Size)")
    lines.append(f"    Wavelength: 0.15406 nm (Cu Kα)")
    lines.append(f"    Shape factor K: 0.9")
    for r in scherrer_results:
        lines.append(f"    2θ={r['two_theta']}° | FWHM={r['fwhm_deg']}° | D={r['crystallite_size_nm']} nm")
    lines.append(f"    Average size: {avg_size:.2f} nm")

    # Phase match
    lines.append("\n[3] PHASE IDENTIFICATION")
    if phase_matches:
        best = phase_matches[0]
        lines.append(f"    Best match : {best['phase']}")
        lines.append(f"    Confidence : {best['match_percent']}%")
        lines.append(f"    Space group: {best['space_group']}")
        lines.append(f"    Lattice a  : {best['lattice_a']} nm")
        if best['lattice_c']:
            lines.append(f"    Lattice c  : {best['lattice_c']} nm")
        lines.append(f"    Reference  : {best['reference']}")
    else:
        lines.append("    No match found in database.")

    lines.append("\n" + "=" * 55)

    report_text = "\n".join(lines)
    print(report_text)

    with open(output_file, 'w') as f:
        f.write(report_text)

    print(f"\nReport saved to: {output_file}")
    return report_text