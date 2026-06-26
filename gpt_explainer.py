# Phase 2: GPT explains the XRD results in plain language
# Requires: pip install openai

from openai import OpenAI


def explain_with_gpt(peak_positions, phase_matches, avg_size, api_key):
    client = OpenAI(api_key=api_key)

    # Build context for GPT
    best_match = phase_matches[0] if phase_matches else None

    prompt = f"""
You are an expert materials scientist specializing in X-ray diffraction (XRD) analysis.

Analyze the following XRD results and explain them clearly:

Detected peaks (2θ degrees): {peak_positions}

Best phase match: {best_match['phase'] if best_match else 'Unknown'}
Match confidence: {best_match['match_percent'] if best_match else 'N/A'}%
Space group: {best_match['space_group'] if best_match else 'N/A'}
Lattice parameters: a={best_match['lattice_a'] if best_match else 'N/A'} nm, c={best_match['lattice_c'] if best_match else 'N/A'} nm

Average crystallite size (Scherrer): {avg_size:.2f} nm

Please provide:
1. What material this likely is and why
2. What the crystal structure means physically
3. What the crystallite size tells us about the material
4. Any notable observations about the peak pattern
5. Suggested applications for this material

Keep the explanation clear enough for a materials engineering student.
"""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are an expert XRD analyst and materials scientist."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.4
    )

    explanation = response.choices[0].message.content
    return explanation


def print_gpt_explanation(explanation):
    print("\n===== GPT Analysis =====")
    print(explanation)
    print("=" * 40)