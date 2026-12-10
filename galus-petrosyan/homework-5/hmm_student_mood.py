"""
Hidden Markov Model (HMM): Student Mood Analysis
------------------------------------------------
Run:
    pip install pandas
    python hmm_student_mood.py

Place student_data.csv in the same folder as this script.
The script estimates initial, transition, and emission probabilities,
then scores all 8 hidden-state sequences for observations R, B, G.
"""

from pathlib import Path
from itertools import product
import pandas as pd

DATA_FILE = Path(__file__).with_name("student_data.csv")
STATES = ["H", "S"]
COLORS = ["R", "G", "B"]
OBSERVATIONS = ["R", "B", "G"]


def main():
    data = pd.read_csv(DATA_FILE)
    required = {"StudentID", "Day", "Mood", "ShirtColor"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data = data.sort_values(["StudentID", "Day"]).copy()
    if data[list(required)].isna().any().any():
        raise ValueError("Dataset contains missing values in required columns.")
    if not set(data["Mood"]).issubset(STATES):
        raise ValueError("Mood must contain only H or S.")
    if not set(data["ShirtColor"]).issubset(COLORS):
        raise ValueError("ShirtColor must contain only R, G, or B.")

    # 1. Initial probabilities: mood on each student's first recorded day.
    first_day = data.groupby("StudentID", sort=True).first()
    initial_counts = first_day["Mood"].value_counts().reindex(STATES, fill_value=0)
    pi = initial_counts / len(first_day)

    # 2. Transition probabilities: consecutive observations within each student.
    data["NextMood"] = data.groupby("StudentID")["Mood"].shift(-1)
    transitions = data.dropna(subset=["NextMood"])
    transition_counts = pd.crosstab(
        transitions["Mood"], transitions["NextMood"]
    ).reindex(index=STATES, columns=STATES, fill_value=0)
    A = transition_counts.div(transition_counts.sum(axis=1), axis=0)

    # 3. Emission probabilities: shirt color conditional on mood.
    emission_counts = pd.crosstab(
        data["Mood"], data["ShirtColor"]
    ).reindex(index=STATES, columns=COLORS, fill_value=0)
    B = emission_counts.div(emission_counts.sum(axis=1), axis=0)

    print("\n=== DATASET ===")
    print(f"Students: {data['StudentID'].nunique()}")
    print(f"Records: {len(data)}")
    print("Days per student:", data.groupby("StudentID").size().to_dict())

    print("\n=== INITIAL PROBABILITY DISTRIBUTION ===")
    print("Counts:")
    print(initial_counts.to_string())
    print("Probabilities:")
    print(pi.to_string())

    print("\n=== TRANSITION MATRIX ===")
    print("Transition counts:")
    print(transition_counts.to_string())
    print("P(next mood | current mood):")
    print(A.to_string(float_format=lambda x: f"{x:.6f}"))

    print("\n=== EMISSION MATRIX ===")
    print("Emission counts:")
    print(emission_counts.to_string())
    print("P(shirt color | mood):")
    print(B.to_string(float_format=lambda x: f"{x:.6f}"))

    # 4. Brute-force all 2^3 possible mood sequences for R, B, G.
    result_rows = []
    for sequence in product(STATES, repeat=len(OBSERVATIONS)):
        probability = pi[sequence[0]] * B.loc[sequence[0], OBSERVATIONS[0]]
        for t in range(1, len(sequence)):
            probability *= A.loc[sequence[t - 1], sequence[t]]
            probability *= B.loc[sequence[t], OBSERVATIONS[t]]
        result_rows.append({
            "Mood sequence": "-".join(sequence),
            "Joint probability": float(probability)
        })

    results = pd.DataFrame(result_rows)
    best_probability = results["Joint probability"].max()
    results["Result"] = results["Joint probability"].apply(
        lambda p: "Most likely" if p == best_probability else ""
    )

    print("\n=== ALL SEQUENCE PROBABILITIES FOR OBSERVATIONS R, B, G ===")
    print(results.to_string(
        index=False,
        formatters={"Joint probability": lambda x: f"{x:.12f}"}
    ))
    print("\nMost likely mood sequence(s):")
    print(results.loc[results["Joint probability"] == best_probability,
                      "Mood sequence"].to_string(index=False))
    print(f"Maximum joint probability: {best_probability:.12f}")

    # Save all eight sequence scores for submission/easy review.
    output_file = Path(__file__).with_name("hmm_sequence_results.csv")
    results.to_csv(output_file, index=False)
    print(f"\nSaved sequence scores to: {output_file.name}")


if __name__ == "__main__":
    main()
