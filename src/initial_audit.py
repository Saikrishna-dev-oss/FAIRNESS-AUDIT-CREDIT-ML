from data_loader import load_german_data
from aif360.metrics import BinaryLabelDatasetMetric

# 1. Load the dataset (using the loader we built)
dataset, df = load_german_data()

# 2. Defining the groups as list of dicts (AIF360 standard)
privileged_groups = [{'age_cat': 1}]
unprivileged_groups = [{'age_cat': 0}]

# 3.The metric calculator
metric_orig = BinaryLabelDatasetMetric(
    dataset, 
    unprivileged_groups=unprivileged_groups,
    privileged_groups=privileged_groups
)

# 4. Extract the key numbers for paper
spd = metric_orig.statistical_parity_difference()
disparate_impact = metric_orig.disparate_impact()

print("--- SSIT INITIAL BIAS AUDIT RESULTS ---")
print(f"Statistical Parity Difference: {spd:.4f}")
print(f"Disparate Impact Ratio: {disparate_impact:.4f}")

if spd < -0.1:
    print("\nCONCLUSION: Significant bias detected against the unprivileged group.")
else:
    print("\nCONCLUSION: The dataset is within acceptable fairness limits.")