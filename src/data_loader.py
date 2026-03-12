import os
import pandas as pd
from aif360.datasets import GermanDataset

def load_german_data():
    """
    Loads the German Credit Dataset and prepares the 
    Privileged/Unprivileged groups for the SSIT Audit.
    """
    print("Initializing Data Loader...")
    
    # We define 'age' as the protected attribute for this audit.
    # Age >= 25 is 'Privileged' (Group 1), Age < 25 is 'Unprivileged' (Group 0).
    dataset = GermanDataset(
        protected_attribute_names=['age'],
        privileged_classes=[lambda x: x >= 25],
        # features_to_drop=['personal_status', 'sex'] 
    )
    
    df, _ = dataset.convert_to_dataframe()
    
    print(f"Successfully loaded {len(df)} rows.")
    return dataset, df

if __name__ == "__main__":
    ds, df = load_german_data()
    print("\n--- Initial Social Audit (Age) ---")
    print(df['age'].value_counts())