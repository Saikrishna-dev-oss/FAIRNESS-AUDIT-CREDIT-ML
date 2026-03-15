import pandas as pd
import numpy as np


def load_german_data(filepath):
    """
    Loads the German Credit Dataset and maps columns to readable names.
    Includes the critical 'age_cat' for fairness auditing.
    """
    # Column names based on UCI Statlog documentation
    
    columns = [
        'check_account', 'duration', 'credit_history', 'purpose', 'amount',
        'savings', 'employment', 'inst_rate', 'personal_status', 'other_debtors',
        'residence_since', 'property', 'age', 'other_inst', 'housing',
        'num_credits', 'job', 'num_liable', 'telephone', 'foreign_worker', 'credit_risk'
    ]
    
    # Read data (space separated)
    df = pd.read_csv(filepath, sep=' ', header=None, names=columns)
    
    # Map target: 1 = Good, 2 = Bad -> We convert to 1 = Good, 0 = Bad for standard ML
    df['credit_risk'] = df['credit_risk'].map({1: 1, 2: 0})
    
    # CRITICAL: Create the Protected Attribute Column
    # Threshold = 25 is standard for this dataset audit.

    df['age_cat'] = np.where(df['age'] >= 25, 1, 0) # 1 = Privileged, 0 = Unprivileged
    
    return df

if __name__ == "__main__":
    # Test the loader
    try:
        data = load_german_data('/home/krishna/Fairness-Audit-Credit-ML/data/german.data')
        print(f"Data Loaded: {data.shape}")
        print(f"Age Distribution:\n{data['age_cat'].value_counts()}")
    except FileNotFoundError:
        print("The File is unavailable or the path is not correct! Check your Folder Structure")