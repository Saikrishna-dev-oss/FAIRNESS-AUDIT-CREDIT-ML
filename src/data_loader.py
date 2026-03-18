import pandas as pd
import numpy as np
import os
from aif360.datasets import BinaryLabelDataset


def load_german_data(filepath=None):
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
    
    if filepath is None:
        # Default to the data directory in the project root
        filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'german.data')
        
    # Read data (space separated)
    df = pd.read_csv(filepath, sep=' ', header=None, names=columns)
    
    # Map target: 1 = Good, 2 = Bad -> We convert to 1 = Good, 0 = Bad for standard ML
    df['credit_risk'] = df['credit_risk'].map({1: 1, 2: 0})
    
    # CRITICAL: Create the Protected Attribute Column
    # Threshold = 25 is standard for this dataset audit.

    df['age_cat'] = np.where(df['age'] >= 25, 1, 0) # 1 = Privileged, 0 = Unprivileged
    
    # One-hot encode categorical variables for AIF360 compatibility
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True).astype(float)
    
    # Create AIF360 BinaryLabelDataset
    dataset = BinaryLabelDataset(
        df=df_encoded,
        label_names=['credit_risk'],
        protected_attribute_names=['age_cat'],
        favorable_label=1,
        unfavorable_label=0
    )
    
    return dataset, df

if __name__ == "__main__":
    # Test the loader
    try:
        dataset, data = load_german_data('/home/krishna/Fairness-Audit-Credit-ML/data/german.data')
        print(f"Data Loaded: {data.shape}")
        print(f"Age Distribution:\n{data['age_cat'].value_counts()}")
        print(f"Dataset Features: {dataset.features.shape}")
    except FileNotFoundError:
        print("The File is unavailable or the path is not correct! Check your Folder Structure")