# Fairness Audit of Credit Risk Models
**Author:** Mangali Sai Krishna (IEEE SSIT Vice-Chairman)

## Objective
To analyze the societal implications of algorithmic bias in financial systems using Logistic Regression and Neural Networks on the German Credit Dataset.

## Tech Stack
- Python (AIML Environment)
- AIF360 (Fairness Metrics)
- Scikit-Learn (Modeling)

## Usage
1. Configure your AIML Environment (conda) and install dependencies: `pip install -r requirements.txt`
2. Run Exploratory Bias Audit Notebook: `jupyter notebook notebooks/01_Exploratory_Bias_Audit.ipynb`
3. Run Initial AIF360 Audit: `python src/initial_audit.py`
4. Train Models and Generate Fairness Report: `python src/train_model.py`

## Results
- **Logistic Regression baseline**: 71.00% accuracy, Disparate Impact Ratio: ~0.95
- **Neural Network (MLP)**: 73.50% accuracy, Disparate Impact Ratio: ~0.84

Both models display varying levels of fairness, indicating a bias ("Youth Penalty") against the unprivileged group (<25 years old). For detailed model outputs, check `reports/model_results.txt`.