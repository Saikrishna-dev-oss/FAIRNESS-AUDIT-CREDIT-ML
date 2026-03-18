import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from data_loader import load_german_data
from fairlearn.metrics import MetricFrame, selection_rate

def main():
    # Load dataset
    dataset, df = load_german_data()
    
    # Preprocess
    X = df.drop(['credit_risk', 'age', 'age_cat'], axis=1)
    y = df['credit_risk']
    
    X_encoded = pd.get_dummies(X, drop_first=True)
    
    X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42, stratify=y)
    
    scalar = StandardScaler()
    X_train_scaled = scalar.fit_transform(X_train)
    X_test_scaled = scalar.transform(X_test)
    
    # Train Logistic Regression
    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train_scaled, y_train)
    lr_predict = lr_model.predict(X_test_scaled)
    lr_accuracy = accuracy_score(y_test, lr_predict)
    
    # Train Neural Network
    mlp_model = MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42)
    mlp_model.fit(X_train_scaled, y_train)
    mlp_predict = mlp_model.predict(X_test_scaled)
    mlp_accuracy = accuracy_score(y_test, mlp_predict)
    
    # Evaluate Fairness
    test_results = df.loc[X_test.index].copy()
    test_results['lr_predict'] = lr_predict
    test_results['mlp_predict'] = mlp_predict
    
    lr_selection_rates = test_results.groupby('age_cat')['lr_predict'].mean()
    lr_dir = lr_selection_rates[0] / lr_selection_rates[1]
    
    mlp_selection_rates = test_results.groupby('age_cat')['mlp_predict'].mean()
    mlp_dir = mlp_selection_rates[0] / mlp_selection_rates[1]
    
    # Generate Report
    metrics = {'accuracy': accuracy_score, 'selection_rate': selection_rate}
    
    mf_lr = MetricFrame(metrics=metrics, y_true=y_test, y_pred=lr_predict, sensitive_features=test_results['age_cat'])
    mf_mlp = MetricFrame(metrics=metrics, y_true=y_test, y_pred=mlp_predict, sensitive_features=test_results['age_cat'])

    # 6. Generate FULL Report Content (Build the string first)
    report_content = f"""--- Model Performance & Fairness Report ---

Logistic Regression:
Accuracy: {lr_accuracy:.2%}
Approval Rate (Privileged > 25): {lr_selection_rates[1]:.2%}
Approval Rate (Unprivileged < 25): {lr_selection_rates[0]:.2%}
Disparate Impact Ratio: {lr_dir:.4f}

Neural Network (MLP):
Accuracy: {mlp_accuracy:.2%}
Approval Rate (Privileged > 25): {mlp_selection_rates[1]:.2%}
Approval Rate (Unprivileged < 25): {mlp_selection_rates[0]:.2%}
Disparate Impact Ratio: {mlp_dir:.4f}

Both models exhibit variations in fairness. The Neural Network has a DIR of {mlp_dir:.4f} compared to Logistic Regression's {lr_dir:.4f}.

--- Fairlearn Disaggregated Audit ---
Logistic Regression Group Metrics:
{mf_lr.by_group}

MLP Group Metrics:
{mf_mlp.by_group}

Demographic Parity Difference (LR): {mf_lr.difference(method='between_groups')['selection_rate']:.4f}
Demographic Parity Difference (MLP): {mf_mlp.difference(method='between_groups')['selection_rate']:.4f}

"""

    report_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'reports')
    os.makedirs(report_dir, exist_ok=True)
    report_path = os.path.join(report_dir, 'model_results.txt')
    
    with open(report_path, 'w') as f:
        f.write(report_content)
        
    print(f"Results saved to {report_path}")
    print(report_content)

if __name__ == "__main__":
    main()
