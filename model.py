"""Train two classifiers and evaluate malignant cases as the positive class."""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve)


def evaluate_models():
    data = load_breast_cancer()
    # Original dataset: 0 = malignant, 1 = benign. Reverse for evaluation.
    y = (data.target == 0).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, y, test_size=0.2, stratify=y, random_state=42)
    models = {
        'Logistic Regression': make_pipeline(
            StandardScaler(), LogisticRegression(class_weight='balanced',
                                                  max_iter=1000, random_state=42)),
        'Random Forest': RandomForestClassifier(n_estimators=100,
                                               class_weight='balanced', random_state=42),
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probabilities)
        results[name] = {
            'Precision': precision_score(y_test, predictions, zero_division=0),
            'Recall': recall_score(y_test, predictions, zero_division=0),
            'F1-score': f1_score(y_test, predictions, zero_division=0),
            'ROC-AUC': roc_auc_score(y_test, probabilities),
            'matrix': confusion_matrix(y_test, predictions, labels=[0, 1]),
            'fpr': fpr, 'tpr': tpr,
        }
    return results


if __name__ == '__main__':
    for name, result in evaluate_models().items():
        print(name)
        for metric in ('Precision', 'Recall', 'F1-score', 'ROC-AUC'):
            print(f'  {metric}: {result[metric]:.4f}')
        print(result['matrix'])
