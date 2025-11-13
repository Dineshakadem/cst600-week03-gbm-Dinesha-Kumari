import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    RocCurveDisplay,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

def train_and_evaluate(X_train, X_test, y_train, y_test, save_path="figures/"):
    # Initialize model
    gbm = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=3,
        subsample=0.8,
        random_state=42,
        validation_fraction=0.1,
        n_iter_no_change=10
    )

    # Fit model
    gbm.fit(X_train, y_train)
    print("Model trained successfully.")

    # Predictions
    y_pred = gbm.predict(X_test)
    y_prob = gbm.predict_proba(X_test)[:, 1]

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)

    print(f"\nTest Set Metrics:")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "confusion_matrix.png"))
    plt.show()

    # ROC curve
    RocCurveDisplay.from_predictions(y_test, y_prob)
    plt.title("ROC Curve")
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "roc_curve.png"))
    plt.show()

    # Cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(gbm, X_train, y_train, cv=skf, scoring="roc_auc")
    print(f"\n5-Fold CV ROC-AUC Scores: {cv_scores}")
    print(f"Mean CV ROC-AUC: {np.mean(cv_scores):.4f}")

    # Feature importance
    importances = gbm.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    top_features = np.array(X_train.columns)[sorted_idx][:10]

    plt.figure(figsize=(8, 5))
    sns.barplot(x=importances[sorted_idx][:10], y=top_features)
    plt.title("Top 10 Feature Importances")
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "feature_importance.png"))
    plt.show()
