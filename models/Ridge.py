# ridge_classifier.py
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
#from RollingWindow import generate_rolling_window
from sklearn.impute import SimpleImputer


import optuna
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, make_scorer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
def train_ridge_classifier(X, y, test_size=0.2, random_state=42, stratify=True, n_trials=30):
    stratify_param = y if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_param
    )

    trial_scores = []

    def objective(trial):
        model = LogisticRegression(
            penalty="l2",
            solver=trial.suggest_categorical("solver", ["lbfgs", "liblinear", "saga"]),
            C=trial.suggest_loguniform("C", 1e-4, 10.0),
            max_iter=5000,
            class_weight="balanced",
            random_state=random_state
        )
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
        score = cross_val_score(model, X_train, y_train, cv=cv,
                                scoring=make_scorer(f1_score)).mean()
        trial_scores.append({"params": trial.params, "score": score})
        return score

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params
    model = LogisticRegression(
        penalty="l2", max_iter=5000, class_weight="balanced",
        random_state=random_state, **best_params
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return {
        "model": model, "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "y_pred": y_pred, "y_prob": y_prob,
        "f1": f1_score(y_test, y_pred),
        "accuracy": accuracy_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "features": X.columns.tolist() if hasattr(X, "columns") else [f"f{i}" for i in range(X.shape[1])],
        "best_params": best_params,
        "trial_scores": trial_scores   # <--- added
    }


if __name__ == "__main__":
    results = train_ridge_classifier("features/features_daily.csv", "features/features_static.csv")
    print(f"F1: {results['f1']:.3f}, Accuracy: {results['accuracy']:.3f}")
    print("Confusion Matrix:\n", results['confusion_matrix'])
