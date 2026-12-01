
import pandas as pd
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
#from RollingWindow import generate_rolling_window
from sklearn.impute import SimpleImputer
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
import optuna
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, make_scorer
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
def train_gpc_classifier(X, y, test_size=0.2, random_state=42, stratify=True, n_trials=30):
    stratify_param = y if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_param
    )

    trial_scores = []

    def objective(trial):
        kernel = C(trial.suggest_uniform("constant_value", 0.1, 5.0)) * \
                 RBF(trial.suggest_uniform("length_scale", 0.1, 10.0))
        model = GaussianProcessClassifier(kernel=kernel, random_state=random_state)
        cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=random_state)
        score = cross_val_score(model, X_train, y_train, cv=cv,
                                scoring=make_scorer(f1_score), n_jobs=-1).mean()
        trial_scores.append({"params": trial.params, "score": score})
        return score

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    best_params = study.best_params

    kernel = C(best_params["constant_value"]) * RBF(best_params["length_scale"])
    model = GaussianProcessClassifier(kernel=kernel, random_state=random_state)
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
        "trial_scores": trial_scores
    }
if __name__ == "__main__":
    results = train_gpc_classifier("features/features_daily.csv", "features/features_static.csv")
    print(f"F1: {results['f1']:.3f}, Accuracy: {results['accuracy']:.3f}")
    print("Confusion Matrix:\n", results['confusion_matrix'])
