import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import numpy as np
from sklearn.model_selection import train_test_split

def train_gpr_regressor(X, y, test_size=0.2, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    kernel = C(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0)
    model = GaussianProcessRegressor(kernel=kernel, alpha=1e-2, random_state=random_state)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    results = {
        "model": model,
        "features": X.columns.tolist(),
        "y_test": y_test,
        "y_pred": y_pred,
        "r2": r2_score(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        "mae": mean_absolute_error(y_test, y_pred)
    }
    return results
