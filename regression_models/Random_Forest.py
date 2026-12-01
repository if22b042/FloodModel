import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import numpy as np
from sklearn.model_selection import train_test_split

def train_rf_regressor(X, y, test_size=0.2, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = RandomForestRegressor(n_estimators=200, random_state=random_state)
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

if __name__ == "__main__":
    daily = pd.read_csv("features/features_daily.csv")
    static = pd.read_csv("features/features_static.csv")
    from models.RollingWindow import generate_rolling_window

    X, y = generate_rolling_window(daily, static, ["Rainfall","Snowmelt","Temp","Humidity"])
    X = X.fillna(0)
    print(train_rf_regressor(X, y))
