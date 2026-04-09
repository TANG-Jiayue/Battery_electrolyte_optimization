import numpy as np
import pandas as pd
import shap
from sklearn.preprocessing import MinMaxScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import  RBF, WhiteKernel
from sklearn.metrics import mean_absolute_percentage_error, mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold, train_test_split, RepeatedKFold

selected_features = ['']
performance_label  = ['task']
rkf = RepeatedKFold(n_repeats=10, n_splits=10, random_state=2024)
df = pd.read_csv('data/vanilla_round3/table_train.csv')
df = df.dropna(subset=performance_label)
df = df[selected_features+performance_label]
X = df[selected_features].values
y = df[performance_label].values

rmses = []
maes = []
mapes = []
for loo_i, (train, test) in enumerate(rkf.split(X)):
    X_train, X_test = X[train], X[test]
    # scaler = MinMaxScaler()
    # X_train = scaler.fit_transform(X_train)
    # X_test = scaler.transform(X_test)
    y_train, y_test = y[train], y[test]

    kernel = 1 * RBF() 
    noise_ker = WhiteKernel(noise_level_bounds=(0.001,0.5))
    kernel = kernel + noise_ker
    model = GaussianProcessRegressor(kernel= kernel, normalize_y=True, random_state=2024)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred)

    rmses.append(rmse)
    maes.append(mae)
    mapes.append(mape)

print(f'{np.mean(mapes)}±{np.std(mapes)} | {np.mean(rmses)}±{np.std(rmses)} | {np.mean(maes)}±{np.mean(maes)}')

kernel = 1 * RBF() 
noise_ker = WhiteKernel(noise_level_bounds=(0.001,0.5))
kernel = kernel + noise_ker
model = GaussianProcessRegressor(kernel= kernel, normalize_y=True, random_state=2024)
model.fit(X, y)
explainer= shap.Explainer(model.predict, X)
shap_values_ebm = explainer(pd.DataFrame(X, columns=selected_features))
shap.plots.beeswarm(shap_values_ebm)


