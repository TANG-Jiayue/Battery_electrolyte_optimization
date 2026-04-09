import gc
import random
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.svm import SVR
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sklearn.ensemble import RandomForestRegressor
from fttransformer.model import FTTransformer
from tabpfn import TabPFNRegressor
from tabicl import TabICLRegressor
import warnings
warnings.filterwarnings("ignore")
import logging
logging.getLogger("analytics").setLevel(logging.CRITICAL)
logging.getLogger("fttransformer").setLevel(logging.WARNING)
logging.getLogger("fttransformer.model").setLevel(logging.WARNING)
try:
    from loguru import logger
    logger.disable("fttransformer")
except ImportError:
    pass


class BayesianLinear(nn.Module):
    def __init__(self, in_features, out_features, prior_sigma=1.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.prior_sigma = prior_sigma

        self.weight_mu = nn.Parameter(torch.Tensor(out_features, in_features).uniform_(-0.2, 0.2))
        self.weight_rho = nn.Parameter(torch.Tensor(out_features, in_features).uniform_(-5.0, -4.0))

        self.bias_mu = nn.Parameter(torch.Tensor(out_features).uniform_(-0.2, 0.2))
        self.bias_rho = nn.Parameter(torch.Tensor(out_features).uniform_(-5.0, -4.0))

    def forward(self, x):
        weight_sigma = torch.log1p(torch.exp(self.weight_rho))
        bias_sigma = torch.log1p(torch.exp(self.bias_rho))

        weight_eps = torch.randn_like(self.weight_mu)
        bias_eps = torch.randn_like(self.bias_mu)

        weight = self.weight_mu + weight_sigma * weight_eps
        bias = self.bias_mu + bias_sigma * bias_eps

        return F.linear(x, weight, bias)

    def kl_loss(self):
        weight_sigma = torch.log1p(torch.exp(self.weight_rho))
        bias_sigma = torch.log1p(torch.exp(self.bias_rho))

        prior_var = self.prior_sigma ** 2
        weight_var = weight_sigma ** 2
        bias_var = bias_sigma ** 2

        log_prior_sigma = torch.log(torch.tensor(self.prior_sigma, device=self.weight_mu.device))

        kl_weight = 0.5 * torch.sum(
            (weight_var + self.weight_mu ** 2) / prior_var
            - 1.0
            + 2.0 * log_prior_sigma
            - 2.0 * torch.log(weight_sigma)
        )

        kl_bias = 0.5 * torch.sum(
            (bias_var + self.bias_mu ** 2) / prior_var
            - 1.0
            + 2.0 * log_prior_sigma
            - 2.0 * torch.log(bias_sigma)
        )

        return kl_weight + kl_bias


# =========================
# 2. BNN Regressor
# =========================
class BNNRegressor(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=64, prior_sigma=1.0):
        super().__init__()
        self.b1 = BayesianLinear(input_dim, hidden_dim, prior_sigma=prior_sigma)
        self.b2 = BayesianLinear(hidden_dim, hidden_dim, prior_sigma=prior_sigma)
        self.b3 = BayesianLinear(hidden_dim, 1, prior_sigma=prior_sigma)

    def forward(self, x):
        x = self.b1(x)
        x = F.relu(x)
        x = self.b2(x)
        x = F.relu(x)
        x = self.b3(x)
        return x

    def kl_loss(self):
        return self.b1.kl_loss() + self.b2.kl_loss() + self.b3.kl_loss()


# =========================
# 3. Loss function
# =========================
def bnn_loss_fn(pred, target, model, beta):
    mse = F.mse_loss(pred, target)
    kl = model.kl_loss()
    loss = mse + beta * kl
    return loss, mse, kl


# =========================
# 4. MC prediction
# =========================
def bnn_predict_mc(model, x, mc_samples=100):
    model.eval()
    preds = []

    with torch.no_grad():
        for _ in range(mc_samples):
            pred = model(x)
            preds.append(pred.unsqueeze(0))

    preds = torch.cat(preds, dim=0)   # [mc_samples, batch, 1]
    pred_mean = preds.mean(dim=0)     # [batch, 1]
    pred_std = preds.std(dim=0)       # [batch, 1]
    return pred_mean, pred_std


def run_bnn_random_subset_loocv(
    X,
    y,
    device="cpu",
    epochs=300,
    hidden_dim=64,
    prior_sigma=1.0,
    mc_samples=100,
    random_state=42,
    n_min=10,
    n_max=26,
    repeat_times=20,
    scale_X=True, 
    scale_y=True
):
    X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(y, dtype=torch.float32, device=device).reshape(-1, 1)

    total_samples = len(X)
    max_allowed_n = total_samples - 1
    
    if n_max > max_allowed_n:
        raise ValueError(f"Because a leave-one-out test is required, n_max({n_max}) cannot be greater than {max_allowed_n}.")

    results = []

    for n in range(n_min, n_max + 1):
        mae_repeat_list, rmse_repeat_list, uncertainty_repeat_list = [], [], []
        repeat_details = []

        for rep in range(repeat_times):
            pred_list, true_list, uncertainty_list = [], [], []
            train_indices_history = [] 

            for test_idx in range(total_samples):
                pool_indices = np.delete(np.arange(total_samples), test_idx)

                fold_seed = random_state * 10000 + rep * 1000 + test_idx

                if n == max_allowed_n:
                    train_indices = pool_indices
                else:
                    rng = np.random.default_rng(fold_seed)
                    train_indices = rng.choice(pool_indices, size=n, replace=False)

                train_indices_history.append(train_indices.tolist())

                X_train_cont = X_tensor[train_indices]
                y_train_s = y_tensor[train_indices]
                X_test_cont  = X_tensor[test_idx:test_idx+1]
                y_test_real = y_tensor[test_idx:test_idx+1]

                torch.manual_seed(fold_seed)

                if scale_X:
                    mu_X = X_train_cont.mean(dim=0, keepdim=True)
                    std_X = X_train_cont.std(dim=0, unbiased=False, keepdim=True)
                    std_X[std_X == 0] = 1.0
                    X_train_s = (X_train_cont - mu_X) / std_X
                    X_test_s = (X_test_cont - mu_X) / std_X
                else:
                    X_train_s, X_test_s = X_train_cont, X_test_cont

                if scale_y:
                    mu_y = y_train_s.mean(dim=0, keepdim=True)
                    std_y = y_train_s.std(dim=0, unbiased=False, keepdim=True)
                    std_y[std_y == 0] = 1.0
                    y_train_s = (y_train_s - mu_y) / std_y

                model = BNNRegressor(
                    input_dim=X_train_s.shape[1],
                    hidden_dim=hidden_dim,
                    prior_sigma=prior_sigma
                ).to(device)

                optimizer = torch.optim.AdamW(
                    model.parameters(),
                    lr=1e-3,
                    weight_decay=1e-4
                )

                model.train()
                for epoch in range(epochs):
                    optimizer.zero_grad(set_to_none=True)

                    output = model(X_train_s)
                    if output.ndim == 1:
                        output = output.unsqueeze(1)

                    beta = 1.0 / X_train_s.shape[0]

                    loss, mse_train, kl_train = bnn_loss_fn(
                        output,
                        y_train_s,
                        model,
                        beta=beta
                    )
                    loss.backward()
                    optimizer.step()

                pred_s_mean, pred_s_std = bnn_predict_mc(
                    model,
                    X_test_s,
                    mc_samples=mc_samples
                )

                if scale_y:
                    pred_tensor = pred_s_mean * std_y + mu_y
                    pred_std_tensor = pred_s_std * std_y
                else:
                    pred_tensor = pred_s_mean
                    pred_std_tensor = pred_s_std

                pred_list.append(float(pred_tensor.item()))
                true_list.append(float(y_test_real.item()))
                uncertainty_list.append(float(pred_std_tensor.item()))

                del model, optimizer, loss, output
                del X_train_cont, y_train_s, X_test_cont, X_train_s, X_test_s
                
            gc.collect()

            pred_arr = np.array(pred_list, dtype=np.float64)
            true_arr = np.array(true_list, dtype=np.float64)
            unc_arr = np.array(uncertainty_list, dtype=np.float64)

            mae_once = float(mean_absolute_error(true_arr, pred_arr))
            rmse_once = float(np.sqrt(mean_squared_error(true_arr, pred_arr)))
            unc_mean_once = float(np.mean(unc_arr))

            mae_repeat_list.append(mae_once)
            rmse_repeat_list.append(rmse_once)
            uncertainty_repeat_list.append(unc_mean_once)

            repeat_details.append({
                "repeat_id": rep + 1,
                "mae_once": mae_once,
                "rmse_once": rmse_once,
                "uncertainty_mean_once": unc_mean_once,
                "pred_list": pred_list,
                "true_list": true_list,
                "uncertainty_list": uncertainty_list,
                "train_indices_history": train_indices_history
            })

        mae_mean = float(np.mean(mae_repeat_list))
        mae_var = float(np.var(mae_repeat_list))
        mae_std = float(np.std(mae_repeat_list))

        rmse_mean = float(np.mean(rmse_repeat_list))
        rmse_var = float(np.var(rmse_repeat_list))
        rmse_std = float(np.std(rmse_repeat_list))

        unc_mean = float(np.mean(uncertainty_repeat_list))
        unc_var = float(np.var(uncertainty_repeat_list))
        unc_std = float(np.std(uncertainty_repeat_list))

        results.append({
            "n": n,
            "repeat_times": repeat_times,
            "mae_repeat_list": mae_repeat_list,
            "rmse_repeat_list": rmse_repeat_list,
            "uncertainty_repeat_list": uncertainty_repeat_list,
            "mae_mean": mae_mean,
            "mae_var": mae_var,
            "mae_std": mae_std,
            "rmse_mean": rmse_mean,
            "rmse_var": rmse_var,
            "rmse_std": rmse_std,
            "uncertainty_mean": unc_mean,
            "uncertainty_var": unc_var,
            "uncertainty_std": unc_std,
            "repeat_details": repeat_details
        })

        print(
            f"n = {n:2d} | "
            f"MAE: {mae_mean:.6f} ¡À {mae_std:.6f} | "
            f"RMSE: {rmse_mean:.6f} ¡À {rmse_std:.6f} | "
            f"UNC: {unc_mean:.6f} ¡À {unc_std:.6f}"
        )

    return results


class MLPRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        return self.net(x)
    

def run_mlp_repeated_random_subset_loocv(
    X,
    y,
    device="cpu",
    epochs=50,
    hidden_dim=64,
    dropout=0.1,
    lr=1e-3,
    weight_decay=1e-4,
    random_state=42,
    n_min=10,
    n_max=26,
    repeat_times=20,
    scale_X=True, 
    scale_y=True  
):
    X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(y, dtype=torch.float32, device=device).reshape(-1, 1)

    total_samples = len(X)
    max_allowed_n = total_samples - 1
    
    if n_max > max_allowed_n:
        raise ValueError(f"Because a leave-one-out test is required, n_max({n_max}) cannot be greater than {max_allowed_n}.")

    results = []

    for n in range(n_min, n_max + 1):
        mae_repeat_list, rmse_repeat_list = [], []
        repeat_details = []

        for rep in range(repeat_times):
            pred_list, true_list = [], []
            train_indices_history = [] 

            for test_idx in range(total_samples):
                pool_indices = np.delete(np.arange(total_samples), test_idx)

                fold_seed = random_state * 10000 + rep * 1000 + test_idx

                if n == max_allowed_n:
                    train_indices = pool_indices
                else:
                    rng = np.random.default_rng(fold_seed)
                    train_indices = rng.choice(pool_indices, size=n, replace=False)

                train_indices_history.append(train_indices.tolist())

                X_train_cont = X_tensor[train_indices]
                y_train_s = y_tensor[train_indices]
                X_test_cont  = X_tensor[test_idx:test_idx+1]
                y_test_real = y_tensor[test_idx:test_idx+1]

                torch.manual_seed(fold_seed)

                if scale_X:
                    mu_X = X_train_cont.mean(dim=0, keepdim=True)
                    std_X = X_train_cont.std(dim=0, unbiased=False, keepdim=True)
                    std_X[std_X == 0] = 1.0
                    X_train_s = (X_train_cont - mu_X) / std_X
                    X_test_s = (X_test_cont - mu_X) / std_X
                else:
                    X_train_s, X_test_s = X_train_cont, X_test_cont

                if scale_y:
                    mu_y = y_train_s.mean(dim=0, keepdim=True)
                    std_y = y_train_s.std(dim=0, unbiased=False, keepdim=True)
                    std_y[std_y == 0] = 1.0
                    y_train_s = (y_train_s - mu_y) / std_y

                model = MLPRegressor(
                    input_dim=X_train_s.shape[1],
                    hidden_dim=hidden_dim,
                    dropout=dropout
                ).to(device)

                optimizer = torch.optim.AdamW(
                    model.parameters(), 
                    lr=lr, 
                    weight_decay=weight_decay
                )
                criterion = nn.MSELoss()

                model.train()
                for epoch in range(epochs):
                    optimizer.zero_grad(set_to_none=True)
                    output = model(X_train_s)
                    if output.ndim == 1:
                        output = output.unsqueeze(1)
                    loss = criterion(output, y_train_s)
                    loss.backward()
                    optimizer.step()

                model.eval()
                with torch.no_grad():
                    pred_s = model(X_test_s)
                    if pred_s.ndim == 1:
                        pred_s = pred_s.unsqueeze(1)

                    if scale_y:
                        pred_tensor = pred_s * std_y + mu_y
                    else:
                        pred_tensor = pred_s

                pred_list.append(float(pred_tensor.item()))
                true_list.append(float(y_test_real.item()))

                del model, optimizer, criterion
                del X_train_cont, y_train_s, X_test_cont, X_train_s, X_test_s
                del output, loss, pred_s
                
            gc.collect()

            pred_arr = np.array(pred_list, dtype=np.float64)
            true_arr = np.array(true_list, dtype=np.float64)

            mae_once = float(mean_absolute_error(true_arr, pred_arr))
            rmse_once = float(np.sqrt(mean_squared_error(true_arr, pred_arr)))

            mae_repeat_list.append(mae_once)
            rmse_repeat_list.append(rmse_once)

            repeat_details.append({
                "repeat_id": rep + 1,
                "subset_indices": [],
                "mae_once": mae_once,
                "rmse_once": rmse_once,
                "pred_list": pred_list,
                "true_list": true_list,
                "train_indices_history": train_indices_history
            })

        mae_mean = float(np.mean(mae_repeat_list))
        mae_std = float(np.std(mae_repeat_list))
        rmse_mean = float(np.mean(rmse_repeat_list))
        rmse_std = float(np.std(rmse_repeat_list))

        results.append({
            "n": n,
            "repeat_times": repeat_times,
            "mae_repeat_list": mae_repeat_list,
            "rmse_repeat_list": rmse_repeat_list,
            "mae_mean": mae_mean,
            "mae_std": mae_std,
            "rmse_mean": rmse_mean,
            "rmse_std": rmse_std,
            "repeat_details": repeat_details
        })

        print(
            f"n = {n:2d} | "
            f"MAE: {mae_mean:.6f} ¡À {mae_std:.6f} | "
            f"RMSE: {rmse_mean:.6f} ¡À {rmse_std:.6f}"
        )

    return results




def run_sklearn_gpr_repeated_random_subset_loocv(
    X,
    y,
    random_state=42,
    n_min=10,
    n_max=26,
    repeat_times=20,
    scale_X=True,
    scale_y=True,
    n_restarts_optimizer=5,
    alpha=1e-10
):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).reshape(-1, 1)

    total_samples = len(X)
    max_allowed_n = total_samples - 1
    if n_max > max_allowed_n:
        raise ValueError(f"Because a leave-one-out test is required, n_max({n_max}) cannot be greater than {max_allowed_n}.")

    results = []

    for n in range(n_min, n_max + 1):
        mae_repeat_list, rmse_repeat_list, uncertainty_repeat_list = [], [], []
        repeat_details = []

        for rep in range(repeat_times):
            pred_list, true_list, std_list = [], [], []
            train_indices_history = []

            for test_idx in range(total_samples):
                X_test = X[test_idx:test_idx+1]
                y_test = y[test_idx:test_idx+1]

                pool_indices = np.delete(np.arange(total_samples), test_idx)

                fold_seed = random_state * 10000 + rep * 1000 + test_idx

                if n == max_allowed_n:
                    train_indices = pool_indices
                else:
                    rng = np.random.default_rng(fold_seed)
                    train_indices = rng.choice(pool_indices, size=n, replace=False)

                train_indices_history.append(train_indices.tolist())

                X_train = X[train_indices]
                y_train = y[train_indices]

                if scale_X:
                    scaler_X = StandardScaler().fit(X_train)
                    X_train_use = scaler_X.transform(X_train)
                    X_test_use = scaler_X.transform(X_test)
                else:
                    X_train_use, X_test_use = X_train, X_test

                if scale_y:
                    scaler_y = StandardScaler().fit(y_train)
                    y_train_use = scaler_y.transform(y_train).ravel() 
                else:
                    y_train_use = y_train.ravel()

                kernel = RBF(length_scale=1.0) + WhiteKernel(noise_level_bounds=(0.001, 0.5))

                model = GaussianProcessRegressor(
                    kernel=kernel,
                    alpha=alpha,
                    n_restarts_optimizer=n_restarts_optimizer,
                    random_state=fold_seed,
                    normalize_y=False
                )

                model.fit(X_train_use, y_train_use)

                pred_mean, pred_std = model.predict(X_test_use, return_std=True)

                pred_s = pred_mean.reshape(-1, 1)
                std_s = pred_std.reshape(-1, 1)

                if scale_y:
                    pred = scaler_y.inverse_transform(pred_s)
                    std = std_s * scaler_y.scale_.reshape(1, -1)
                else:
                    pred, std = pred_s, std_s

                pred_list.append(float(pred.item()))
                true_list.append(float(y_test.item()))
                std_list.append(float(std.item()))

            pred_arr = np.array(pred_list, dtype=np.float64)
            true_arr = np.array(true_list, dtype=np.float64)
            std_arr = np.array(std_list, dtype=np.float64)

            mae_once = float(mean_absolute_error(true_arr, pred_arr))
            rmse_once = float(np.sqrt(mean_squared_error(true_arr, pred_arr)))
            uncertainty_mean_once = float(np.mean(std_arr))

            mae_repeat_list.append(mae_once)
            rmse_repeat_list.append(rmse_once)
            uncertainty_repeat_list.append(uncertainty_mean_once)

            repeat_details.append({
                "repeat_id": rep + 1,
                "mae_once": mae_once,
                "rmse_once": rmse_once,
                "uncertainty_mean_once": uncertainty_mean_once,
                "pred_list": pred_list,
                "true_list": true_list,
                "std_list": std_list,
                "train_indices_history": train_indices_history
            })

        results.append({
            "n": n,
            "repeat_times": repeat_times,
            "mae_repeat_list": mae_repeat_list,
            "rmse_repeat_list": rmse_repeat_list,
            "uncertainty_repeat_list": uncertainty_repeat_list,
            "mae_mean": float(np.mean(mae_repeat_list)),
            "mae_std": float(np.std(mae_repeat_list)),
            "rmse_mean": float(np.mean(rmse_repeat_list)),
            "rmse_std": float(np.std(rmse_repeat_list)),
            "uncertainty_mean": float(np.mean(uncertainty_repeat_list)),
            "uncertainty_std": float(np.std(uncertainty_repeat_list)),
            "repeat_details": repeat_details
        })

        print(
            f"n = {n:2d} | "
            f"MAE: {results[-1]['mae_mean']:.6f} ¡À {results[-1]['mae_std']:.6f} | "
            f"RMSE: {results[-1]['rmse_mean']:.6f} ¡À {results[-1]['rmse_std']:.6f} | "
            f"UNC: {results[-1]['uncertainty_mean']:.6f} ¡À {results[-1]['uncertainty_std']:.6f}"
        )

    return results


def run_svr_repeated_random_subset_loocv(
    X,
    y,
    random_state=42,
    n_min=10,
    n_max=26,
    repeat_times=20,
    scale_X=True,
    scale_y=True,
    kernel="linear",  
    C=0.1,            
    epsilon=0.2,      
    gamma="scale"
):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).reshape(-1, 1)

    total_samples = len(X)
    max_allowed_n = total_samples - 1
    
    if n_max > max_allowed_n:
        raise ValueError(f"Because a leave-one-out test is required, n_max({n_max}) cannot be greater than {max_allowed_n}.")

    results = []

    for n in range(n_min, n_max + 1):
        mae_repeat_list, rmse_repeat_list = [], []
        repeat_details = []

        for rep in range(repeat_times):
            pred_list, true_list = [], []
            train_indices_history = [] 

            for test_idx in range(total_samples):
                X_test = X[test_idx:test_idx+1]
                y_test = y[test_idx:test_idx+1]

                pool_indices = np.delete(np.arange(total_samples), test_idx)

                fold_seed = random_state * 10000 + rep * 1000 + test_idx

                if n == max_allowed_n:
                    train_indices = pool_indices
                else:
                    rng = np.random.default_rng(fold_seed)
                    train_indices = rng.choice(pool_indices, size=n, replace=False)

                train_indices_history.append(train_indices.tolist())

                X_train = X[train_indices]
                y_train = y[train_indices]

                if scale_X:
                    scaler_X = StandardScaler().fit(X_train)
                    X_train_use = scaler_X.transform(X_train)
                    X_test_use = scaler_X.transform(X_test)
                else:
                    X_train_use, X_test_use = X_train, X_test

                if scale_y:
                    scaler_y = StandardScaler().fit(y_train)
                    y_train_use = scaler_y.transform(y_train).ravel()
                else:
                    y_train_use = y_train.ravel()

                model = SVR(
                    kernel=kernel,
                    C=C,
                    epsilon=epsilon,
                    gamma=gamma
                )

                model.fit(X_train_use, y_train_use)

                pred_s = model.predict(X_test_use).reshape(-1, 1)

                if scale_y:
                    pred = scaler_y.inverse_transform(pred_s)
                else:
                    pred = pred_s
                pred_list.append(float(pred.item()))
                true_list.append(float(y_test.item()))

            pred_arr = np.array(pred_list, dtype=np.float64)
            true_arr = np.array(true_list, dtype=np.float64)

            mae_once = float(mean_absolute_error(true_arr, pred_arr))
            rmse_once = float(np.sqrt(mean_squared_error(true_arr, pred_arr)))

            mae_repeat_list.append(mae_once)
            rmse_repeat_list.append(rmse_once)

            repeat_details.append({
                "repeat_id": rep + 1,
                "mae_once": mae_once,
                "rmse_once": rmse_once,
                "pred_list": pred_list,
                "true_list": true_list,
                "train_indices_history": train_indices_history
            })

        results.append({
            "n": n,
            "repeat_times": repeat_times,
            "mae_repeat_list": mae_repeat_list,
            "rmse_repeat_list": rmse_repeat_list,
            "mae_mean": float(np.mean(mae_repeat_list)),
            "mae_std": float(np.std(mae_repeat_list)),
            "rmse_mean": float(np.mean(rmse_repeat_list)),
            "rmse_std": float(np.std(rmse_repeat_list)),
            "repeat_details": repeat_details
        })

        print(
            f"n = {n:2d} | "
            f"MAE: {results[-1]['mae_mean']:.6f} ¡À {results[-1]['mae_std']:.6f} | "
            f"RMSE: {results[-1]['rmse_mean']:.6f} ¡À {results[-1]['rmse_std']:.6f}"
        )

    return results




def run_xgboost_repeated_random_subset_loocv(
    X,
    y,
    random_state=42,
    n_min=10,
    n_max=26,
    repeat_times=20,
    scale_X=True,
    scale_y=True,
    n_estimators=100,
    max_depth=1,        
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.0,
    reg_lambda=10.0,    
    min_child_weight=3,
    tree_method="hist",
    n_jobs=1
):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).reshape(-1, 1)

    total_samples = len(X)
    max_allowed_n = total_samples - 1
    
    if n_max > max_allowed_n:
        raise ValueError(f"Because a leave-one-out test is required, n_max({n_max}) cannot be greater than {max_allowed_n}.")

    results = []

    for n in range(n_min, n_max + 1):
        mae_repeat_list, rmse_repeat_list = [], []
        repeat_details = []

        for rep in range(repeat_times):
            pred_list, true_list = [], []
            train_indices_history = [] 

            for test_idx in range(total_samples):
                X_test = X[test_idx:test_idx+1]
                y_test = y[test_idx:test_idx+1]

                pool_indices = np.delete(np.arange(total_samples), test_idx)

                fold_seed = random_state * 10000 + rep * 1000 + test_idx

                if n == max_allowed_n:
                    train_indices = pool_indices
                else:
                    rng = np.random.default_rng(fold_seed)
                    train_indices = rng.choice(pool_indices, size=n, replace=False)

                train_indices_history.append(train_indices.tolist())

                X_train = X[train_indices]
                y_train = y[train_indices]

                if scale_X:
                    scaler_X = StandardScaler().fit(X_train)
                    X_train_use = scaler_X.transform(X_train)
                    X_test_use = scaler_X.transform(X_test)
                else:
                    X_train_use, X_test_use = X_train, X_test

                if scale_y:
                    scaler_y = StandardScaler().fit(y_train)
                    y_train_use = scaler_y.transform(y_train).ravel() 
                else:
                    y_train_use = y_train.ravel()

                model = XGBRegressor(
                    objective="reg:squarederror",
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=learning_rate,
                    subsample=subsample,
                    colsample_bytree=colsample_bytree,
                    reg_alpha=reg_alpha,
                    reg_lambda=reg_lambda,
                    min_child_weight=min_child_weight,
                    random_state=fold_seed,
                    tree_method=tree_method,
                    n_jobs=n_jobs
                )

                model.fit(X_train_use, y_train_use)

                pred_s = model.predict(X_test_use).reshape(-1, 1)

                if scale_y:
                    pred = scaler_y.inverse_transform(pred_s)
                else:
                    pred = pred_s

                pred_list.append(float(pred.item()))
                true_list.append(float(y_test.item()))

            pred_arr = np.array(pred_list, dtype=np.float64)
            true_arr = np.array(true_list, dtype=np.float64)

            mae_once = float(mean_absolute_error(true_arr, pred_arr))
            rmse_once = float(np.sqrt(mean_squared_error(true_arr, pred_arr)))

            mae_repeat_list.append(mae_once)
            rmse_repeat_list.append(rmse_once)

            repeat_details.append({
                "repeat_id": rep + 1,
                "mae_once": mae_once,
                "rmse_once": rmse_once,
                "pred_list": pred_list,
                "true_list": true_list,
                "train_indices_history": train_indices_history
            })

        results.append({
            "n": n,
            "repeat_times": repeat_times,
            "mae_repeat_list": mae_repeat_list,
            "rmse_repeat_list": rmse_repeat_list,
            "mae_mean": float(np.mean(mae_repeat_list)),
            "mae_std": float(np.std(mae_repeat_list)),
            "rmse_mean": float(np.mean(rmse_repeat_list)),
            "rmse_std": float(np.std(rmse_repeat_list)),
            "repeat_details": repeat_details
        })

        print(
            f"n = {n:2d} | "
            f"MAE: {results[-1]['mae_mean']:.6f} ¡À {results[-1]['mae_std']:.6f} | "
            f"RMSE: {results[-1]['rmse_mean']:.6f} ¡À {results[-1]['rmse_std']:.6f}"
        )

    return results






def run_catboost_repeated_random_subset_loocv(
    X,
    y,
    random_state=42,
    n_min=10,
    n_max=26,  
    repeat_times=20,
    scale_X=False,
    scale_y=False,
    iterations=100,
    learning_rate=0.05,
    depth=2,            
    l2_leaf_reg=20.0,    
    loss_function="RMSE",
    verbose=False
):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).reshape(-1, 1)

    total_samples = len(X)
    max_allowed_n = total_samples - 1
    
    if n_max > max_allowed_n:
        raise ValueError(f"Because a leave-one-out test is required, n_max({n_max}) cannot be greater than {max_allowed_n}.")

    results = []

    for n in range(n_min, n_max + 1):
        mae_repeat_list, rmse_repeat_list = [], []
        repeat_details = []

        for rep in range(repeat_times):
            pred_list, true_list = [], []
            train_indices_history = [] 

            for test_idx in range(total_samples):
                X_test = X[test_idx:test_idx+1]
                y_test = y[test_idx:test_idx+1]

                pool_indices = np.delete(np.arange(total_samples), test_idx)

                fold_seed = random_state * 10000 + rep * 1000 + test_idx

                if n == max_allowed_n:
                    train_indices = pool_indices
                else:
                    rng = np.random.default_rng(fold_seed)
                    train_indices = rng.choice(pool_indices, size=n, replace=False)

                train_indices_history.append(train_indices.tolist())

                X_train = X[train_indices]
                y_train = y[train_indices]

                if scale_X:
                    scaler_X = StandardScaler().fit(X_train)
                    X_train_use = scaler_X.transform(X_train)
                    X_test_use = scaler_X.transform(X_test)
                else:
                    X_train_use, X_test_use = X_train, X_test

                if scale_y:
                    scaler_y = StandardScaler().fit(y_train)
                    y_train_use = scaler_y.transform(y_train).ravel()
                else:
                    y_train_use = y_train.ravel()

                model = CatBoostRegressor(
                    iterations=iterations,
                    learning_rate=learning_rate,
                    depth=depth,
                    l2_leaf_reg=l2_leaf_reg,
                    loss_function=loss_function,
                    random_seed=fold_seed,
                    verbose=verbose
                )

                model.fit(X_train_use, y_train_use)

                pred_s = model.predict(X_test_use).reshape(-1, 1)

                if scale_y:
                    pred = scaler_y.inverse_transform(pred_s)
                else:
                    pred = pred_s

                pred_list.append(float(pred.item()))
                true_list.append(float(y_test.item()))

            pred_arr = np.array(pred_list, dtype=np.float64)
            true_arr = np.array(true_list, dtype=np.float64)

            mae_once = float(mean_absolute_error(true_arr, pred_arr))
            rmse_once = float(np.sqrt(mean_squared_error(true_arr, pred_arr)))

            mae_repeat_list.append(mae_once)
            rmse_repeat_list.append(rmse_once)

            repeat_details.append({
                "repeat_id": rep + 1,
                "mae_once": mae_once,
                "rmse_once": rmse_once,
                "pred_list": pred_list,
                "true_list": true_list,
                "train_indices_history": train_indices_history
            })

        results.append({
            "n": n,
            "repeat_times": repeat_times,
            "mae_repeat_list": mae_repeat_list,
            "rmse_repeat_list": rmse_repeat_list,
            "mae_mean": float(np.mean(mae_repeat_list)),
            "mae_std": float(np.std(mae_repeat_list)),
            "rmse_mean": float(np.mean(rmse_repeat_list)),
            "rmse_std": float(np.std(rmse_repeat_list)),
            "repeat_details": repeat_details
        })

        print(
            f"n = {n:2d} | "
            f"MAE: {results[-1]['mae_mean']:.6f} ¡À {results[-1]['mae_std']:.6f} | "
            f"RMSE: {results[-1]['rmse_mean']:.6f} ¡À {results[-1]['rmse_std']:.6f}"
        )

    return results



def run_rf_repeated_random_subset_loocv(
    X,
    y,
    random_state=42,
    n_min=10,
    n_max=26, 
    repeat_times=20,
    scale_X=False,
    scale_y=False,
    n_estimators=100,
    max_depth=2,         
    min_samples_split=4, 
    min_samples_leaf=2,  
    max_features="sqrt",
    n_jobs=-1
):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).reshape(-1, 1)

    total_samples = len(X)
    max_allowed_n = total_samples - 1
    
    if n_max > max_allowed_n:
        raise ValueError(f"Because a leave-one-out test is required, n_max({n_max}) cannot be greater than {max_allowed_n}.")

    results = []

    for n in range(n_min, n_max + 1):
        mae_repeat_list, rmse_repeat_list = [], []
        repeat_details = []

        for rep in range(repeat_times):
            pred_list, true_list = [], []
            train_indices_history = [] 

            for test_idx in range(total_samples):
                X_test = X[test_idx:test_idx+1]
                y_test = y[test_idx:test_idx+1]

                pool_indices = np.delete(np.arange(total_samples), test_idx)

                fold_seed = random_state * 10000 + rep * 1000 + test_idx

                if n == max_allowed_n:
                    train_indices = pool_indices
                else:
                    rng = np.random.default_rng(fold_seed)
                    train_indices = rng.choice(pool_indices, size=n, replace=False)

                train_indices_history.append(train_indices.tolist())

                X_train = X[train_indices]
                y_train = y[train_indices]

                if scale_X:
                    scaler_X = StandardScaler().fit(X_train)
                    X_train_use = scaler_X.transform(X_train)
                    X_test_use = scaler_X.transform(X_test)
                else:
                    X_train_use, X_test_use = X_train, X_test

                if scale_y:
                    scaler_y = StandardScaler().fit(y_train)
                    y_train_use = scaler_y.transform(y_train).ravel()
                else:
                    y_train_use = y_train.ravel()

                model = RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,
                    min_samples_leaf=min_samples_leaf,
                    max_features=max_features,
                    random_state=fold_seed,
                    n_jobs=n_jobs
                )

                model.fit(X_train_use, y_train_use)

                pred_s = model.predict(X_test_use).reshape(-1, 1)

                if scale_y:
                    pred = scaler_y.inverse_transform(pred_s)
                else:
                    pred = pred_s

                pred_list.append(float(pred.item()))
                true_list.append(float(y_test.item()))

            pred_arr = np.array(pred_list, dtype=np.float64)
            true_arr = np.array(true_list, dtype=np.float64)

            mae_once = float(mean_absolute_error(true_arr, pred_arr))
            rmse_once = float(np.sqrt(mean_squared_error(true_arr, pred_arr)))

            mae_repeat_list.append(mae_once)
            rmse_repeat_list.append(rmse_once)

            repeat_details.append({
                "repeat_id": rep + 1,
                "mae_once": mae_once,
                "rmse_once": rmse_once,
                "pred_list": pred_list,
                "true_list": true_list,
                "train_indices_history": train_indices_history
            })

        results.append({
            "n": n,
            "repeat_times": repeat_times,
            "mae_repeat_list": mae_repeat_list,
            "rmse_repeat_list": rmse_repeat_list,
            "mae_mean": float(np.mean(mae_repeat_list)),
            "mae_std": float(np.std(mae_repeat_list)),
            "rmse_mean": float(np.mean(rmse_repeat_list)),
            "rmse_std": float(np.std(rmse_repeat_list)),
            "repeat_details": repeat_details
        })

        print(
            f"n = {n:2d} | "
            f"MAE: {results[-1]['mae_mean']:.6f} ¡À {results[-1]['mae_std']:.6f} | "
            f"RMSE: {results[-1]['rmse_mean']:.6f} ¡À {results[-1]['rmse_std']:.6f}"
        )

    return results







def run_fttransformer_repeated_random_subset_loocv(
    X,
    y,
    device="cpu",
    epochs=50,
    lr=1e-3,
    weight_decay=1e-4,
    random_state=42,
    n_min=10,
    n_max=26,
    repeat_times=20,
    d_token=32,
    n_blocks=2,
    n_heads=4,
    attn_dropout=0.1,
    ff_dropout=0.1,
    scale_X=True,
    scale_y=True  
):
    X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(y, dtype=torch.float32, device=device).reshape(-1, 1)

    total_samples = len(X)
    max_allowed_n = total_samples - 1
    
    if n_max > max_allowed_n:
        raise ValueError(f"Because a leave-one-out test is required, n_max({n_max}) cannot be greater than {max_allowed_n}.")

    results = []

    for n in range(n_min, n_max + 1):
        mae_repeat_list, rmse_repeat_list = [], []
        repeat_details = []

        for rep in range(repeat_times):
            pred_list, true_list = [], []
            train_indices_history = [] 

            for test_idx in range(total_samples):
                pool_indices = np.delete(np.arange(total_samples), test_idx)
                fold_seed = random_state * 10000 + rep * 1000 + test_idx

                if n == max_allowed_n:
                    train_indices = pool_indices
                else:
                    rng = np.random.default_rng(fold_seed)
                    train_indices = rng.choice(pool_indices, size=n, replace=False)

                train_indices_history.append(train_indices.tolist())

                X_train_cont = X_tensor[train_indices]
                y_train_s = y_tensor[train_indices]
                X_test_cont  = X_tensor[test_idx:test_idx+1]
                y_test_real = y_tensor[test_idx:test_idx+1]

                torch.manual_seed(fold_seed)

                if scale_X:
                    mu_X = X_train_cont.mean(dim=0, keepdim=True)
                    std_X = X_train_cont.std(dim=0, unbiased=False, keepdim=True)
                    std_X[std_X == 0] = 1.0
                    X_train_cont = (X_train_cont - mu_X) / std_X
                    X_test_cont = (X_test_cont - mu_X) / std_X

                if scale_y:
                    mu_y = y_train_s.mean(dim=0, keepdim=True)
                    std_y = y_train_s.std(dim=0, unbiased=False, keepdim=True)
                    std_y[std_y == 0] = 1.0
                    y_train_s = (y_train_s - mu_y) / std_y

                X_train_categ = torch.empty((X_train_cont.shape[0], 0), dtype=torch.long, device=device)
                X_test_categ  = torch.empty((X_test_cont.shape[0], 0),  dtype=torch.long, device=device)

                model = FTTransformer(
                    categories=(),                     
                    num_continuous=X_train_cont.shape[1],  
                    dim=d_token,                       
                    dim_out=1,                         
                    depth=n_blocks,                    
                    heads=n_heads,                     
                    attn_dropout=attn_dropout,
                    ff_dropout=ff_dropout
                ).to(device)

                optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
                criterion = nn.MSELoss()

                model.train()
                for epoch in range(epochs):
                    optimizer.zero_grad(set_to_none=True)
                    output = model(X_train_categ, X_train_cont) 
                    
                    if output.ndim == 1:
                        output = output.unsqueeze(1)
                    loss = criterion(output, y_train_s)
                    loss.backward()
                    optimizer.step()

                model.eval()
                with torch.no_grad():
                    pred_s = model(X_test_categ, X_test_cont)
                    if pred_s.ndim == 1:
                        pred_s = pred_s.unsqueeze(1)

                    if scale_y:
                        pred_tensor = pred_s * std_y + mu_y
                    else:
                        pred_tensor = pred_s

                pred_list.append(float(pred_tensor.item()))
                true_list.append(float(y_test_real.item()))

                del model, optimizer, criterion
                del X_train_cont, y_train_s, X_test_cont, output, loss, pred_s

            gc.collect()

            pred_arr = np.array(pred_list, dtype=np.float64)
            true_arr = np.array(true_list, dtype=np.float64)

            mae_once = float(mean_absolute_error(true_arr, pred_arr))
            rmse_once = float(np.sqrt(mean_squared_error(true_arr, pred_arr)))

            mae_repeat_list.append(mae_once)
            rmse_repeat_list.append(rmse_once)

            repeat_details.append({
                "repeat_id": rep + 1,
                "mae_once": mae_once,
                "rmse_once": rmse_once,
                "pred_list": pred_list,
                "true_list": true_list,
                "train_indices_history": train_indices_history
            })

        mae_mean = float(np.mean(mae_repeat_list))
        mae_std = float(np.std(mae_repeat_list))
        rmse_mean = float(np.mean(rmse_repeat_list))
        rmse_std = float(np.std(rmse_repeat_list))

        results.append({
            "n": n,
            "repeat_times": repeat_times,
            "mae_repeat_list": mae_repeat_list,
            "rmse_repeat_list": rmse_repeat_list,
            "mae_mean": mae_mean,
            "mae_std": mae_std,
            "rmse_mean": rmse_mean,
            "rmse_std": rmse_std,
            "repeat_details": repeat_details
        })

        print(
            f"n = {n:2d} | "
            f"MAE: {mae_mean:.6f} ¡À {mae_std:.6f} | "
            f"RMSE: {rmse_mean:.6f} ¡À {rmse_std:.6f}"
        )

    return results



def run_tabpfn25_repeated_random_subset_loocv(
    X,
    y,
    random_state=42,
    n_min=10,
    n_max=26,
    repeat_times=20,
    scale_X=False,
    scale_y=False
):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).reshape(-1, 1)

    total_samples = len(X)
    max_allowed_n = total_samples - 1
    
    if n_max > max_allowed_n:
        raise ValueError(f"Because a leave-one-out test is required, n_max({n_max}) cannot be greater than {max_allowed_n}.")

    results = []

    for n in range(n_min, n_max + 1):
        mae_repeat_list, rmse_repeat_list = [], []
        repeat_details = []

        for rep in range(repeat_times):
            pred_list, true_list = [], []
            train_indices_history = [] 

            for test_idx in range(total_samples):
                X_test = X[test_idx:test_idx+1]
                y_test = y[test_idx:test_idx+1]

                pool_indices = np.delete(np.arange(total_samples), test_idx)

                fold_seed = random_state * 10000 + rep * 1000 + test_idx

                if n == max_allowed_n:
                    train_indices = pool_indices
                else:
                    rng = np.random.default_rng(fold_seed)
                    train_indices = rng.choice(pool_indices, size=n, replace=False)

                train_indices_history.append(train_indices.tolist())

                X_train = X[train_indices]
                y_train = y[train_indices]

                if scale_X:
                    scaler_X = StandardScaler().fit(X_train)
                    X_train_use = scaler_X.transform(X_train)
                    X_test_use = scaler_X.transform(X_test)
                else:
                    X_train_use, X_test_use = X_train, X_test

                if scale_y:
                    scaler_y = StandardScaler().fit(y_train)
                    y_train_use = scaler_y.transform(y_train).ravel()
                else:
                    y_train_use = y_train.ravel()

                reg = TabPFNRegressor()
                reg.fit(X_train_use, y_train_use)
                
                pred_s = reg.predict(X_test_use).reshape(-1, 1)

                if scale_y:
                    pred = scaler_y.inverse_transform(pred_s)
                else:
                    pred = pred_s
                pred_list.append(float(pred.item()))
                true_list.append(float(y_test.item()))

            pred_arr = np.array(pred_list, dtype=np.float64)
            true_arr = np.array(true_list, dtype=np.float64)

            mae_once = float(mean_absolute_error(true_arr, pred_arr))
            rmse_once = float(np.sqrt(mean_squared_error(true_arr, pred_arr)))

            mae_repeat_list.append(mae_once)
            rmse_repeat_list.append(rmse_once)

            repeat_details.append({
                "repeat_id": rep + 1,
                "mae_once": mae_once,
                "rmse_once": rmse_once,
                "pred_list": pred_list,
                "true_list": true_list,
                "train_indices_history": train_indices_history
            })

        results.append({
            "n": n,
            "repeat_times": repeat_times,
            "mae_repeat_list": mae_repeat_list,
            "rmse_repeat_list": rmse_repeat_list,
            "mae_mean": float(np.mean(mae_repeat_list)),
            "mae_std": float(np.std(mae_repeat_list)),
            "rmse_mean": float(np.mean(rmse_repeat_list)),
            "rmse_std": float(np.std(rmse_repeat_list)),
            "repeat_details": repeat_details
        })

        print(
            f"n = {n:2d} | "
            f"MAE: {results[-1]['mae_mean']:.6f} ¡À {results[-1]['mae_std']:.6f} | "
            f"RMSE: {results[-1]['rmse_mean']:.6f} ¡À {results[-1]['rmse_std']:.6f}"
        )

    return results





def run_tabiclv2_repeated_random_subset_loocv(
    X,
    y,
    n_min=10,
    n_max=26,
    repeat_times=20,
    random_state=42,
    scale_X=False,
    scale_y=False,
    n_estimators=8,
    norm_methods=None,
    feat_shuffle_method="latin",
    outlier_threshold=4.0,
    batch_size=8,
    model_path=None,
    allow_auto_download=True,
    checkpoint_version="tabicl-regressor-v2-20260212.ckpt",
    device=None,
    use_amp="auto",
    use_fa3="auto",
    offload_mode="auto",
    disk_offload_dir=None,
    n_jobs=None,
    verbose=False,
    inference_config=None,
):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).reshape(-1, 1)

    total_samples = len(X)
    max_allowed_n = total_samples - 1
    
    if n_max > max_allowed_n:
        raise ValueError(f"Because a leave-one-out test is required, n_max({n_max}) cannot be greater than {max_allowed_n}.")

    results = []

    for n in range(n_min, n_max + 1):
        mae_repeat_list, rmse_repeat_list = [], []
        repeat_details = []

        for rep in range(repeat_times):
            pred_list, true_list = [], []
            train_indices_history = [] 

            for test_idx in range(total_samples):
                X_test = X[test_idx:test_idx+1]
                y_test = y[test_idx:test_idx+1]

                pool_indices = np.delete(np.arange(total_samples), test_idx)

                fold_seed = random_state * 10000 + rep * 1000 + test_idx

                if n == max_allowed_n:
                    train_indices = pool_indices
                else:
                    rng = np.random.default_rng(fold_seed)
                    train_indices = rng.choice(pool_indices, size=n, replace=False)

                train_indices_history.append(train_indices.tolist())

                X_train = X[train_indices]
                y_train = y[train_indices]

                if scale_X:
                    scaler_X = StandardScaler().fit(X_train)
                    X_train_use = scaler_X.transform(X_train)
                    X_test_use = scaler_X.transform(X_test)
                else:
                    X_train_use, X_test_use = X_train, X_test

                if scale_y:
                    scaler_y = StandardScaler().fit(y_train)
                    y_train_use = scaler_y.transform(y_train).ravel()
                else:
                    y_train_use = y_train.ravel()

                reg = TabICLRegressor(
                    n_estimators=n_estimators,
                    norm_methods=norm_methods,
                    feat_shuffle_method=feat_shuffle_method,
                    outlier_threshold=outlier_threshold,
                    batch_size=batch_size,
                    model_path=model_path,
                    allow_auto_download=allow_auto_download,
                    checkpoint_version=checkpoint_version,
                    device=device,
                    use_amp=use_amp,
                    use_fa3=use_fa3,
                    offload_mode=offload_mode,
                    disk_offload_dir=disk_offload_dir,
                    random_state=fold_seed,
                    n_jobs=n_jobs,
                    verbose=verbose,
                    inference_config=inference_config,
                )

                reg.fit(X_train_use, y_train_use)
                
                pred_s = reg.predict(X_test_use).reshape(-1, 1)

                if scale_y:
                    pred = scaler_y.inverse_transform(pred_s)
                else:
                    pred = pred_s

                pred_list.append(float(pred.item()))
                true_list.append(float(y_test.item()))


            pred_arr = np.array(pred_list, dtype=np.float64)
            true_arr = np.array(true_list, dtype=np.float64)

            mae_once = float(mean_absolute_error(true_arr, pred_arr))
            rmse_once = float(np.sqrt(mean_squared_error(true_arr, pred_arr)))

            mae_repeat_list.append(mae_once)
            rmse_repeat_list.append(rmse_once)

            repeat_details.append({
                "repeat_id": rep + 1,
                "mae_once": mae_once,
                "rmse_once": rmse_once,
                "pred_list": pred_list,
                "true_list": true_list,
                "train_indices_history": train_indices_history
            })

        mae_mean = float(np.mean(mae_repeat_list))
        mae_std = float(np.std(mae_repeat_list))
        rmse_mean = float(np.mean(rmse_repeat_list))
        rmse_std = float(np.std(rmse_repeat_list))

        results.append({
            "n": n,
            "repeat_times": repeat_times,
            "mae_repeat_list": mae_repeat_list,
            "rmse_repeat_list": rmse_repeat_list,
            "mae_mean": mae_mean,
            "mae_std": mae_std,
            "rmse_mean": rmse_mean,
            "rmse_std": rmse_std,
            "repeat_details": repeat_details
        })

        print(
            f"n = {n:2d} | "
            f"MAE: {mae_mean:.6f} ¡À {mae_std:.6f} | "
            f"RMSE: {rmse_mean:.6f} ¡À {rmse_std:.6f}"
        )

    return results



class Config:
    dataset = "DH"
    target = "Performance"
    seed = 42
    epoch = 50
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = "MLP" # [MLP, BNN, GPR, SVR, XGBoost, CatBoost, RandomForest, FT-Transformer, TABPFN, TABICL]
    n_min = 10
    n_max = 26
    repeat_times = 20
    scale_X = True
    scale_y = True
    # svr
    kernel="linear"
    C=0.1
    epsilon=0.2
    gamma="scale"



def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    cfg = Config
    
    if cfg.dataset == "DH":
        df = pd.read_excel("./data.xlsx")
    elif cfg.dataset == "LIB_Cy":
        df = pd.read_excel("./LIB_Cy.xlsx")
    elif cfg.dataset == "LIB_Po":
        df = pd.read_excel("./LIB_Po.xlsx")
    elif cfg.dataset == "NIB_Cy":
        df = pd.read_excel("./NIB_Cy.xlsx")
    elif cfg.dataset == "NIB_Po":
        df = pd.read_excel("./NIB_Po.xlsx")
    



    if cfg.dataset == "DH":
        X = df[['MgSO4', 'NMP', 'DMSO']].values.astype('float32')
    elif cfg.dataset == "LIB_Cy":
        X = df[["EC","PC", "DEC"]].values.astype('float32')
    elif cfg.dataset == "LIB_Po":
        X = df[["EC","PC", "DEC"]].values.astype('float32')
    elif cfg.dataset == "NIB_Cy":
        X = df[["EC","PC", "DEC"]].values.astype('float32')
    elif cfg.dataset == "NIB_Po":
        X = df[["EC","PC", "DEC"]].values.astype('float32')


    if cfg.target == "Performance":
        y = df['Performance'].fillna(0).values.astype('float32').reshape(-1, 1)
    elif cfg.target == "ICE":
        y = df['ICE'].fillna(0).values.astype('float32').reshape(-1, 1)
    elif cfg.target == "DSC":
        y = df['DSC'].fillna(0).values.astype('float32').reshape(-1, 1)
    elif cfg.target == "ACC":
        y = df['ACC'].fillna(0).values.astype('float32').reshape(-1, 1)
    

    if cfg.model == "GPR":
        results= run_sklearn_gpr_repeated_random_subset_loocv(
            X=X,
            y=y,
            random_state=cfg.seed,
            n_min=cfg.n_min,
            n_max=cfg.n_max,
            repeat_times=cfg.repeat_times,
            scale_X=True,
            scale_y=True
        )
    elif cfg.model == "SVR":
        results = run_svr_repeated_random_subset_loocv(
            X=X,
            y=y,
            random_state=cfg.seed,
            n_min=cfg.n_min,
            n_max=cfg.n_max,
            repeat_times=cfg.repeat_times,
            scale_X=cfg.scale_X,
            scale_y=cfg.scale_y,
            kernel=cfg.kernel,
            C=cfg.C,
            epsilon=cfg.epsilon,
            gamma=cfg.gamma
        )
    elif cfg.model == "XGBoost":
        results = run_xgboost_repeated_random_subset_loocv(
            X=X,
            y=y,
            random_state=cfg.seed,
            n_min=cfg.n_min,
            n_max=cfg.n_max,
            repeat_times=cfg.repeat_times,
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=1.0,
            colsample_bytree=1.0,
            reg_alpha=0.0,
            reg_lambda=1.0,
            min_child_weight=1,
            tree_method="hist",
            n_jobs=1
        )
    elif cfg.model == "CatBoost":
        results = run_catboost_repeated_random_subset_loocv(
            X=X,
            y=y,
            random_state=cfg.seed,
            n_min=cfg.n_min,
            n_max=cfg.n_max,
            repeat_times=cfg.repeat_times,
            iterations=200,
            learning_rate=0.05,
            depth=3,
            l2_leaf_reg=3.0,
            loss_function="RMSE",
            verbose=False
        )
    elif cfg.model == "RandomForest":
        results = run_rf_repeated_random_subset_loocv(
            X=X,
            y=y,
            random_state=cfg.seed,
            n_min=cfg.n_min,
            n_max=cfg.n_max,
            repeat_times=cfg.repeat_times,
            n_estimators=200,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features="sqrt",
            n_jobs=-1
        )
    elif cfg.model == "MLP":
        results = run_mlp_repeated_random_subset_loocv(
            X=X,
            y=y,
            device=cfg.device,
            epochs=cfg.epoch,
            hidden_dim=64,
            dropout=0.1,
            lr=1e-3,
            weight_decay=1e-4,
            random_state=cfg.seed,
            n_min=cfg.n_min,
            n_max=cfg.n_max,
            repeat_times=cfg.repeat_times,
            scale_X=cfg.scale_X,
            scale_y=cfg.scale_y
        )
    elif cfg.model == "BNN":
        results = run_bnn_random_subset_loocv(
            X=X,
            y=y,
            device=cfg.device,
            epochs=cfg.epoch,
            hidden_dim=64,
            prior_sigma=1.0,
            mc_samples=100,
            random_state=cfg.seed,
            n_min=cfg.n_min,
            n_max=cfg.n_max,
            repeat_times=cfg.repeat_times,
            scale_X=cfg.scale_X,
            scale_y=cfg.scale_y
        )
    elif cfg.model == "FT-Transformer":
        results = run_fttransformer_repeated_random_subset_loocv(
            X=X,
            y=y,
            device=cfg.device,
            epochs=cfg.epoch,
            lr=1e-3,
            weight_decay=1e-4,
            random_state=cfg.seed,
            n_min=cfg.n_min,
            n_max=cfg.n_max,
            repeat_times=cfg.repeat_times,
            d_token=32,
            n_blocks=2,
            n_heads=4,
            attn_dropout=0.1,
            ff_dropout=0.1,
            scale_X=cfg.scale_X,
            scale_y=cfg.scale_y
        )
    elif cfg.model == "TABPFN":
        results = run_tabpfn25_repeated_random_subset_loocv(
            X=X,
            y=y,
            n_min=cfg.n_min,
            n_max=cfg.n_max,
            repeat_times=cfg.repeat_times,
            scale_X=cfg.scale_X,
            scale_y=cfg.scale_y
        )
    elif cfg.model == "TABICL":
        results = run_tabiclv2_repeated_random_subset_loocv(
            X=X,
            y=y,
            n_min=cfg.n_min,
            n_max=cfg.n_max,
            repeat_times=cfg.repeat_times,
            random_state=42,
            scale_X=cfg.scale_X,
            scale_y=cfg.scale_y
        )
    else:
        raise ValueError(f"Model must be in [MLP, BNN, GPR, SVR, XGBoost, CatBoost, RandomForest, FT-Transformer, TABPFN, TABICL]")
