# import pakages
import Bgolearn.BGOsampling as BGOS
import pandas as pd
from sklearn.gaussian_process.kernels import  RBF, WhiteKernel
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import matplotlib.pyplot as plt
import uncertainty_toolbox as uct
import seaborn as sns
from sklearn.gaussian_process import GaussianProcessRegressor
import numpy as np
import math
from typing import Dict, Tuple, List
import os
from itertools import combinations, product
from sklearn.model_selection import KFold, train_test_split, RepeatedKFold, LeaveOneOut

#rkf = RepeatedKFold(n_repeats=20, n_splits=5, random_state=2024)
rkf = LeaveOneOut()
optimization_round=2 # evaluate the performance of the model until this round
save_res_path = './model_evaluation_results' # path to save the evaluation results of two paths
new_data_path = './recommended_results_with_experimental_results/'
target_chem = 'NMO-HC' 
target_batt='Cy"
df = pd.read_excel(f'./data/{target_dataset}.xlsx')
opt_objective = 'task_1' 
feature_columns = ['EC', 'PC', 'DEC']
first_columbic_efficiency_name = 'task_1'


import pandas as pd
import numpy as np
import os
import uncertainty_toolbox as uct
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.preprocessing import MinMaxScaler

# ... (Previous code context) ...

multi_mapes, multi_rmses, multi_maes = [], [], []
single_mapes, single_rmses, single_maes = [], [], []
multi_maces, single_maces = [], []

# [NEW] List to store detailed row-by-row prediction data
prediction_results = []

for loo_i, (train, test) in enumerate(rkf.split(initial_data_X)):
    X_train, X_test = initial_data_X[train], initial_data_X[test]
    
    # Data preparation
    multi_alpha_X_train = np.concatenate([X_train, multi_alpha_new_data_X], axis=0)
    single_alpha_X_train = np.concatenate([X_train, single_alpha_new_data_X], axis=0)
    
    y_train, y_test = initial_data_y[train], initial_data_y[test]
    multi_alpha_y_train = np.concatenate([y_train, multi_alpha_new_data_y], axis=0)
    single_alpha_y_train = np.concatenate([y_train, single_alpha_new_data_y], axis=0)

    # --- Train Multi-alpha Model ---
    kernel = 1 * RBF() 
    noise_ker = WhiteKernel(noise_level_bounds=(0.001,0.5))
    kernel = kernel + noise_ker
    multi_alpha_scaler = MinMaxScaler()
    multi_alpha_X_train_scaled = multi_alpha_scaler.fit_transform(multi_alpha_X_train)
    multi_alpha_model = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=2024)
    multi_alpha_model.fit(multi_alpha_X_train_scaled, multi_alpha_y_train)

    # --- Train Single-alpha Model ---
    kernel = 1 * RBF() 
    noise_ker = WhiteKernel(noise_level_bounds=(0.001,0.5))
    kernel = kernel + noise_ker
    single_alpha_scaler = MinMaxScaler()
    single_alpha_X_train_scaled = single_alpha_scaler.fit_transform(single_alpha_X_train)
    single_alpha_model = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=2024)
    single_alpha_model.fit(single_alpha_X_train_scaled, single_alpha_y_train)

    # --- Predict on the test set ---
    # Note: We transform X_test using the respective scalers
    multi_alpha_y_pred, multi_alpha_y_std = multi_alpha_model.predict(multi_alpha_scaler.transform(X_test), return_std=True)
    single_alpha_y_pred, single_alpha_y_std = single_alpha_model.predict(single_alpha_scaler.transform(X_test), return_std=True)

    # --- [NEW] Record detailed predictions for this fold ---
    # Iterate over test samples (usually 1 for LOO, but works for K-Fold too)
    for i in range(len(X_test)):
        record = {}
        
        # 1. Save Features (Electrolyte Formulation)
        # Assuming feature_columns is a list of strings defined earlier
        for feat_idx, feat_name in enumerate(feature_columns):
            record[feat_name] = X_test[i, feat_idx]
            
        # 2. Save True Value and Predictions
        record['True_Value'] = y_test[i]
        
        record['Multi_alpha_Pred'] = multi_alpha_y_pred[i]
        record['Multi_alpha_Std'] = multi_alpha_y_std[i]
        
        record['Single_alpha_Pred'] = single_alpha_y_pred[i]
        record['Single_alpha_Std'] = single_alpha_y_std[i]
        
        record['Fold_ID'] = loo_i  # Optional: track which fold this came from
        
        prediction_results.append(record)

    # --- Evaluate the model (Metrics Calculation) ---
    multi_mace = uct.metrics.mean_absolute_calibration_error(y_pred=multi_alpha_y_pred, y_std=multi_alpha_y_std, y_true=y_test)
    multi_mae = np.mean(np.abs(multi_alpha_y_pred - y_test))
    multi_mape = np.mean(np.abs((multi_alpha_y_pred - y_test) / y_test)) 
    multi_rmse = np.sqrt(np.mean((multi_alpha_y_pred - y_test) ** 2))
    multi_maces.append(multi_mace)
    multi_mapes.append(multi_mape)
    multi_rmses.append(multi_rmse)
    multi_maes.append(multi_mae) 

    single_mace = uct.metrics.mean_absolute_calibration_error(y_pred=single_alpha_y_pred, y_std=single_alpha_y_std, y_true=y_test)
    single_mae = np.mean(np.abs(single_alpha_y_pred - y_test))
    single_mape = np.mean(np.abs((single_alpha_y_pred - y_test) / y_test)) 
    single_rmse = np.sqrt(np.mean((single_alpha_y_pred - y_test) ** 2))
    single_maces.append(single_mace)
    single_mapes.append(single_mape)
    single_rmses.append(single_rmse)
    single_maes.append(single_mae)  

# --- Console Output ---
print(f'Multi-alpha MACE: {np.mean(multi_maces):.4f} ± {np.std(multi_maces):.4f} | Single-alpha MACE: {np.mean(single_maces):.4f} ± {np.std(single_maces):.4f}')
print(f'Multi-alpha MAPE: {np.mean(multi_mapes):.4f} ± {np.std(multi_mapes):.4f} | Single-alpha MAPE: {np.mean(single_mapes):.4f} ± {np.std(single_mapes):.4f}')
print(f'Multi-alpha RMSE: {np.mean(multi_rmses):.4f} ± {np.std(multi_rmses):.4f} | Single-alpha RMSE: {np.mean(single_rmses):.4f} ± {np.std(single_rmses):.4f}')
print(f'Multi-alpha MAE: {np.mean(multi_maes):.4f} ± {np.std(multi_maes):.4f} | Single-alpha MAE: {np.mean(single_maes):.4f} ± {np.std(single_maes):.4f}')

# --- Save Summary Results ---
save_dict = {
    'Multi-alpha MAPE': round(np.mean(multi_mapes), 4),
    'Multi-alpha MAPE std': round(np.std(multi_mapes), 4),
    'Single-alpha MAPE': round(np.mean(single_mapes), 4),
    'Single-alpha MAPE std': round(np.std(single_mapes), 4),
    'Multi-alpha RMSE': round(np.mean(multi_rmses), 4),
    'Multi-alpha RMSE std': round(np.std(multi_rmses), 4),
    'Single-alpha RMSE': round(np.mean(single_rmses), 4),
    'Single-alpha RMSE std': round(np.std(single_rmses), 4),
    'Multi-alpha MAE': round(np.mean(multi_maes), 4),
    'Multi-alpha MAE std': round(np.std(multi_maes), 4),
    'Single-alpha MAE': round(np.mean(single_maes), 4),
    'Single-alpha MAE std': round(np.std(single_maes), 4),
    'Multi-alpha MACE': round(np.mean(multi_maces), 4),
    'Multi-alpha MACE std': round(np.std(multi_maces), 4),
    'Single-alpha MACE': round(np.mean(single_maces), 4),
    'Single-alpha MACE std': round(np.std(single_maces), 4)
}

detailed_save_dict = {
    'Multi-alpha MAPE': multi_mapes,
    'Multi-alpha RMSE': multi_rmses,
    'Multi-alpha MAE': multi_maes,
    'Multi-alpha MACE': multi_maces,
    'Single-alpha MAPE': single_mapes,
    'Single-alpha RMSE': single_rmses,
    'Single-alpha MAE': single_maes,
    'Single-alpha MACE': single_maces
}

save_df = pd.DataFrame()
for key, value in save_dict.items():
    save_df[key] = [value]

detailed_save_df = pd.DataFrame(detailed_save_dict)
save_df.to_csv(os.path.join(save_res_path, f'Round{optimization_round}_{target_dataset}_{opt_objective}_model_evaluation_results.csv'))
detailed_save_df.to_csv(os.path.join(save_res_path, f'Round{optimization_round}_{target_dataset}_{opt_objective}_model_evaluation_detailed_results.csv'))

# --- [NEW] Save Detailed Predictions (Features + Pred + Std + True) ---
predictions_df = pd.DataFrame(prediction_results)
predictions_df.to_csv(os.path.join(save_res_path, 'all_predictions', f'Round{optimization_round}_{target_dataset}_{opt_objective}_all_predictions.csv'), index=False)


