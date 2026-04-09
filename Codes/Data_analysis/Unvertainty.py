# import pakages
import Bgolearn.BGOsampling as BGOS
import pandas as pd
from sklearn.gaussian_process.kernels import  RBF, WhiteKernel
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.gaussian_process import GaussianProcessRegressor
import numpy as np
import math
from typing import Dict, Tuple, List
import os
from itertools import combinations, product
from sklearn.model_selection import KFold, train_test_split, RepeatedKFold, LeaveOneOut
from utils import generate_virtual_space, generate_virtual_space_fast

search_range = {'A': (0.1, 1), 'B': (0.1, 1), 'C': (0.1, 1)}
step = {'A': 0.001, 'B': 0.001, 'C': 0.001}
virtual_space = generate_virtual_space_fast(search_range, step)
print(f"Search space size: {len(virtual_space)}")

#rkf = RepeatedKFold(n_repeats=20, n_splits=5, random_state=2024)
rkf = LeaveOneOut()
optimization_round=2 # evaluate the performance of the model until this round
save_res_path = './model_evaluation_results' # path to save the evaluation results of two paths
new_data_path = './recommended_results_with_experimental_results/'
target_dataset = '' 
df = pd.read_excel(f'./data/{target_dataset}.xlsx')
opt_objective = 'task1'

feature_columns = ['EC', 'PC', 'DEC']

initial_data_X = df[feature_columns].values
initial_data_y = df[target_name].values
multi_alpha_new_df = pd.read_csv(f'{new_data_path}Round{optimization_round}_{target_dataset}_{opt_objective}_recommended_recipes_multiAlpha.csv')
single_alpha_new_df = pd.read_csv(f'{new_data_path}Round{optimization_round}_{target_dataset}_{opt_objective}_recommended_recipes.csv')     

print(initial_data_y)
multi_alpha_new_data_X = multi_alpha_new_df[feature_columns].values
multi_alpha_new_data_y = multi_alpha_new_df['Test result'].values
single_alpha_new_data_X = single_alpha_new_df[feature_columns].values
single_alpha_new_data_y = single_alpha_new_df['Test result'].values


X_train, X_test = initial_data_X, virtual_space
multi_alpha_X_train = np.concatenate([X_train, multi_alpha_new_data_X], axis=0)
single_alpha_X_train = np.concatenate([X_train, single_alpha_new_data_X], axis=0)
# multi_alpha_X_train = X_train
# single_alpha_X_train = X_train
y_train = initial_data_y
multi_alpha_y_train = np.concatenate([y_train, multi_alpha_new_data_y], axis=0)
single_alpha_y_train = np.concatenate([y_train, single_alpha_new_data_y], axis=0)
# multi_alpha_y_train = y_train
# single_alpha_y_train = y_train

# Train the model
kernel = 1 * RBF() 
noise_ker = WhiteKernel(noise_level_bounds=(0.001,0.5))
kernel = kernel + noise_ker
multi_alpha_scaler = MinMaxScaler()
multi_alpha_X_train = multi_alpha_scaler.fit_transform(multi_alpha_X_train)
multi_alpha_model = GaussianProcessRegressor(kernel= kernel, normalize_y=True, random_state=2024)
multi_alpha_model.fit(multi_alpha_X_train, multi_alpha_y_train)

kernel = 1 * RBF() 
noise_ker = WhiteKernel(noise_level_bounds=(0.001,0.5))
kernel = kernel + noise_ker
single_alpha_scaler = MinMaxScaler()
single_alpha_X_train = single_alpha_scaler.fit_transform(single_alpha_X_train)
single_alpha_model = GaussianProcessRegressor(kernel= kernel, normalize_y=True, random_state=2024)
single_alpha_model.fit(single_alpha_X_train, single_alpha_y_train)
# Predict on the test set
multi_alpha_y_pred, multi_alpha_y_std = multi_alpha_model.predict(multi_alpha_scaler.transform(X_test), return_std=True)
single_alpha_y_pred, single_alpha_y_std = single_alpha_model.predict(single_alpha_scaler.transform(X_test), return_std=True)

# Save the results
save_df = pd.DataFrame()
for i, feature_name in enumerate(feature_columns):
    save_df[feature_name] = X_test[:, i]

save_df['MultiAlpha_pred'] = multi_alpha_y_pred
save_df['MultiAlpha_std'] = multi_alpha_y_std
save_df['SingleAlpha_pred'] = single_alpha_y_pred
save_df['SingleAlpha_std'] = single_alpha_y_std

save_df.to_csv(os.path.join(save_res_path, f'Round{optimization_round}_{target_dataset}_{opt_objective}_uncertainty_whole_space.csv'))
print(np.mean(multi_alpha_y_std), np.mean(single_alpha_y_std))