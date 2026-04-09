# %%
import warnings
warnings.filterwarnings('ignore')

from MyUtils.feature_utils import *
import pandas as pd
from scipy.stats import variation
from MyUtils.models import GPR, RF
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
import time
from sklearn.gaussian_process.kernels import  RBF, WhiteKernel
from itertools import combinations, product
import pickle


# %%
HBound_path = ''
k_best_features_list = [] # [20, 40, 60, 80, 100]
correlation_metric = ''
use_MD_path_data = False
export_predictive_space = True
repeat_indicies = [1,2,3]
round_label = 5
needed_files = []
needed_H_files = ['Hbond_00', 'Hbond_11', 'Hbond_16', 'Hbond_17', 'Hbond_18']
if use_MD_path_data:
    recipe_data_path = f'table_train.csv'
else:
    recipe_data_path = f''
molecules = []

recipe_df = pd.read_csv(recipe_data_path)

# Find the ID of recipes that have performance records
available_MD_IDs = recipe_df['ID'].values
performances = recipe_df['Performance'].values
available_MD_IDs = available_MD_IDs[~np.isnan(performances)]
available_MD_IDs
print(recipe_df.head())
print(recipe_df.columns)

# %%
# get the recipe features for each ID
MD_peaks_path = './data/rden_peaks/'
total_features = []
total_feature_names = []
total_labels = []
for tmp_i, ID in enumerate(available_MD_IDs):
    sample_feature_names = []
    # get the recipe features and labels
    sub_df = recipe_df.loc[recipe_df['ID']==ID]
    Concentration_1, Concentration_2, Concentration_3 = sub_df[].values[0], sub_df[].values[0], sub_df[].values[0]
    label = sub_df['Performance'].values[0]
    total_labels.append(label)
    sample_features = [Concentration_1, Concentration_2, Concentration_3]
    sample_feature_names += []
    total_features.append(sample_features)

#total_features, total_feature_names = fill_zero_for_short_features(total_features, total_feature_names)
total_features = np.array(total_features)

# coefficient_of_variance_threshold = 0.0
# total_features = total_features[:,total_repeat_variation<=coefficient_of_variance_threshold] # get the stable features
# total_feature_names = [name for i,name in enumerate(total_feature_names) if total_repeat_variation[i]<=coefficient_of_variance_threshold]

total_labels = np.array(total_labels)
print(total_labels.shape, total_features.shape)

# %% [markdown]
# Train the GPR model

# %%
# Evaluate Vanilla GPR
vanilla_GPR = GPR()


X_recipe = total_features[:,:3]
baseline_rank_error_list, baseline_mape_list, baseline_mae_list, baseline_rmse_list, baseline_r2_list, baseline_rmsce_list, baseline_ma_list, total_selected_feature_names = vanilla_GPR.evaluate_model('GPR', X_recipe, total_labels, total_feature_names)
print(f'round{round_label-1}: MAPE: {round(np.mean(baseline_mape_list),2)}±{round(np.std(baseline_mape_list),2)} | MAE: {round(np.mean(baseline_mae_list),2)}±{round(np.std(baseline_mae_list),2)} | RMSE: {round(np.mean(baseline_rmse_list),2)}±{round(np.std(baseline_rmse_list), 2)} | MA: {round(np.mean(baseline_ma_list), 3)}±{round(np.std(baseline_ma_list), 3)}')
print(len(baseline_mae_list))


# Export the predicted mean and std on the whole candidate space
if export_predictive_space:
    def is_exist(query_list_element, list_of_list):
        for element_list in list_of_list:
            flag = True
            for index in range(len(element_list)):
                if element_list[index] != query_list_element[index]:
                    flag = False
            if flag:
                return True
        return False

    def generate_virutal_samples(max_min_range, step, remove_df):
        '''
        remove_df: remove the recipes that have alreadly been tried
        '''
        remove_count = 0
        total_candidates = []
        for key, value in max_min_range.items():
            candidates = np.arange(value[0], value[1], step[key]) # generate the candidates for one component
            candidates = list(candidates) + [value[1]]
            total_candidates.append(candidates)
        all_candidates = list(product(*total_candidates))
        all_candidates = list(set(all_candidates))
        
        all_candidates = [np.array(i) for i in all_candidates]
        all_candidates = all_candidates
        
        remove_recipes = list(remove_df.values)
        new_recipes = []
        for candidate in all_candidates:
            # remove the recipes that have been conducted
            if is_exist(candidate, remove_recipes):
                remove_count += 1
                continue
            new_recipes.append(candidate)
        new_recipes = np.array(new_recipes)
        
        virtual_samples = {}
        for index, key in enumerate(list(max_min_range.keys())):
            virtual_samples[key] = new_recipes[:,index]
        df = pd.DataFrame(virtual_samples)
        print(f'There are totally {len(df)} candidates | {remove_count} recipes are removed')
        return df

    kernel = 1 * RBF() 
    noise_ker = WhiteKernel(noise_level_bounds=(0.001,0.5))
    kernel = kernel + noise_ker
    my_vanilla_GPR = GaussianProcessRegressor(kernel= kernel, normalize_y=True, random_state=2024)
    scaler = MinMaxScaler()
    train_total_features = scaler.fit_transform(total_features)
    my_vanilla_GPR.fit(train_total_features, total_labels)
    max_min_range = {
            'concentration_A': [0, 0.5],
            'concentration_B': [0, 0.1],
            'concentration_C': [0, 0.3]
        }
    step = {
        'concentration_A': ,
        'concentration_B': ,
        'concentration_C': 
    }
    names = ['concentration_A', 'concentration_B', 'concentration_C']

    remove_df = pd.DataFrame()
    for index, name in enumerate(names):
        remove_df[name] = total_features[:, index]

    virtual_df = generate_virutal_samples(max_min_range, step, remove_df)
    # dup_row = remove_df.duplicated(subset=names, keep=False)
    # print(dup_row)

    candidate_features = virtual_df.values
    train_candidate_features = scaler.transform(candidate_features)
    pred_mean, pred_std = my_vanilla_GPR.predict(train_candidate_features, return_std=True)
    
    save_features = np.concatenate([total_features, candidate_features], axis=0)
    feature_df = pd.DataFrame()
    for index, name in enumerate(names):
        feature_df[name] = list(save_features[:, index]) # add the experiemtnal points and predicted points
    feature_df['Pred_mean'] = list(total_labels) + list(pred_mean)
    feature_df['Pred_std'] = [0 for _ in range(len(total_labels))] + list(pred_std)

    if use_MD_path_data:
        feature_df.to_csv(f'', index=False)
    else:
        feature_df.to_csv(f'', index=False)