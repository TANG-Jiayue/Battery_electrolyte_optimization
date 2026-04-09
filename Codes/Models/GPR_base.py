# import pakages
import Bgolearn.BGOsampling as BGOS
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from itertools import combinations, product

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
            continue
        new_recipes.append(candidate)
    new_recipes = np.array(new_recipes)
    
    virtual_samples = {}
    for index, key in enumerate(list(max_min_range.keys())):
        virtual_samples[key] = new_recipes[:,index]
    df = pd.DataFrame(virtual_samples)
    print(f'There are totally {len(df)} candidates')
    return df

round_label = 3
max_min_range = {}

dir = f'vanilla_round{round_label-1}'
save_dir = f'vanilla_round{round_label}'
    
df = pd.read_csv(f'./data/{dir}/table_train.csv')
x = df.loc[:,['']]
y = df.loc[:,['']]
virtual_df = generate_virutal_samples(max_min_range, step, x)
print(virtual_df.head())
print(x.shape)
print(y)

opt_num = 2 # the number of recommended recipes
alpha = 0 # the alpha for the UCB function
Bgolearn = BGOS.Bgolearn() 
Mymodel = Bgolearn.fit(data_matrix = x, Measured_response = y, virtual_samples = virtual_df, opt_num=opt_num, min_search=False)
# score_list, _ = Mymodel.EI()
score_list, _ = Mymodel.UCB(alpha=alpha)
vs_std = Mymodel.virtual_samples_std
vs_mean = Mymodel.virtual_samples_mean
#opt_index = np.argpartition(score_list, -opt_num)[-opt_num:]
opt_index = score_list.argsort()[-opt_num:][::-1]
vs_mean = vs_mean[opt_index]
vs_std = vs_std[opt_index]
recommended_recipes = Mymodel.row_features[opt_index]
selected_score_list = [score_list[i] for i in opt_index]
score_recipes = dict(zip(selected_score_list, recommended_recipes))

print('\n')
for index, (key, value) in enumerate(score_recipes.items()):
    print(f'Score:{key}, Mean:{vs_mean[index]}, Std:{vs_std[index]}, recipe:{value}')

saved_df = pd.DataFrame({
    'Score': np.array(selected_score_list),
    'Mean': vs_mean,
    'Std': vs_std,
})

os.makedirs(f'./vanilla_recommended_recipes/{save_dir}', exist_ok=True)
saved_df.to_csv(f'./vanilla_recommended_recipes/{save_dir}/alpha{alpha}.csv', index=False)






