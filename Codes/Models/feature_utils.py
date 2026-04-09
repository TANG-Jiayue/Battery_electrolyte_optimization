from scipy.interpolate import interp1d
from scipy.signal import argrelextrema
import numpy as np
import numpy as np
from scipy.ndimage import convolve1d
from scipy.integrate import trapz
import math
from minepy import MINE
import pandas as pd
import matplotlib.pyplot as plt
import os
 
def get_Hbound_features(path, feature_name_base, is_one_one=False):
    features = []
    feature_names = []
    tmp_files = os.listdir(path)
    if not is_one_one:
        if 'hbnum.xvg' not in tmp_files:
            features += [0, 0]
        else:
            data = pd.read_csv(f'{path}/hbnum.xvg', sep='       ', skiprows=25, header=None, names=['Time(ps)', 'HBnum_regular', 'HBnum_total'])
            HBnum_regular = data['HBnum_regular'].values
            HBnum_regular = np.mean(HBnum_regular)
            
            data = pd.read_csv(f'{path}/hblife.xvg', sep='   ', skiprows=25, header=None, names=['lifeTime(ps)', 'density', 'weightedLifeTime(ps)'])
            weightedLifeTime = data['weightedLifeTime(ps)'].values
            weightedLifeTime = np.mean(weightedLifeTime)
            
            features += [HBnum_regular, weightedLifeTime]
        feature_names += [f'{feature_name_base}-hbnum', f'{feature_name_base}-hblife']
    else:
        if 'hbnum.xvg' not in tmp_files:
            features += [0, 0, 0]
        else:
            data = pd.read_csv(f'{path}/hbnum.xvg', sep='       ', skiprows=25, header=None, names=['Time(ps)', 'HBnum_regular', 'HBnum_total'])
            HBnum_regular = data['HBnum_regular'].values
            HBnum_regular = np.mean(HBnum_regular)
            HBnum_regular_per_water = HBnum_regular / 8000
            
            data = pd.read_csv(f'{path}/hblife.xvg', sep='   ', skiprows=25, header=None, names=['lifeTime(ps)', 'density', 'weightedLifeTime(ps)'])
            weightedLifeTime = data['weightedLifeTime(ps)'].values
            weightedLifeTime = np.mean(weightedLifeTime)
            
            features += [HBnum_regular_per_water, HBnum_regular, weightedLifeTime]
        feature_names += [f'{feature_name_base}-hbnum_perwater',f'{feature_name_base}-hbnum', f'{feature_name_base}-hblife']
    return features, feature_names
        
def get_rank_error(y_true, y_pred):
    y_true = pd.Series(y_true)
    y_pred = pd.Series(y_pred)
    y_true = y_true.rank(method='first').values
    y_pred = y_pred.rank(method='first').values
    rank_error = np.mean(np.abs(y_true-y_pred))
    return rank_error
    

def my_score_function(X, y):
    '''
    mic score for feature selection from Sklearn
    '''
    total_mics = []
    for feature_index in range(X.shape[1]):    
        mine = MINE(alpha=0.6, c=10, est="mic_approx") # initialize the MINE
        mine.compute_score(X[:,feature_index], y)
        correlation_mic = mine.mic()
        total_mics.append(correlation_mic)
    return np.array(total_mics)

def gaussian_kernel(size, sigma):
    """
    Generate a Gaussian kernel.

    Parameters:
    size (int): The size of the kernel.
    sigma (float): The standard deviation of the Gaussian distribution.

    Returns:
    np.array: The Gaussian kernel.
    """
    x = np.linspace(-size // 2 + 1, size // 2, size)
    kernel = np.exp(-x**2 / (2 * sigma**2))
    kernel = kernel / np.sum(kernel)
    return kernel

def gaussian_smoothing_with_auto_sigma(X, size=5):
    """
    Apply Gaussian smoothing to a sequence X with a specific filter size and automatically determined sigma.

    Parameters:
    X (list or np.array): The input sequence.
    size (int, optional): The size of the Gaussian kernel. Default is 5.

    Returns:
    np.array: The smoothed sequence.
    """
    # Determine sigma based on the filter size
    sigma = size / 6.0
    kernel = gaussian_kernel(size, sigma)
    return convolve1d(X, kernel, mode='reflect')

def get_energy_barrier(PMF_min, x, PMF_g_r_curve, order=20, threshold=3):
    # get the energy barrier from PMF g_r curve
    peak_indices = argrelextrema(PMF_g_r_curve[x<=threshold], np.greater, order=order)[0]
    PMF_min_index = np.argmin(PMF_g_r_curve)
    right_peak_indices = peak_indices[peak_indices>PMF_min_index]
    if len(right_peak_indices) == 0:
        right_peak_index = len(x[x<=threshold])-1
        energy_barrier = PMF_g_r_curve[x<=threshold][-1] - PMF_min
    else:
        right_peak_index = right_peak_indices[0]
        peak_height = PMF_g_r_curve[right_peak_index]
        energy_barrier = peak_height - PMF_min
    return energy_barrier, right_peak_index

    
def find_peaks_argrelextrema(y, order=20):
    peak_indices = argrelextrema(y, np.greater, order=order)
    return peak_indices[0]

def fin_valleys_argrelextrema(y, order=20):
    valley_indices = argrelextrema(y, np.less_equal, order=order)
    return valley_indices[0]

def get_half_peak_width(x, y, valley_peak_valley_indices, feature_name_base):
    total_features = []
    x, y = np.array(x), np.array(y)
    for index, valley_peak_valley_index in enumerate(valley_peak_valley_indices):
        if valley_peak_valley_index[0] is None:
            total_features.append(0)
            continue
        left_valley_index, right_valley_index = valley_peak_valley_index[0], valley_peak_valley_index[2]
        peak_index = valley_peak_valley_index[1]
        left_valley_x, left_valley_y = x[left_valley_index], y[left_valley_index]
        right_valley_x, right_valley_y = x[right_valley_index], y[right_valley_index]
        peak_x, peak_y = x[peak_index], y[peak_index]
        interp_fct = interp1d([left_valley_x, right_valley_x], [left_valley_y, right_valley_y], kind='linear')
        interp_y = interp_fct(peak_x)
        half_peak_y = (interp_y+peak_y) / 2
        
        mount_y = y[np.logical_and(x>=left_valley_x, x<=right_valley_x)]
        mount_x = x[np.logical_and(x>=left_valley_x, x<=right_valley_x)]
        needed_x = mount_x[mount_y>=half_peak_y]
        if half_peak_y >= left_valley_y and half_peak_y >= right_valley_y:
            half_peak_width = (max(needed_x)+min(needed_x)) / 2
        elif half_peak_y < left_valley_y:
            half_peak_width = max(needed_x) - peak_x
        elif half_peak_y < right_valley_y:
            half_peak_width = peak_x - min(needed_x)
        total_features.append(half_peak_width)
    return total_features

def get_coordination_number(x, y, valley_peak_valley_indices, feature_name_base):
    total_features = []
    total_feature_names = []
    x, y = np.array(x), np.array(y)
    for index in range(3):
        if index >= len(valley_peak_valley_indices):
            total_features.append(0)
            continue
        
        valley_peak_valley_index = valley_peak_valley_indices[index]
        if valley_peak_valley_index[0] is None:
            total_features.append(0)
            continue
        left_valley_index, right_valley_index = valley_peak_valley_index[0], valley_peak_valley_index[2]
        left_valley_x, left_valley_y = x[left_valley_index], y[left_valley_index]
        right_valley_x, right_valley_y = x[right_valley_index], y[right_valley_index]
        
        mount_y = y[np.logical_and(x>=left_valley_x, x<=right_valley_x)]
        mount_x = x[np.logical_and(x>=left_valley_x, x<=right_valley_x)]
        
        trapz_x = mount_x
        coordination_number = trapz(mount_y*mount_x*mount_x*math.pi*4, trapz_x)
        total_features.append(coordination_number)
    total_feature_names += [f'{feature_name_base}-peak{index}_coordinationNumber' for index in range(len(total_features))]
    return total_features, total_feature_names

def get_AMD(ID_recipe_df, a, columns):
    '''
    get the average molecular density
    ID_recipe_df: the dataframe for a recipe
    a: the box size
    columns: the molecule that needs to be calculated
    '''
    total_features = ID_recipe_df[columns].values[0] / np.power(a,3)
    total_features = list(total_features)
    total_feature_names = [f'-AMD_{molecule}' for molecule in columns]
    return total_features, total_feature_names

def get_PMF_features(x, y, r_bar, name_base, valley_peak_valley_tuples):
    def get_activation_energy(x, min_feautre, min_position_feature, PMF_g_r_curve):
        area_of_interest = PMF_g_r_curve[x>=min_position_feature]
        if len(area_of_interest) > 0:
            max_feature = max(area_of_interest)
            activation_energy = max_feature - min_feautre
        else:
            activation_energy = 0
        return activation_energy
    
    if valley_peak_valley_tuples[0][0] is None:
        activation_energy = 0
        total_features = [activation_energy]
    else:
        x = np.array(x)
        KBT = 2.476
        g_r_curve = y / r_bar
        PMF_g_r_curve = -KBT*np.log(g_r_curve)
        PMF_g_r_curve = PMF_g_r_curve[x<=3]
        x = x[x<=3]
        x = x[np.logical_and(~np.isnan(PMF_g_r_curve), ~np.isinf(PMF_g_r_curve))]
        PMF_g_r_curve = PMF_g_r_curve[np.logical_and(~np.isnan(PMF_g_r_curve), ~np.isinf(PMF_g_r_curve))]
        
        min_feautre = min(PMF_g_r_curve)
        min_position_feature = x[np.argmin(PMF_g_r_curve)]
        activation_energy = get_activation_energy(x, min_feautre, min_position_feature, PMF_g_r_curve)
        # total_features = [min_feautre, min_position_feature, activation_energy]
        # total_feature_names = [f'{name_base}-PMF_min', f'{name_base}-PMF_min_position', f'{name_base}-PMF_activation_energy']
        total_features = [activation_energy]
    total_feature_names = [f'{name_base}-PMF_activation_energy']
    return total_features, total_feature_names

def get_RDF_feautres(x, y, valley_peak_valley_indices, r_bar, feature_name_base):
    '''
    get the RDF features
    '''
    x, y = np.array(x), np.array(y)
    RDF_curve = y / r_bar
    total_features = []
    total_feature_names = []
    
    RDF_peak_heights = []
    RDF_peak_areas = []
    for index in range(3):
        if index >= len(valley_peak_valley_indices):
            RDF_peak_heights.append(0)
            RDF_peak_areas.append(0)
            continue
        
        valley_peak_valley_index = valley_peak_valley_indices[index]
        if valley_peak_valley_index[0] is None:
            RDF_peak_heights.append(0)
            RDF_peak_areas.append(0)
            continue
        
        peak_index = valley_peak_valley_index[1]
        RDF_peak_height = RDF_curve[peak_index]
        RDF_peak_heights.append(RDF_peak_height)

        left_valley_index, right_valley_index = valley_peak_valley_index[0], valley_peak_valley_index[2]
        left_valley_x, left_valley_y = x[left_valley_index], y[left_valley_index]
        right_valley_x, right_valley_y = x[right_valley_index], y[right_valley_index]
        
        mount_RDF_curve = RDF_curve[np.logical_and(x>=left_valley_x, x<=right_valley_x)]
        mount_x = x[np.logical_and(x>=left_valley_x, x<=right_valley_x)]
        RDF_peak_area = trapz(mount_RDF_curve, mount_x)
        RDF_peak_areas.append(RDF_peak_area)
    
    total_features += RDF_peak_heights
    total_features += RDF_peak_areas
    RDF_peak_height_feature_names = [f'{feature_name_base}-peak{index}_RDF_peak_height' for index in range(len(RDF_peak_heights))]
    RDF_peak_area_feature_names = [f'{feature_name_base}-peak{index}_RDF_peak_area' for index in range(len(RDF_peak_areas))]

    total_feature_names += RDF_peak_height_feature_names
    total_feature_names += RDF_peak_area_feature_names
    return total_features, total_feature_names
# def get_RDF_feautres(x, y, valley_peak_valley_indices, r_bar, feature_name_base):
#     '''
#     get the RDF features
#     '''
#     x, y = np.array(x), np.array(y)
#     g_r_curve = y / r_bar
#     total_features = []
#     total_feature_names = []
    
#     RDF_peak_heights = []
#     RDF_peak_areas = []
#     for index in range(3):
#         if index >= len(valley_peak_valley_indices):
#             RDF_peak_heights.append(0)
#             RDF_peak_areas.append(0)
#             continue
        
#         valley_peak_valley_index = valley_peak_valley_indices[index]
#         if valley_peak_valley_index[0] is None:
#             RDF_peak_heights.append(0)
#             RDF_peak_areas.append(0)
#             continue
        
#         peak_index = valley_peak_valley_index[1]
#         RDF_peak_height = g_r_curve[peak_index]
#         RDF_peak_heights.append(RDF_peak_height)

#         left_valley_index, right_valley_index = valley_peak_valley_index[0], valley_peak_valley_index[2]
#         left_valley_x, left_valley_y = x[left_valley_index], y[left_valley_index]
#         right_valley_x, right_valley_y = x[right_valley_index], y[right_valley_index]
        
#         mount_g_r_curve = g_r_curve[np.logical_and(x>=left_valley_x, x<=right_valley_x)]
#         mount_x = x[np.logical_and(x>=left_valley_x, x<=right_valley_x)]
#         RDF_peak_area = trapz(mount_g_r_curve, mount_x)
#         RDF_peak_areas.append(RDF_peak_area)
    
#     total_features += RDF_peak_heights
#     total_features += RDF_peak_areas
#     RDF_peak_height_feature_names = [f'{feature_name_base}-peak{index}_RDF_peak_height' for index in range(len(RDF_peak_heights))]
#     RDF_peak_area_feature_names = [f'{feature_name_base}-peak{index}_RDF_peak_area' for index in range(len(RDF_peak_areas))]

#     total_feature_names += RDF_peak_height_feature_names
#     total_feature_names += RDF_peak_area_feature_names
#     return total_features, total_feature_names
        
    
def get_peak_features(x, y, valley_peak_valley_indices, feature_name_base):
    total_features = []
    total_feature_names = []

    peak_positions = [x[valley_peak_valley_index[1]] if valley_peak_valley_index[1] is not None else 0 for valley_peak_valley_index in valley_peak_valley_indices]
    half_peak_width = get_half_peak_width(x, y, valley_peak_valley_indices, feature_name_base)
    peak_height = [y[valley_peak_valley_index[1]] if valley_peak_valley_index[1] is not None else 0 for valley_peak_valley_index in valley_peak_valley_indices]
    
    total_features += peak_positions
    total_features += peak_height
    total_features += half_peak_width
    total_feature_names += [f'{feature_name_base}-peak{index}_position' for index in range(len(peak_positions))]
    total_feature_names += [f'{feature_name_base}-peak{index}_height' for index in range(len(peak_height))]
    total_feature_names += [f'{feature_name_base}-peak{index}_halfWidth' for index in range(len(half_peak_width))]
    
    return total_features, total_feature_names

def pair_peak_valleys(y, peak_indices, valley_indices):
    '''
    Find the first 3 peaks if available, and find the two
    valleys around each peak.
    '''
    total_tuples = []
    peak_indices = peak_indices[:3] # keep only the first 3 peaks
    for index, peak_index in enumerate(peak_indices):
        if len(valley_indices[valley_indices>peak_index]) == 0:
            total_tuples.append((None,None,None))
            continue
        left_valley_of_peak = max(valley_indices[valley_indices<peak_index])
        right_valley_of_peak = min(valley_indices[valley_indices>peak_index])
        valley_peak_valley_tuple = (int(left_valley_of_peak), int(peak_index), int(right_valley_of_peak))
        total_tuples.append(valley_peak_valley_tuple)
    
    pad_num = 3-len(peak_indices)
    for _ in range(pad_num):
        total_tuples.append((None,None,None))
    return total_tuples

def fill_zero_for_short_features(total_features, total_feature_names):
    '''
    For the coordinate between the same molecules
    '''
    # first, we get all unique feature names
    unique_feature_names = []
    for index, feature_names in enumerate(total_feature_names):
        for name in feature_names:
            if name not in unique_feature_names:
                unique_feature_names.append(name)
    
    # generate the feature list based on unique feature names
    total_generated_features = []
    for index_i, features in enumerate(total_features):
        feature_names = total_feature_names[index_i]
        generated_features = []
        for name in unique_feature_names:
            if name in feature_names:
                feature_index = feature_names.index(name)
                generated_features.append(features[feature_index])
            else:
                # fill zero feature for a sample that does not have this feature
                generated_features.append(0)
        total_generated_features.append(generated_features)
    return total_generated_features, unique_feature_names