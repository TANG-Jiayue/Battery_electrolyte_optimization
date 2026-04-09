from sklearn.preprocessing import MinMaxScaler, StandardScaler
import copy
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import  RBF, WhiteKernel
from sklearn.model_selection import KFold, train_test_split, RepeatedKFold
from sklearn.svm import SVR
from sklearn.feature_selection import SelectFromModel, SequentialFeatureSelector, SelectKBest, SelectPercentile
from sklearn.model_selection import LeaveOneOut, KFold, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Lasso, ElasticNetCV, ElasticNet, LinearRegression
import uncertainty_toolbox as uct
from MyUtils.feature_utils import *
from scipy.stats import pearsonr
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import RFE, mutual_info_regression, RFECV
import warnings
import Bgolearn.BGOsampling as BGOS
class MD_BayesianOptimization():
    def __init__(self, data_matrix, Measured_response, virtual_samples, opt_num, min_search=False, MD_recipe_X=None) -> None:
        Bgolearn = BGOS.Bgolearn() 
        self.X = data_matrix.values
        self.y = Measured_response
        self.MD_X = MD_recipe_X
        self.opt_num = opt_num
        self.Bgolearn_model = Bgolearn.fit(data_matrix, Measured_response, virtual_samples, opt_num, min_search=False)
        self.MD_gpr = GPR()
        self.MD_gpr.fit(MD_recipe_X, Measured_response) # fit the MD model
    
    def recommend(self, alphas, MD_resort=False, selected_opt_num=2):
        total_recommended_recipes = {}
        for alpha in alphas:
            score_list, _ =  self.Bgolearn_model.UCB(alpha=alpha)
            opt_index = score_list.argsort()[-selected_opt_num:][::-1]
            recommended_recipes = self.Bgolearn_model.row_features[opt_index]
            selected_score_list = [score_list[i] for i in opt_index]
            recipe_score_pairs = zip(recommended_recipes, selected_score_list)
            total_recommended_recipes[alpha] = recipe_score_pairs
            
        if not MD_resort:
            # traditional recommendation
            return total_recommended_recipes
        else:
            trainditional_recommend_recipes = []
            for alpha, recipe_score_pairs in total_recommended_recipes.items():
                recipes = [i[0] for i in recipe_score_pairs]
                trainditional_recommend_recipes += recipes
            trainditional_recommend_recipes = np.array(trainditional_recommend_recipes)
            MD_resort_recipes = self.MD_gpr.recommend(trainditional_recommend_recipes, alphas, selected_opt_num)
            return MD_resort_recipes

    
class GPR():
    def __init__(self, kernel=None) -> None:
        if kernel is None:
            kernel = 1 * RBF() 
            noise_ker = WhiteKernel(noise_level_bounds=(0.001,0.5))
            self.kernel = kernel + noise_ker
        else:
            self.kernel = kernel
        self.model = GaussianProcessRegressor(kernel= kernel, normalize_y=True, random_state=2024)
        self.scaler = MinMaxScaler()
        self.selected_feature_names = None
        self.selected_feature_index = None
    
    def fit(self, X_train, y_train, feature_names, k_best_features, do_feature_selection=True, correlation_metric='MIC'):
        model = GaussianProcessRegressor(kernel= self.kernel, normalize_y=True, random_state=2024)
        select_model = GaussianProcessRegressor(kernel= self.kernel, normalize_y=True, random_state=2024)
        if do_feature_selection:
            kept_X_train, anaylsis_X_train = X_train[:,:3], X_train[:, 3:] # the recipe concentration is always used
            kept_feature_names, analysis_feature_names = feature_names[:3], feature_names[3:]
            if correlation_metric == 'MI':
                selector = SelectKBest(mutual_info_regression, k=k_best_features)
            elif correlation_metric == 'MIC':
                selector = SelectKBest(my_score_function, k=k_best_features)
            else:
                raise Exception('Please select the right correlation metric!')    
            
            anaylsis_X_train = selector.fit_transform(anaylsis_X_train, y_train)
            support_mask = selector.get_support()
            analysis_feature_names = [name for i,name in enumerate(analysis_feature_names) if support_mask[i]]
            
            # use RFECV to eliminate some useless features
            if k_best_features >=2:
                # only 2 more features need REFCV
                select_model = copy.deepcopy(select_model)
                # RFE_selector = SequentialFeatureSelector(RandomForestRegressor(n_jobs=10, n_estimators=50, random_state=2024), cv=LeaveOneOut(), scoring='neg_root_mean_squared_error', direction='backward', n_jobs=10)
                RFE_selector = SequentialFeatureSelector(select_model, cv=LeaveOneOut(), scoring='neg_root_mean_squared_error', direction='backward', n_jobs=len(anaylsis_X_train))
                anaylsis_X_train = RFE_selector.fit_transform(anaylsis_X_train, y_train)
                support_mask = RFE_selector.get_support()
                analysis_feature_names = [name for i,name in enumerate(analysis_feature_names) if support_mask[i]]

            X_train = np.concatenate([kept_X_train, anaylsis_X_train], axis=1)
            selected_feature_names = kept_feature_names + analysis_feature_names
        model.fit(X_train, y_train)
        if do_feature_selection:
            selected_feature_index = [index for index,name in enumerate(feature_names) if name in selected_feature_names]
            return model, selected_feature_names, selected_feature_index
        else:
            return model, feature_names, np.arange(len(feature_names))
    
    def predict(self, X, return_std):
        '''
        predict the performance on X
        '''
        X = self.scaler.transform(X)
        if self.selected_feature_index is not None:
            # use selected features if feature selection was used during fitting
            X = X[:,self.selected_feature_index]
        return self.model.predict(X, return_std=return_std)
    
    def evaluate_model_RFECV_allow_removal_concentration(self, model_type, X, y,feature_names, feature_selection=False, k_best_features=50, tol=0.1, selection_cv=10, correlation_metric='MI'):
        '''
        Evaluate the model error and uncertainty
        '''
        mae_list, rmse_list, r2_list = [], [], []
        mape_list, rank_error_list = [], []
        rmsce_list, ma_list = [], []
        total_selected_feature_names = []
        rkf = RepeatedKFold(n_repeats=10, n_splits=10, random_state=2024)
        total_cv_model_best_scores = []
        
        total_y_preds = []
        total_y_trues = []
        #rkf = KFold(n_splits=10, random_state=2024, shuffle=True)
        for loo_i, (train, test) in enumerate(rkf.split(X)):
            # X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33)
            if model_type == 'GPR':
                model = GaussianProcessRegressor(kernel= self.kernel, normalize_y=True, random_state=2024)
                select_model = GaussianProcessRegressor(kernel= self.kernel, normalize_y=True, random_state=2024)
            elif model_type == 'SVR':
                model = SVR(kernel= self.kernel)
                select_model = SVR()
            elif model_type == 'Elastic':
                model = ElasticNetCV(l1_ratio=[0.25,0.5,0.75], alphas=[0.01,0.1,1,5,10], random_state=2024, max_iter=10000)
                select_model = ElasticNet()
            elif model_type == 'linear':
                model = LinearRegression()
                select_model = LinearRegression()
            scaler = MinMaxScaler()
            # X_train, X_test = X[train], X[test]
            # remove the MD features that have high Pearson's r with the concentration features
            # kept_feature_indicies = [0, 1, 2]
            # Pearson_kept_feature_names = [feature_names[tmp_i] for tmp_i in kept_feature_indicies]
            # for feature_index in range(X_train.shape[1]):
            #     if feature_index in kept_feature_indicies:
            #         continue
            #     tmp_feature = X_train[:, feature_index]
            #     add_flag = True
            #     for tmp_i in [0, 1, 2]:
            #         c_feature = X_train[:, tmp_i]
            #         r = pearsonr(tmp_feature, c_feature)
            #         r = r.statistic
            #         if abs(r) >= threshold:
            #             add_flag = False
            #             break
            #     if add_flag:
            #         kept_feature_indicies.append(feature_index)
            #         Pearson_kept_feature_names.append(feature_names[feature_index])
            # X_train, X_test = X_train[:,kept_feature_indicies], X_test[:,kept_feature_indicies]
            y_train, y_test = y[train], y[test]
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
            if feature_selection:
                anaylsis_X_train = X_train
                anaylsis_X_test = X_test
                analysis_feature_names = feature_names
                if correlation_metric == 'MI':
                    selector = SelectKBest(mutual_info_regression, k=k_best_features)
                elif correlation_metric == 'MIC':
                    selector = SelectKBest(my_score_function, k=k_best_features)
                else:
                    raise Exception('Please select the right correlation metric!')   
                
                anaylsis_X_train = selector.fit_transform(anaylsis_X_train, y_train)
                anaylsis_X_test = selector.transform(anaylsis_X_test)
                support_mask = selector.get_support()
                analysis_feature_names = [name for i,name in enumerate(analysis_feature_names) if support_mask[i]]
                
                # use RFECV to eliminate some useless features
                if k_best_features >=2:
                    # only 2 more features need REFCV
                    select_model = copy.deepcopy(select_model)
                    # RFE_selector = SequentialFeatureSelector(RandomForestRegressor(n_jobs=10, n_estimators=50, random_state=2024), cv=LeaveOneOut(), scoring='neg_root_mean_squared_error', direction='backward', n_jobs=10)
                    RFE_selector = SequentialFeatureSelector(select_model, cv=LeaveOneOut(), scoring='neg_root_mean_squared_error', direction='backward', n_jobs=len(anaylsis_X_train))
                    anaylsis_X_train = RFE_selector.fit_transform(anaylsis_X_train, y_train)
                    anaylsis_X_test = RFE_selector.transform(anaylsis_X_test)
                    support_mask = RFE_selector.get_support()
                    analysis_feature_names = [name for i,name in enumerate(analysis_feature_names) if support_mask[i]]

                X_train = anaylsis_X_train
                X_test = anaylsis_X_test
                selected_feature_names = analysis_feature_names
                total_selected_feature_names.append(selected_feature_names)

            model.fit(X_train, y_train)
            if model_type == 'GPR':
                y_mean, y_std = model.predict(X_test, return_std=True)
                rmsce=0
                # rmsce = uct.root_mean_squared_calibration_error(
                #     y_mean, y_mean, y_test, recal_model=None
                # ) # Root mean squared calibration error
                ma = uct.miscalibration_area(y_mean, y_std, y_test, recal_model=None)
            else:
                y_mean = model.predict(X_test)
                rmsce = 0
                ma = 0
            
            total_y_preds.append(y_mean)
            total_y_trues.append(y_test)
            mape, mae, rmse, r2 = mean_absolute_percentage_error(y_test, y_mean), mean_absolute_error(y_test, y_mean), np.sqrt(mean_squared_error(y_test, y_mean)), r2_score(y_test, y_mean)
            rank_error = get_rank_error(y_test, y_mean)
            
            rmse_list.append(rmse)
            r2_list.append(r2)
            mae_list.append(mae)
            mape_list.append(mape)
            rank_error_list.append(rank_error)
            
            rmsce_list.append(rmsce)
            ma_list.append(ma)
        
        return rank_error_list, mae_list, rmse_list, r2_list, rmsce_list, ma_list, total_selected_feature_names, total_y_preds, total_y_trues

    def evaluate_model_RFECV(self, model_type, X, y, feature_names, feature_selection=False, k_best_features=50, tol=0.1, selection_cv=10, correlation_metric='MI'):
        '''
        Evaluate the model error and uncertainty
        '''
        mae_list, rmse_list, r2_list = [], [], []
        mape_list, rank_error_list = [], []
        rmsce_list, ma_list = [], []
        total_selected_feature_names = []
        rkf = RepeatedKFold(n_repeats=10, n_splits=10, random_state=2024)
        total_cv_model_best_scores = []
        
        total_y_preds = []
        total_y_trues = []
        #rkf = KFold(n_splits=10, random_state=2024, shuffle=True)
        for loo_i, (train, test) in enumerate(rkf.split(X)):
            # X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33)
            if model_type == 'GPR':
                model = GaussianProcessRegressor(kernel= self.kernel, normalize_y=True, random_state=2024)
                select_model = GaussianProcessRegressor(kernel= self.kernel, normalize_y=True, random_state=2024)
            elif model_type == 'SVR':
                model = SVR(kernel= self.kernel)
                select_model = SVR()
            elif model_type == 'Elastic':
                model = ElasticNetCV(l1_ratio=[0.25,0.5,0.75], alphas=[0.01,0.1,1,5,10], random_state=2024, max_iter=10000)
                select_model = ElasticNet()
            elif model_type == 'linear':
                model = LinearRegression()
                select_model = LinearRegression()
            scaler = MinMaxScaler()
            X_train, X_test = X[train], X[test]
            y_train, y_test = y[train], y[test]
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
            if feature_selection:
                kept_X_train, anaylsis_X_train = X_train[:,:3], X_train[:, 3:] # the recipe concentration is always used
                kept_X_test, anaylsis_X_test = X_test[:,:3], X_test[:, 3:] # the recipe concentration is always used
                kept_feature_names, analysis_feature_names = feature_names[:3], feature_names[3:]
                if correlation_metric == 'MI':
                    selector = SelectKBest(mutual_info_regression, k=k_best_features)
                elif correlation_metric == 'MIC':
                    selector = SelectKBest(my_score_function, k=k_best_features)
                else:
                    raise Exception('Please select the right correlation metric!')   
                
                anaylsis_X_train = selector.fit_transform(anaylsis_X_train, y_train)
                anaylsis_X_test = selector.transform(anaylsis_X_test)
                support_mask = selector.get_support()
                analysis_feature_names = [name for i,name in enumerate(analysis_feature_names) if support_mask[i]]
                
                # use RFECV to eliminate some useless features
                if k_best_features >=2:
                    # only 2 more features need REFCV
                    select_model = copy.deepcopy(select_model)
                    # RFE_selector = SequentialFeatureSelector(RandomForestRegressor(n_jobs=10, n_estimators=50, random_state=2024), cv=LeaveOneOut(), scoring='neg_root_mean_squared_error', direction='backward', n_jobs=10)
                    RFE_selector = SequentialFeatureSelector(select_model, cv=LeaveOneOut(), scoring='neg_root_mean_squared_error', direction='backward', n_jobs=len(anaylsis_X_train))
                    anaylsis_X_train = RFE_selector.fit_transform(anaylsis_X_train, y_train)
                    anaylsis_X_test = RFE_selector.transform(anaylsis_X_test)
                    support_mask = RFE_selector.get_support()
                    analysis_feature_names = [name for i,name in enumerate(analysis_feature_names) if support_mask[i]]

                X_train = np.concatenate([kept_X_train, anaylsis_X_train], axis=1)
                X_test = np.concatenate([kept_X_test, anaylsis_X_test], axis=1)
                selected_feature_names = kept_feature_names + analysis_feature_names
                total_selected_feature_names.append(selected_feature_names)

            model.fit(X_train, y_train)
            if model_type == 'GPR':
                y_mean, y_std = model.predict(X_test, return_std=True)
                rmsce=0
                # rmsce = uct.root_mean_squared_calibration_error(
                #     y_mean, y_mean, y_test, recal_model=None
                # ) # Root mean squared calibration error
                ma = uct.miscalibration_area(y_mean, y_std, y_test, recal_model=None)
            else:
                y_mean = model.predict(X_test)
                rmsce = 0
                ma = 0
            
            total_y_preds.append(y_mean)
            total_y_trues.append(y_test)
            mape, mae, rmse, r2 = mean_absolute_percentage_error(y_test, y_mean), mean_absolute_error(y_test, y_mean), np.sqrt(mean_squared_error(y_test, y_mean)), r2_score(y_test, y_mean)
            rank_error = get_rank_error(y_test, y_mean)
            
            rmse_list.append(rmse)
            r2_list.append(r2)
            mae_list.append(mae)
            mape_list.append(mape)
            rank_error_list.append(rank_error)
            
            rmsce_list.append(rmsce)
            ma_list.append(ma)
        
        return rank_error_list, mae_list, rmse_list, r2_list, rmsce_list, ma_list, total_selected_feature_names, total_y_preds, total_y_trues
    
    def evaluate_model(self, model_type, X, y,feature_names, feature_selection=False, k_best_features=50, tol=0.1, selection_cv=10, correlation_metric='MI'):
        '''
        Evaluate the model error and uncertainty
        '''
        mae_list, rmse_list, r2_list = [], [], []
        mape_list, rank_error_list = [], []
        rmsce_list, ma_list = [], []
        total_selected_feature_names = []
        rkf = RepeatedKFold(n_repeats=10, n_splits=10, random_state=2024)
        total_cv_model_best_scores = []
        #rkf = KFold(n_splits=10, random_state=2024, shuffle=True)
        for loo_i, (train, test) in enumerate(rkf.split(X)):
            # X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33)
            if model_type == 'GPR':
                model = GaussianProcessRegressor(kernel= self.kernel, normalize_y=True, random_state=2024)
                select_model = GaussianProcessRegressor()
            elif model_type == 'SVR':
                model = SVR(kernel= self.kernel)
                select_model = SVR()
            elif model_type == 'Elastic':
                model = ElasticNetCV(l1_ratio=[0.25,0.5,0.75], alphas=[0.01,0.1,1,5,10], random_state=2024, max_iter=10000)
                select_model = ElasticNet()
            elif model_type == 'linear':
                model = LinearRegression()
                select_model = LinearRegression()
            scaler = MinMaxScaler()
            X_train, X_test = X[train], X[test]
            y_train, y_test = y[train], y[test]
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
            if feature_selection:
                kept_X_train, anaylsis_X_train = X_train[:,:3], X_train[:, 3:] # the recipe concentration is always used
                kept_X_test, anaylsis_X_test = X_test[:,:3], X_test[:, 3:] # the recipe concentration is always used
                kept_feature_names, analysis_feature_names = feature_names[:3], feature_names[3:]
                if correlation_metric == 'MI':
                    selector = SelectKBest(mutual_info_regression, k=k_best_features)
                elif correlation_metric == 'MIC':
                    selector = SelectKBest(my_score_function, k=k_best_features)
                else:
                    raise Exception('Please select the right correlation metric!')   
                
                anaylsis_X_train = selector.fit_transform(anaylsis_X_train, y_train)
                anaylsis_X_test = selector.transform(anaylsis_X_test)
                support_mask = selector.get_support()
                analysis_feature_names = [name for i,name in enumerate(analysis_feature_names) if support_mask[i]]
                select_model = copy.deepcopy(select_model)

                X_train = np.concatenate([kept_X_train, anaylsis_X_train], axis=1)
                X_test = np.concatenate([kept_X_test, anaylsis_X_test], axis=1)
                selected_feature_names = kept_feature_names + analysis_feature_names
                total_selected_feature_names.append(selected_feature_names)
                # print(f'loop {loo_i} of 200')
                # print('Stage2_X_train', X_train.shape)
                # # for name in selected_feature_names:
                # #     print(name)
                # print('\n')
            model.fit(X_train, y_train)
            if model_type == 'GPR':
                y_mean, y_std = model.predict(X_test, return_std=True)
                rmsce=0
                # rmsce = uct.root_mean_squared_calibration_error(
                #     y_mean, y_mean, y_test, recal_model=None
                # ) # Root mean squared calibration error
                ma = uct.miscalibration_area(y_mean, y_std, y_test, recal_model=None)
            else:
                y_mean = model.predict(X_test)
                rmsce = 0
                ma = 0
            mape, mae, rmse, r2 = mean_absolute_percentage_error(y_test, y_mean), mean_absolute_error(y_test, y_mean), np.sqrt(mean_squared_error(y_test, y_mean)), r2_score(y_test, y_mean)
            rank_error = get_rank_error(y_test, y_mean)
            
            rmse_list.append(rmse)
            r2_list.append(r2)
            mae_list.append(mae)
            mape_list.append(mape)
            rank_error_list.append(rank_error)
            
            rmsce_list.append(rmsce)
            ma_list.append(ma)
        return rank_error_list, mape_list, mae_list, rmse_list, r2_list, rmsce_list, ma_list, total_selected_feature_names
        
    def fit_and_recommend(self, model_type, X_train, y_train, X_test, feature_names, feature_selection=False, k_best_features=50, tol=0.1, selection_cv=10, correlation_metric='MI'):
        total_selected_feature_names = []
        if model_type == 'GPR':
            model = GaussianProcessRegressor(kernel= self.kernel, normalize_y=True, random_state=2024)
            select_model = GaussianProcessRegressor(kernel= self.kernel, normalize_y=True, random_state=2024)
        elif model_type == 'SVR':
            model = SVR(kernel= self.kernel)
            select_model = SVR()
        elif model_type == 'Elastic':
            model = ElasticNetCV(l1_ratio=[0.25,0.5,0.75], alphas=[0.01,0.1,1,5,10], random_state=2024, max_iter=10000)
            select_model = ElasticNet()
        elif model_type == 'linear':
            model = LinearRegression()
            select_model = LinearRegression()
        scaler = MinMaxScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        if feature_selection:
            kept_X_train, anaylsis_X_train = X_train[:,:3], X_train[:, 3:] # the recipe concentration is always used
            kept_X_test, anaylsis_X_test = X_test[:,:3], X_test[:, 3:] # the recipe concentration is always used
            kept_feature_names, analysis_feature_names = feature_names[:3], feature_names[3:]
            if correlation_metric == 'MI':
                selector = SelectKBest(mutual_info_regression, k=k_best_features)
            elif correlation_metric == 'MIC':
                selector = SelectKBest(my_score_function, k=k_best_features)
            else:
                raise Exception('Please select the right correlation metric!')   
            
            anaylsis_X_train = selector.fit_transform(anaylsis_X_train, y_train)
            anaylsis_X_test = selector.transform(anaylsis_X_test)
            support_mask = selector.get_support()
            # anaylsis_X_test = anaylsis_X_test[:,selector.get_support(True)]
            analysis_feature_names = [name for i,name in enumerate(analysis_feature_names) if support_mask[i]]
            
            # use RFECV to eliminate some useless features
            if k_best_features >=2:
                # only 2 more features need REFCV
                select_model = copy.deepcopy(select_model)
                # RFE_selector = SequentialFeatureSelector(RandomForestRegressor(n_jobs=10, n_estimators=50, random_state=2024), cv=LeaveOneOut(), scoring='neg_root_mean_squared_error', direction='backward', n_jobs=10)
                RFE_selector = SequentialFeatureSelector(select_model, cv=LeaveOneOut(), scoring='neg_root_mean_squared_error', direction='backward', n_jobs=len(anaylsis_X_train))
                anaylsis_X_train = RFE_selector.fit_transform(anaylsis_X_train, y_train)
                anaylsis_X_test = RFE_selector.transform(anaylsis_X_test)
                support_mask = RFE_selector.get_support()
                analysis_feature_names = [name for i,name in enumerate(analysis_feature_names) if support_mask[i]]

            X_train = np.concatenate([kept_X_train, anaylsis_X_train], axis=1)
            X_test = np.concatenate([kept_X_test, anaylsis_X_test], axis=1)
            selected_feature_names = kept_feature_names + analysis_feature_names
            total_selected_feature_names.append(selected_feature_names)

        model.fit(X_train, y_train)
        if model_type == 'GPR':
            y_pred, y_std = model.predict(X_test, return_std=True)
            return y_pred, y_std, total_selected_feature_names, model, scaler
        else:
            y_pred = model.predict(X_test)
            return y_pred, None, total_selected_feature_names, model, scaler
    
            
class RF():
    def __init__(self, kernel=None) -> None:
        self.model = RandomForestRegressor(random_state=2024, n_estimators=10)
        self.scaler = StandardScaler()
    
    def fit(self, X, y):
        X = self.scaler.fit_transform(X)
        self.model.fit(X,y)
    
    def predict(self, X, return_std):
        '''
        predict the performance on X
        '''
        X = self.scaler.transform(X)
        return self.model.predict(X, return_std=return_std)
    
    def evaluate_model(self, X, y, fold=10, times=200, feature_selection=False):
        '''
        Evaluate the model error and uncertainty
        '''
        test_ratio = 1/fold
        rmse_list, r2_list = [], []
        
        for _ in range(times):
            model = RandomForestRegressor(random_state=2024, n_estimators=10)
            scaler = StandardScaler()
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_ratio)
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
            if feature_selection:
                # select features using Lasso
                selector = SelectFromModel(Lasso(alpha=0.5,random_state=2024))
                X_train = selector.fit_transform(X_train, y_train)
                X_test = selector.transform(X_test)
            
            model.fit(X_train, y_train)
            y_mean = model.predict(X_test)
            rmse, r2 = np.sqrt(mean_squared_error(y_test, y_mean)), r2_score(y_test, y_mean)
            
            rmse_list.append(rmse)
            r2_list.append(r2)
            
        
        return rmse_list, r2_list

        
    def recommend(self, X, alphas, opt_num):
        pred_mean, pred_std = self.predict(X, True)
        # recommend based on UCB function using mutiple alpha values
        total_recommended_recipes = {}
        for alpha in alphas:
            score_list = pred_mean + alpha * pred_std
            opt_index = score_list.argsort()[-opt_num:][::-1]
            recommended_recipes = X[opt_index]
            selected_score_list = [score_list[i] for i in opt_index]
            recipe_score_pairs = zip(recommended_recipes, selected_score_list)
            total_recommended_recipes[alpha] = recipe_score_pairs
        return total_recommended_recipes
            
            
        
        
        
    
    
        
    