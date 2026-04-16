import pandas as pd
import numpy as np
import pycaret.regression


def fillzero(data):
    #결측치를 0으로 채워주는 함수#
    return data.fillna(0)


def search_missing_value(data):
    import pandas as pd
    col = list(data.columns)
    missing_series = data.isnull().sum()
    missing_cols = []
    for i in col:
        if missing_series[i]!=0:
            missing_cols.append(i)
        else:
            missing_series = missing_series.drop(i)
    return missing_cols,missing_series

def interpolation(data,target,method): #target = missing_cols
    import pandas as pd
    for i in range(len(target)):
        data[target[i]] = data[target[i]].interpolate(method = method[i])
    return data

# 회귀 평가 기준
from scipy.stats import iqr

def recommend_metric(data):
    # IQR을 사용하여 이상치를 찾습니다.
    Q1 = np.percentile(data, 25)
    Q3 = np.percentile(data, 75)
    IQR = iqr(data)
    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = [point for point in data if point < lower_bound or point > upper_bound]
    
    ratio_outliers = len(outliers) / len(data)
    
    # 이상치가 5% 이상일 경우
    if ratio_outliers > 0.05:
        return "MAE"
    # 이상치가 적을 경우
    else:
        return "MSE" 



#pycaret 함수
def setup(data, target, train, use_gpu, outliar, fold):
    return pycaret.regression.setup(data, target=target, session_id=123, train_size=train, use_gpu=use_gpu, remove_outliers=outliar,fold=5)


def save_df():
    results = pycaret.regression.pull()
    return results


def compare(target_model_list):
    return pycaret.regression.compare_models(include=target_model_list)

def tune_all_models(model_ids, opt, model_names):
    tuned_models = {}
    results_list = []
    
    for idx, model_id in enumerate(model_ids):
        model = pycaret.regression.create_model(model_id)
        tuned_model = pycaret.regression.tune_model(model, optimize=opt, choose_better=True)
        tuned_models[model_id] = tuned_model
        
        # 모델의 결과를 가져옵니다.
        model_results = pycaret.regression.pull()  # 마지막 실행 결과 가져오기
        model_result_row = model_results.iloc[-1].copy()  # 마지막 행이 현재 모델의 결과
        
        # 모델의 이름을 추가합니다.
        model_result_row['Model Name'] = model_names[idx]  # 현재 모델의 이름을 추가
        
        results_list.append(model_result_row)

    # 결과를 데이터프레임으로 변환
    results_df = pd.concat(results_list, axis=1).T  # Series를 합쳐서 DataFrame으로 변환
    return tuned_models, results_df.sort_values(by=opt,ascending=False)


def tune(model, opt):
    return pycaret.regression.tune_model(model, optimize=opt, choose_better=True)


def Blend(arr):
    arr[0] = pycaret.regression.create_model(arr[0])
    arr[1] = pycaret.regression.create_model(arr[1])
    arr[2] = pycaret.regression.create_model(arr[2])
    return pycaret.regression.blend_models([arr[0], arr[1], arr[2]])


def single(name):
    return pycaret.regression.create_model(name)


def single_visual(df):
    visual = df.iloc[0:9]
    return visual.plot()


def evaluate(model):
    return pycaret.regression.evaluate_model(model)


def shap(model):
    return pycaret.regression.interpret_model(model)


def prediction(model):
    return pycaret.regression.predict_model(model)


def save_model(model, name):
    return pycaret.regression.save_model(model, name)


def load(name):
    return pycaret.regression.load_model(name)

