# 필요한 라이브러리 및 모듈 임포트
import funcRegression as fr
import pandas as pd
import time
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from yellowbrick.regressor import ResidualsPlot, PredictionError
from sklearn.base import clone


st.set_option('deprecation.showPyplotGlobalUse', False)

st.markdown("# Regression")
st.sidebar.markdown("# Regression")

if "regression_disabled" not in st.session_state:
    st.session_state.regression_disabled = True

# 모델과 메트릭 관련 CSV 파일 불러오기
model_list = pd.read_csv("./model_list_pycaret_reg.csv",index_col=0)
only_id = list(model_list['ID'])
metric = pd.read_csv("./metrics.csv",index_col=0)
metrics = list(metric['ID'])
data=None

# 파일 업로더의 콜백 함수
def uploader_callback():
    if st.session_state.regression_disabled == False:
        st.session_state.regression_disabled = True

# 파일 업로더 위젯 생성
data = st.file_uploader(
    label='regression file upload',
    on_change=uploader_callback,
    key='regression file_uploader'
)

method_box = []
analysis_data = None


# 사용자가 파일을 업로드한 경우
if data is not None:
    data = pd.read_csv(data, encoding= 'utf-8')
    st.subheader('Original Data Head')  # 원본 데이터의 상위 5행 표시
    with st.expander("data"):
        st.write(data.head())
        
    # 데이터 전처리 관련 정보 표시
    st.subheader('Data Pre-processing')
        
    analysis_data = fr.fillzero(data)  # 결측값 처리 -> 결측값 문제를 어떻게 해결하면 좋지?

    st.subheader('Parameter')
    target_col = st.selectbox('Select the target column', analysis_data.columns)  # 목표변수 선택
    use_gpu = st.checkbox("Use GPU")  # GPU 사용 여부 선택
    remove_outliers = st.checkbox("Remove Outliers")  # Outlier 제거 여부 선택 -> 두개의 경우를 결과로전부 보여주는 건 어떤가?
    train_size = st.slider('Select train size ratio', min_value=0.1, max_value=0.9, value=0.7, step=0.1)  # 훈련 데이터 크기 선택
    # train set의 size를 데이터에 따라 알아서 설정?

    # 이 함수는 일단 여따 적어놓고 모듈화 진행할거
    # 데이터 상에 날짜-시간 문자열을 변환해주는 함수
    def handle_datetime_columns(df):
        datetime_cols = df.select_dtypes(include=[object]).apply(pd.to_datetime, errors='ignore').columns
        for col in datetime_cols:
            try:
                df[col] = pd.to_datetime(df[col]).astype(int) / 1e9
            except:
                df[col + '_year'] = pd.to_datetime(df[col]).dt.year
                df[col + '_month'] = pd.to_datetime(df[col]).dt.month
                df[col + '_day'] = pd.to_datetime(df[col]).dt.day
                df[col + '_hour'] = pd.to_datetime(df[col]).dt.hour
                df[col + '_minute'] = pd.to_datetime(df[col]).dt.minute
                df.drop(columns=[col], inplace=True)
        return df
    
    analysis_data = handle_datetime_columns(analysis_data)

    # Scatter Plot
    st.subheader('Data Visualization')
    with st.expander("Scatter Plot"):
        selected_feature = st.selectbox('Select a feature for scatter plot', analysis_data.columns.drop(target_col), key='feature_select')
        fig, ax = plt.subplots()
        ax.scatter(analysis_data[selected_feature], analysis_data[target_col])
        ax.set_xlabel(selected_feature)
        ax.set_ylabel(target_col)
        st.pyplot(fig)

    # Correlation Heatmap
    with st.expander("Correlation Heatmap"):
        numeric_data = analysis_data.select_dtypes(include=['float64', 'int64'])
        correlation_matrix = numeric_data.corr()
        
        fig_corr, ax_corr = plt.subplots(figsize=(10, 8))
        ax_corr = plt.imshow(correlation_matrix, cmap='coolwarm', interpolation='nearest')
        plt.colorbar(ax_corr)
        labels = numeric_data.columns
        plt.xticks(range(len(correlation_matrix.columns)), correlation_matrix.columns, rotation=45)
        plt.yticks(range(len(correlation_matrix.columns)), correlation_matrix.columns)
        st.pyplot(fig_corr)

    # pycaret으로 모델 비교
    if st.button("PyCaret"):
        fr.setup(analysis_data, target_col, train_size, use_gpu, remove_outliers, fold=5)
    
    # 모든 모델을 튜닝하고 결과를 가져옵니다.
        opt_metric = fr.recommend_metric(analysis_data[target_col].values)
        #opt_metric은 이상치의 비율에 따라 mse로 할지, mae로 할지 선정
        tuned_models, results_sorted = fr.tune_all_models(only_id, opt_metric, only_id)
    
    # 튜닝 결과를 지정된 평가 기준에 따라 오름차순으로 정렬합니다.
        results_sorted = results_sorted.sort_values(by=opt_metric, ascending=True)
    
        st.write(f"Models sorted by {opt_metric}:")
        st.write(results_sorted[['Model Name', opt_metric]])
    
        best_model = results_sorted.iloc[0]['Model Name']
        st.write(f"The best model based on {opt_metric} is {best_model}.")

    # 모델 결과 해석 part
    # Residual Plot and Prediction Error Plot for the Best Model
    if 'tuned_models' in locals() and 'best_model' in locals():
        best_tuned_model_clone = clone(tuned_models[best_model])  # 모델 복제 (원본 모델 변경 방지)
        
        # 데이터를 훈련 세트와 테스트 세트로 분할
        X = analysis_data.drop(target_col, axis=1)
        y = analysis_data[target_col]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=1-train_size, random_state=42)

        # 최적의 모델로 예측 수행
        best_tuned_model_clone.fit(X_train, y_train)
        y_pred = best_tuned_model_clone.predict(X_test)

        st.subheader('Model Visualization')
        # Residual Plot
        residuals = y_test - y_pred
        with st.expander('Residual Plot'):
            plt.figure(figsize=(10,6))
            sns.scatterplot(x=y_pred, y=residuals)
            plt.axhline(y=0, color='r', linestyle='--')
            plt.title('Residual Plot')
            plt.xlabel('Predicted Values')
            plt.ylabel('Residuals')
            st.pyplot()

        # Prediction Error Plot
        with st.expander('Prediction Error Plot'):
            plt.figure(figsize=(10,6))
            sns.scatterplot(x=y_test, y=y_pred)
            plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='r', linestyle='--') # identity line
            plt.title('Prediction Error Plot')
            plt.xlabel('True Values')
            plt.ylabel('Predicted Values')
            st.pyplot()
