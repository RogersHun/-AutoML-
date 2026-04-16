    import lightautoml.automl.presets.tabular_presets as tabular
    from lightautoml.tasks import Task

    # LightAutoML 설정 및 모델 비교
    if st.button("LightAutoML"):

        # 데이터 분할 (PyCaret에서 설정한 train_size를 기준으로 분할)
        from sklearn.model_selection import train_test_split
        X = analysis_data.drop(target_col, axis=1)
        y = analysis_data[target_col]
        X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=train_size)

        # Train data를 LightAutoML 형식에 맞게 변환
        train_data = X_train.copy()
        train_data[target_col] = y_train
        metric_mapping = {
        'MSE': 'mse',
        'MAE': 'mae'
        }

        recommended_metric = fr.recommend_metric(y_test.values)
        mapped_metric = metric_mapping.get(recommended_metric, recommended_metric)

        # model_list_lightautoml_reg.csv 파일 불러오기
        model_list_df = pd.read_csv("model_list_lightautoml_reg.csv")
        
        # 결과를 저장할 DataFrame 초기화
        results = []

        for idx, row in model_list_df.iterrows():
            model_id = row['ID']
            model_name = row['Name']

            # LightAutoML 설정 (특정 모델만 사용)
            task = Task('reg', metric=mapped_metric)
            automl = tabular.TabularAutoML(task=task, timeout=120, cpu_limit=1, general_params={'use_algos': [model_id]})
            automl.fit_predict(train_data, roles={'target': target_col})

            # 예측
            test_data = X_test.copy()
            preds = automl.predict(test_data)

            # 성능 평가
            if recommended_metric == "MSE":
                from sklearn.metrics import mean_squared_error
                error = mean_squared_error(y_test, preds.data[:, 0])
            elif recommended_metric == "MAE":
                from sklearn.metrics import mean_absolute_error
                error = mean_absolute_error(y_test, preds.data[:, 0])
            
            results.append({"Model Name": model_name, recommended_metric: error})

        # 결과를 DataFrame으로 변환
        results_df = pd.DataFrame(results).sort_values(by=recommended_metric, ascending=True)

        # 결과 출력
        st.write(f"Models sorted by {recommended_metric}:")
        st.write(results_df)

        best_model = results_df.iloc[0]['Model Name']
        st.write(f"The best model based on {recommended_metric} is {best_model}.")