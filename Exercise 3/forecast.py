import pandas as pd
import pickle

# Configuration
log_path = '00_accuracy_log.csv'
input_path = '01_raw_202202.csv'
scaler = '03_scaler.pkl'
feature_select = '04_fs.pkl'
saved_model = '05_best_model_2.pkl'
target_feature = "production" # target feature
lag_window = 12 # months of lag period
blind_history = 1 # months of blind history gap, where data is not available
forecast_gap = 0 # months of blind forecast gap, where forecast is too near to be useful
forecast_window = 3 # months to be forecasted

# Generate derivative features
def generate_features(input_path, forecast_window, blind_history, forecast_gap, lag_window):
    feature_list = []

    # Load path
    df = pd.read_csv(input_path, parse_dates=['date'], dayfirst=True)
    df['date'] = pd.to_datetime(df['date'], format='%Y-%m-%d')
    df.sort_values(by='date', inplace=True)
    
    # Generate the necessary date
    forecast_point = pd.to_datetime(df['date'].agg(max), format='%Y-%m-1') + pd.DateOffset(months=blind_history)
    forecast_start_date = pd.to_datetime(forecast_point, format='%Y-%m-1') + pd.DateOffset(months=forecast_gap)
    forecast_start_YM = forecast_start_date.strftime('%Y%m')
    forecast_end_date = pd.to_datetime(forecast_point, format='%Y-%m-1') + pd.DateOffset(months=forecast_window)

    print(f"Forecast Point: {forecast_point}")
    print(f"Forecast Start: {forecast_start_date}")
    print(f"Forecast End: {forecast_end_date}")

    # Generate new date rows with YYYY-MM-1 format
    forecast_date = pd.date_range(start=forecast_point, end=forecast_end_date, freq="MS").strftime("%Y-%m-1")

    # Create a DataFrame with empty values for other columns
    forecast_rows = pd.DataFrame({col: [None] * len(forecast_date) for col in df.columns})  # Empty values for all columns
    forecast_rows["date"] = forecast_date  # Assign the new dates
    forecast_rows["date"] = pd.to_datetime(forecast_rows["date"])

    # Concatenate, sort, and reset index
    df = pd.concat([df, forecast_rows], ignore_index=True).sort_values(by="date").reset_index(drop=True)

    # Create Lag and Moving Average
    for col in df.columns:
        if col != 'date':
            # Moving average of last 12 months
            feature_list.append(df[col].shift(blind_history+forecast_window).rolling(12).mean().rename(f'{col}_12m_ma'))
            
            # Lag features
            for lag in range(blind_history+forecast_window, blind_history+forecast_window+lag_window):
                feature_list.append(df[col].shift(lag).rename(f'{col}_lag{lag}'))
    
    df = pd.concat([df] + feature_list, axis=1)
    df = df.drop(columns=['age', 'area', 'palm_stand', 'fertiliser', 'rainfall', 'rainday'], errors='ignore') # drop original features

    # Generate Training and Forecast Dataset
    pred_df = df[(df['date'] >= forecast_start_date) & (df['date'] <= forecast_end_date)]
    pred_df = pred_df.drop(columns=['production'])
    print(f"{pred_df}")
    
    return forecast_point, forecast_start_date, forecast_start_YM, forecast_end_date, pred_df

# Generate prediction
def generate_predictions(pred_df, scaler, feature_select, log_file, saved_model, forecast_point, forecast_start, forecast_start_YM, forecast_end):
    # Load the saved model
    with open(saved_model, "rb") as model_file:
        model = pickle.load(model_file)  # Now 'model' is an actual model object
    
    # Load selected features from feature selection step
    selected_features = pickle.load(open(feature_select, "rb"))

    # Ensure selected_features only contains valid column names
    selected_features = [f for f in selected_features if f in pred_df.columns]

    # Ensure only selected feature columns + date exist
    columns_to_keep = ['date'] + selected_features
    
    # Select only available columns from the dataset
    prediction_input = pred_df[[col for col in columns_to_keep if col in pred_df.columns]]

    # Apply scaler from scaler selection step
    selected_scalers = pickle.load(open(scaler,"rb")) 

    # Apply scalers to selected features
    for col in selected_features:
        if col in selected_scalers and col in prediction_input.columns:
            prediction_input.loc[:, col] = selected_scalers[col].transform(prediction_input[[col]])

    # Ensure predictions match expected length
    prediction_date = prediction_input['date']
    # Convert selected features to numeric
    feature_data = prediction_input.drop(columns=['date']).apply(pd.to_numeric, errors='coerce')
    
    predictions = model.predict(feature_data)

    predict_output = pd.DataFrame({
        'date': prediction_date, 
        'pred_production': predictions
    })
    
    predicted_df = pd.merge(prediction_input, predict_output, on="date", how="inner")
    predicted_df.dropna(inplace=True)

    # Load forecast date and Append
    log_df = pd.read_csv(log_file)
    last_row = log_df.iloc[-1][["model", "param", "train_start", "train_end", "train_acc_rmse"]].copy()
    last_row["date"] = pd.to_datetime('today').strftime("%Y-%m-%d")
    log_df = pd.concat([log_df, pd.DataFrame([last_row])], ignore_index=True)
    log_df.loc[log_df["date"] == pd.to_datetime('today').strftime("%Y-%m-%d"), 
               ["forecast_point", "forecast_start", 
                "forecast_end"]] = [forecast_point.strftime("%Y-%m-%d"), 
                                    forecast_start.strftime("%Y-%m-%d"), 
                                    forecast_end.strftime("%Y-%m-%d")]
    log_df.to_csv(log_path, index=False)

    # Save to CSV
    predicted_df.to_csv(f"02_predicted_{forecast_start_YM}.csv", index=False)
    print(f"Prediction input file saved as '02_pred_{forecast_start_YM}.csv'.")    

    return predicted_df

if __name__ == "__main__":
    forecast_point, forecast_start_date, forecast_start_YM, forecast_end_date, pred_df = generate_features(input_path, forecast_window, blind_history, forecast_gap, lag_window)
    predicted_df = generate_predictions(pred_df, scaler, feature_select, log_path, saved_model, forecast_point, forecast_start_date, forecast_start_YM, forecast_end_date)
