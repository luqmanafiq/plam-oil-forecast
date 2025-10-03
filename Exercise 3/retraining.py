import os
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler, MinMaxScaler, PowerTransformer
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import root_mean_squared_error

# Configuration
log_path = '00_accuracy_log.csv'
train_input_path = '01_raw_202202.csv'
target_feature = "production" # target feature
lag_window = 12 # months of lag period
blind_history = 1 # months of blind history gap, where data is not available
forecast_gap = 0 # months of blind forecast gap, where forecast is too near to be useful
forecast_window = 3 # months to be forecasted

# Generate derivative features efficiently
def generate_features(file_path, forecast_window, blind_history, forecast_gap, lag_window):
    feature_list = []

    # Load path
    df = pd.read_csv(file_path, parse_dates=['date'], dayfirst=True)
    df['date'] = pd.to_datetime(df['date'], format='%Y-%m-%d')
    df.sort_values(by='date', inplace=True)
    
    # Generate the necessary date
    train_start_date, train_end_date = df['date'].agg(['min', 'max'])
    forecast_point = pd.to_datetime(train_end_date, format='%Y-%m-1') + pd.DateOffset(months=blind_history)
    forecast_start_date = pd.to_datetime(forecast_point, format='%Y-%m-1') + pd.DateOffset(months=forecast_gap)
    forecast_start_YM = forecast_start_date.strftime('%Y%m')
    forecast_end_date = pd.to_datetime(forecast_point, format='%Y-%m-1') + pd.DateOffset(months=forecast_window)

    print(f"Train Start Date: {train_start_date}")
    print(f"Train End Date: {train_end_date}")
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
    train_df = df[(df['date'] >= train_start_date) & (df['date'] <= train_end_date)]
    train_df = train_df.copy()
    train_df.dropna(inplace=True)
    pred_df = df[(df['date'] >= forecast_start_date) & (df['date'] <= forecast_end_date)]
    pred_df = pred_df.drop(columns=['production'])
    
    return forecast_point, forecast_start_date, forecast_start_YM, forecast_end_date, train_df, pred_df

# Scaling data of the training set
def scale_data(train_df):
    
    # Exclude 'date' and 'production' (target) from scaling
    features = train_df.drop(columns=['date', 'production'], errors='ignore')

    # Dictionary to store applied scalers
    scalers = {}
    transformed_features = pd.DataFrame(index=train_df.index) # Preserve original index
    
    # Analyze and transform each feature
    for col in features.columns:
        data = features[col].dropna()  # Ignore NaNs for analysis
        
        # Compute skewness
        skewness = data.skew()
        print(f"Feature: {col} | Skewness: {skewness:.2f}")

        # Choose scaler based on skewness
        if abs(skewness) < 0.5:
            scaler = StandardScaler()
            print(f"{col}: StandardScaler applied (normal distribution)")
        elif abs(skewness) < 2:
            scaler = MinMaxScaler()
            print(f"{col}: MinMaxScaler applied (moderate skew)")
        else:
            scaler = PowerTransformer(method='box-cox')
            print(f"{col}: PowerTransformer applied (highly skewed)")

        # Fit and transform feature
        transformed_features[col] = scaler.fit_transform(features[[col]]).flatten()

        # Store scaler for future use
        scalers[col] = scaler

     # Ensure 'date' and 'production' exist before merging
    columns_to_keep = [col for col in ['date', 'production'] if col in train_df.columns]

    # Restore 'date' and 'production' (if available) and merge with transformed features
    train_df_scaled = pd.concat([train_df[columns_to_keep], transformed_features], axis=1)

    # Save scaler object
    with open('03_scaler.pkl', 'wb') as f:
        pickle.dump(scalers, f)

    # Save scaled dataset
    print("scaler saved as '03_scaler.pkl'")

    return train_df_scaled

# Feature selection with XGBoost
def feature_selection(train_df_scaled):
    X = train_df_scaled.drop(columns=['date', 'production'])
    y = train_df_scaled['production']
    model = XGBRegressor()
    model.fit(X, y)
    importance = model.feature_importances_
    selected_features = X.columns[importance > np.percentile(importance, 90)]
    print(f"Selected Features: {selected_features}")
    train_df_reduced = train_df_scaled[['date', 'production'] + list(selected_features)]
    pickle.dump(selected_features, open("04_fs.pkl", "wb"))

    return train_df_reduced

# Train and save best model
def train_model(log_path, train_df_reduced, target_col, test_size, blind_history):

    # Ensure the dataset is sorted by date
    train_df_reduced = train_df_reduced.sort_values(by="date")
    train_df_reduced = train_df_reduced.set_index("date")  # Set date as index
    train_start_date = train_df_reduced.index.min().strftime("%Y-%m-%d")  # Extract earliest train date
    train_end_date = train_df_reduced.index.max().strftime("%Y-%m-%d")  # Extract latest train date

    # Define features and target variable
    X = train_df_reduced.drop(columns=[target_col])  # All features except target
    y = train_df_reduced[target_col]

    # Define the backtest windows (rolling approach)
    n_splits = 3  # train-test splits
    tscv = TimeSeriesSplit(n_splits=n_splits, test_size=test_size, gap=blind_history)

    # Hyperparameter tuning grid
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.001, 0.01, 0.1]
    }

    best_params = None # Store best parameters
    latest_rmse = None  # Store the RMSE of the latest fold

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        print(f"Training fold {fold + 1}...")

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Model with hyperparameter tuning
        model = XGBRegressor(objective="reg:squarederror", random_state=42)
        grid_search = GridSearchCV(
            model, param_grid, scoring="neg_root_mean_squared_error", 
            cv=10, verbose=1, n_jobs=-1
        )
        grid_search.fit(X_train, y_train)

        # Get the best model
        best_model = grid_search.best_estimator_

        # Evaluate performance
        y_pred = best_model.predict(X_test)
        latest_rmse = root_mean_squared_error(y_test, y_pred)
        # rmse_scores.append(rmse)

        print(f"Fold {fold + 1} - RMSE: {latest_rmse:.4f}")

        # Store best hyperparameters
        best_params = grid_search.best_params_

    print(f"\nLatest RMSE: {latest_rmse:.4f}")
    print(f"Best Parameters: {best_params}")

    # Retrain on full dataset up to latest
    print(f"\nRetraining final model on full dataset up to {train_end_date}...")
    final_model = XGBRegressor(**best_params, objective="reg:squarederror", random_state=42)
    final_model.fit(X, y)

    # Determine the next model numbering
    log_df = pd.read_csv(log_path)

    if os.path.exists(log_path):
        log_df = pd.read_csv(log_path)
        existing_models = log_df["model"].str.extract(r"best_model_(\d+)\.pkl").dropna().astype(int)
        next_model_number = existing_models.max().values[0] + 1 if not existing_models.empty else 0
    else:
        next_model_number = 0

    # Save the best model
    model_filename = f"05_best_model_{next_model_number}.pkl"
    with open(model_filename, "wb") as f:
        pickle.dump(final_model, f)
    print(f"New best model saved as {model_filename}")

    # Create new entry for log file
    log_df = pd.read_csv(log_path)
    new_row = pd.DataFrame([{
        "date": pd.Timestamp.today().strftime("%Y-%m-%d"),
        "model": model_filename, "param": best_params,
        "train_start": train_start_date, "train_end": train_end_date, "train_acc_rmse": latest_rmse,
        "forecast_point": None, "forecast_start": None, "forecast_end": None,
        "mae_percent": None
    }])
    log_df = pd.concat([log_df, new_row], ignore_index=True) 

    # Save the updated log file
    log_df.to_csv(log_path, index=False)
    print(f"Best Model, Parameters, and Training Accuracy Log updated: {log_path}")

    return final_model, model_filename

# Generate prediction
def generate_predictions(pred_df, log_file, model_filename, forecast_point, forecast_start, forecast_start_YM, forecast_end):
    # Load selected features from feature selection step
    selected_features = pickle.load(open("04_fs.pkl", "rb"))

    # Ensure selected_features only contains valid column names
    selected_features = [f for f in selected_features if f in pred_df.columns]

    # Ensure only selected feature columns + date exist
    columns_to_keep = ['date'] + selected_features
    
    # Select only available columns from the dataset
    prediction_input = pred_df[[col for col in columns_to_keep if col in pred_df.columns]]

    # Apply scaler from scaler selection step
    selected_scalers = pickle.load(open("03_scaler.pkl","rb")) 

    # Apply scalers to selected features
    for col in selected_features:
        if col in selected_scalers and col in prediction_input.columns:
            prediction_input.loc[:, col] = selected_scalers[col].transform(prediction_input[[col]])

    # Ensure predictions match expected length
    prediction_date = prediction_input['date']
    # Convert selected features to numeric
    feature_data = prediction_input.drop(columns=['date']).apply(pd.to_numeric, errors='coerce')
    predictions = saved_model.predict(feature_data)

    predict_output = pd.DataFrame({
        'date': prediction_date, 
        'pred_production': predictions
    })
    
    predicted_df = pd.merge(prediction_input, predict_output, on="date", how="inner")
    predicted_df.dropna(inplace=True)

    # Append forecast date
    log_df = pd.read_csv(log_file)
    log_df.loc[log_df["model"] == model_filename, 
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
    forecast_point, forecast_start_date, forecast_start_YM, forecast_end_date, train_df, pred_df = generate_features(train_input_path, forecast_window, blind_history, forecast_gap, lag_window)
    train_df_scaled = scale_data(train_df)
    df_reduced = feature_selection(train_df_scaled)
    saved_model, model_filename = train_model(log_path, df_reduced, target_feature, forecast_window, blind_history)
    predicted_df = generate_predictions(pred_df, log_path, model_filename, forecast_point, forecast_start_date, forecast_start_YM, forecast_end_date)
