import pandas as pd
from sklearn.metrics import root_mean_squared_error

# Configuration
log_path = '00_accuracy_log.csv'
actual_path = '01_raw_202202.csv'
pred_path = '02_predicted_202202.csv'
target_feature = "production" # target feature
lag_window = 12 # months of lag period
blind_history = 1 # months of blind history gap, where data is not available
forecast_gap = 0 # months of blind forecast gap, where forecast is too near to be useful
forecast_window = 3 # months to be forecasted

# Calculate accuracy of prediction
def accuracy_log(actual_file, predicted_file, log_file):
    
    # Load actual and predicted data
    actual_df = pd.read_csv(actual_file, parse_dates=['date'], dayfirst=True)
    predicted_df = pd.read_csv(predicted_file,parse_dates=['date'], dayfirst=True)

    actual_df['date'] = pd.to_datetime(actual_df['date']).dt.strftime('%Y-%m-%d')
    predicted_df['date'] = pd.to_datetime(predicted_df['date']).dt.strftime('%Y-%d-%m')

    actual_df['date'] = pd.to_datetime(actual_df['date'])
    predicted_df['date'] = pd.to_datetime(predicted_df['date'])
    predicted_df = predicted_df[predicted_df['date'].dt.day == 1]

    actual_df.sort_values(by='date', inplace=True)    
    predicted_df.sort_values(by='date', inplace=True)

    # Convert date column to datetime format
    actual_df["date"] = pd.to_datetime(actual_df["date"])
    predicted_df["date"] = pd.to_datetime(predicted_df["date"])

    # Merge data on the 'date' column
    merged_df = pd.merge(actual_df, predicted_df, on="date", how="inner")
    merged_df.dropna(inplace=True)
    print(f"Actual: {actual_df}")
    print(f"Predicted: {predicted_df}")
    print(f"Merged: {merged_df}")

    # Extract actual and predicted values
    y_actual = merged_df["production"]
    y_predicted = merged_df["pred_production"]

    # Compute accuracy metrics
    holdout_mae = round(root_mean_squared_error(y_actual, y_predicted),4)
    mae_percent = (holdout_mae / abs(y_actual).mean()) * 100

    # Load Accuracy Log File and Append
    log_df = pd.read_csv(log_file)
    latest_index = log_df[log_df["mae_percent"].isna()].index.max()
    log_df.at[latest_index, "mae_percent"] = float(mae_percent)

    # Save updated accuracy log
    log_df.to_csv(log_file, index=False)
    print(f"Accuracy metrics logged in {log_df}")

    return log_df

if __name__ == "__main__":
    accuracy_log(actual_path, pred_path, log_path)
