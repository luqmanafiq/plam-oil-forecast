## Exercise 1
The first dataset provided are 5 dependent variables listed as y1 to y5 and 17 independent variables 
listed as x1 to x17. Please produce the best estimation (evaluated using R2 and RMSE) for all the 
independent variables using any single or combination (univariate or multivariate) dependent 
variables via any machine learning algorithms. 
Files Provided
• Exercise1.csv
Submission
• Output file including the predicted (y1pred to Y5pred) and actual (y1 to y5) values, along with the
R
2 and RMSE
• An executable file or a script file of your working code that could be tested on another 
window-based platform
## Exercise 2
The second dataset provided are a satellite image subset of immature palms area. Please apply a filter 
to the image to enhance the shadow of the palms (grayish-black in color) while supressing the palm 
brightness. Afterwards, please mark each palm shadow and consequently count the number of the 
shadow as to count the palm. 
Files Provided
• Exercise2.TIF (image file)
• Exercise2.aux (auxiliary file)
Submission
• Number of palms detected
• Output files including the filtered image and the marking on the canopy shadow
• An executable file or a script file of your working code that could be tested on another 
window-based platform
## Exercise 3
A Data Scientist has developed a model that forecast the monthly production in MT (target) of oil palm 
bunches for the next 3 months. The raw file (csv) with the target and other features is automatically
updated at the 15th day of every month. Assuming the model was first deployed in Dec-21, the model 
will take in the raw file (data until Nov-21), generate the necessary features, scale the data and select 
the necessary features to forecast the production of the next 4 months starting with the current 
month (Dec-21 to Marc-22), where the current month forecast is the holdout for measuring the 
accuracy of the model. These processes should be automated on the 16th day of the month:
1. Monitor model accuracy – Compute percentage MAE using the latest available actual data 
and log it.
2. If accuracy ≥ 10% – Trigger retraining, update the model, generate a new 4-month forecast, 
deploy the latest model, and log the information.
3. If accuracy < 10% – Use the existing model from docker to forecast the production for the 
next 4 months and log the information.
As a ML Programmer, you are required to implement MLOps, and simulate the process assuming it is 
now 16-Mar-22, with latest data available up to Feb-22.
1. Model Accuracy Monitoring:
• Compute percentage MAE for Feb-22 using the accuracy.py script
• Log percentage MAE in the ‘mae_percent’ column of latest row of
00_accuracy_log.csv
2. Conditional Model Retraining & Deployment
• If percentage MAE ≥ 10%:
i. Retrain the model using retraining.py script with 01_raw_202202.csv.
ii. Save the updated model
iii. Generate a new forecast for Mar-22 to Jun-22
iv. Log the model entry into 00_accuracy_log.csv
v. Deploy the latest model automatically
• If percentage MAE < 10%:
i. Run forecast.py script on 01_raw_202201.csv using the previous model to 
forecast production for Mar-22 to Jun-22.
ii. Log the model forecast entry into 00_accuracy_log.csv
3. API Development – Implement endpoints for:
• /monitor – Logs percentage MAE.
• /retrain – Triggers retraining if percentage MAE ≥ 10%.
• /deploy – Deploys the latest model if retrain is triggered.
• /predict – Uses either the old or new model to forecast the next 4 months.
Files Provided (in the Exercise 3 folder)
• 00_accuracy_log.csv – Log file tracking the model version, training and accuracy
• 01_raw_202202.csv – The dataset containing production data up to Feb-22
• 02_predicted_202202.csv – The predicted file containing the features and the predicted 
output from Feb-22 to May-22.
• 03_scaler.pkl – Pre-trained scaler file for feature scaling
• 04_fs.pkl – Feature selection file from previously trained model
• 05_best_model_2.pkl – The previously trained model
• retraining.py – Python script file including the feature engineering, data transformation and 
training of the model, and logging of forecast entry
• forecast.py – Python script file including the feature engineering, data transformation, and 
forecasting using previous model, and logging of forecast entry
