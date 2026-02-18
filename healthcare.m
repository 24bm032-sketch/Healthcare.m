%% Predictive Modeling for Sustainable Healthcare Resource Allocation
% This script predicts patient demand and allocates resources accordingly

clc;
clear;
close all;

%% 1️⃣ Generate Sample Healthcare Dataset
% Features:
% 1 - Population density
% 2 - Infection rate
% 3 - Seasonal index
% 4 - Previous patient count

rng(1); % For reproducibility

n = 200; % number of samples

population_density = randi([500 5000], n, 1);
infection_rate = rand(n,1) * 0.3;
seasonal_index = randi([1 4], n, 1);
previous_patients = randi([50 500], n, 1);

% Target variable: future patient demand
future_patients = ...
    0.002*population_density + ...
    200*infection_rate + ...
    15*seasonal_index + ...
    0.6*previous_patients + ...
    randn(n,1)*10;

%% Combine into table
data = table(population_density, infection_rate, ...
    seasonal_index, previous_patients, future_patients);

%% 2️⃣ Split Data into Training and Testing
cv = cvpartition(height(data),'HoldOut',0.2);

trainData = data(training(cv),:);
testData  = data(test(cv),:);

%% 3️⃣ Train Predictive Model (Random Forest Regression)
model = fitrensemble(trainData(:,1:4), ...
                     trainData.future_patients, ...
                     'Method','Bag');

%% 4️⃣ Predict on Test Data
predicted = predict(model, testData(:,1:4));

%% 5️⃣ Model Performance
rmse = sqrt(mean((predicted - testData.future_patients).^2));
fprintf('RMSE of Prediction: %.2f\n', rmse);

%% 6️⃣ Resource Allocation Logic
% Assume:
% 1 bed per 5 patients
% 1 staff per 8 patients
% 1 ventilator per 20 patients

beds_required = ceil(predicted / 5);
staff_required = ceil(predicted / 8);
ventilators_required = ceil(predicted / 20);

allocation_table = table(predicted, beds_required, ...
    staff_required, ventilators_required);

disp('Resource Allocation Preview:')
disp(allocation_table(1:10,:))

%% 7️⃣ Visualization
figure;
plot(testData.future_patients,'b','LineWidth',1.5)
hold on
plot(predicted,'r--','LineWidth',1.5)
legend('Actual Demand','Predicted Demand')
title('Healthcare Demand Prediction')
xlabel('Test Sample')
ylabel('Number of Patients')
grid on
