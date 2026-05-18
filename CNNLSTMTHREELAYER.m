clc; clear; close all;

%% 🗕️ Load Data
file = 'us06.xlsx';
data = readtable(file);
data = rmmissing(data);
voltage = data.Voltage;
current = data.Current;
temperature = data.Battery_Temp_degC;
time = data.Time;
dt = mean(diff(time));

%% ⚡ SoC Estimation via Coulomb Counting
nominal_capacity = 3.2; % Ah
Ah = cumtrapz(time, -current) / 3600;  % Ah withdrawn
SoC = 1 - Ah / nominal_capacity;
SoC = min(max(SoC, 0), 1); % Clamp to [0,1]

%% 📉 Verify raw SoC
figure('Name','Raw SoC Verification','NumberTitle','off');
plot(time, SoC * 100, 'b', 'LineWidth', 2);
xlabel('Time (s)');
ylabel('State of Charge (%)');
title('Raw SoC Before Normalization and Training');
grid on;
ylim([0 100]);

%% 🧪 Sanity Check on SoC Trend
soc_diff = diff(SoC);
num_increases = sum(soc_diff > 0);
num_total = length(soc_diff);
if num_increases > 0.05 * num_total
    warning('⚠️ Raw SoC increases in %d out of %d samples (%.2f%%)', num_increases, num_total, 100*num_increases/num_total);
else
    disp('✅ Sanity Check Passed: SoC mostly decreases.');
end

%% 🧽 Normalize Features
[normalized_voltage, vSettings] = mapminmax(voltage', 0, 1);
[normalized_current, cSettings] = mapminmax(current', 0, 1);
[normalized_temp, tSettings] = mapminmax(temperature', 0, 1);
[normalized_SOC, socSettings] = mapminmax(SoC', 0, 1);
X = [normalized_voltage', normalized_current', normalized_temp'];
Y = normalized_SOC';

%% 🔀 Train-Test Split
train_ratio = 0.8;
num_samples = length(Y);
[train_idx, ~, test_idx] = dividerand(num_samples, train_ratio, 0, 1 - train_ratio);
X_train = X(train_idx, :);
Y_train = Y(train_idx);
X_test  = X(test_idx, :);
Y_test  = Y(test_idx);
Time_train = time(train_idx);
Time_test  = time(test_idx);

%% 📦 CNN + LSTM Input Formatting
XTrain_seq = cellfun(@(x) x', mat2cell(X_train, ones(size(X_train,1),1), 3), 'UniformOutput', false);
XTest_seq  = cellfun(@(x) x', mat2cell(X_test,  ones(size(X_test,1),1),  3), 'UniformOutput', false);
XFull_seq  = cellfun(@(x) x', mat2cell(X,       ones(size(X,1),1),       3), 'UniformOutput', false);
YTrain = num2cell(Y_train);
YTest  = num2cell(Y_test);
YFull  = num2cell(Y);

%% 🧠 3-Layer CNN + LSTM Architecture
layers = [
    sequenceInputLayer(3,"Name","input")
    
    convolution1dLayer(3, 16, "Padding","same","Name","conv1")
    reluLayer("Name","relu1")
    
    convolution1dLayer(3, 32, "Padding","same","Name","conv2")
    reluLayer("Name","relu2")
    
    convolution1dLayer(3, 64, "Padding","same","Name","conv3")
    reluLayer("Name","relu3")
    
    lstmLayer(64, "OutputMode","sequence","Name","lstm")
    
    fullyConnectedLayer(1,"Name","fc")
    regressionLayer("Name","regression")
];

options = trainingOptions('adam', ...
    'MaxEpochs', 50, ...
    'MiniBatchSize', 64, ...
    'InitialLearnRate', 0.005, ...
    'GradientThreshold', 1, ...
    'Verbose', 0, ...
    'Plots', 'training-progress');

%% ⏱️ Train Model
tic;
net = trainNetwork(XTrain_seq, YTrain, layers, options);
elapsed_time = toc;

%% 🔮 Predict
YPredTrain = predict(net, XTrain_seq);
YPredTest  = predict(net, XTest_seq);
YPredFull  = predict(net, XFull_seq);

YPredTrain = mapminmax('reverse', cell2mat(YPredTrain')', socSettings)';
YPredTest  = mapminmax('reverse', cell2mat(YPredTest')', socSettings)';
YPredFull  = mapminmax('reverse', cell2mat(YPredFull')', socSettings)';

YTrain_actual = mapminmax('reverse', cell2mat(YTrain')', socSettings)';
YTest_actual  = mapminmax('reverse', cell2mat(YTest')',  socSettings)';
YFull_actual  = mapminmax('reverse', cell2mat(YFull')',  socSettings)';

%% 📏 Convert SoC to Percentage
YPredTrain    = 100 * YPredTrain(:);
YTrain_actual = 100 * YTrain_actual(:);
YPredTest     = 100 * YPredTest(:);
YTest_actual  = 100 * YTest_actual(:);
YPredFull     = 100 * YPredFull(:);
YFull_actual  = 100 * YFull_actual(:);
Time_train    = double(Time_train(:));
Time_test     = double(Time_test(:));
time          = double(time(:));

%% 📊 Plot Results
figure('Name','3-Layer CNN + LSTM SoC Estimation','NumberTitle','off','Position',[100 100 1200 800]);
subplot(2,2,1);
plot(Time_train, YTrain_actual, 'b'); hold on;
plot(Time_train, YPredTrain, 'r--');
xlabel('Time'); ylabel('SoC (%)'); grid on;
title('Training: Actual vs Estimated'); legend('Actual','Estimated');
ylim([0 100]);

subplot(2,2,2);
plot(Time_test, YTest_actual, 'b'); hold on;
plot(Time_test, YPredTest, 'r--');
xlabel('Time'); ylabel('SoC (%)'); grid on;
title('Testing: Actual vs Estimated'); legend('Actual','Estimated');
ylim([0 100]);

subplot(2,2,3);
plot(Time_train, YTrain_actual - YPredTrain, 'k');
xlabel('Time'); ylabel('Error'); grid on;
title('Training Error');

subplot(2,2,4);
plot(Time_test, YTest_actual - YPredTest, 'k');
xlabel('Time'); ylabel('Error'); grid on;
title('Testing Error');

figure;
plot(time, YFull_actual, 'b'); hold on;
plot(time, YPredFull, 'r--');
xlabel('Time'); ylabel('SoC (%)'); grid on;
title('Full Dataset: Actual vs Estimated'); legend('Actual','Estimated');
ylim([0 100]);

%% 📊 Metrics
rmse_train = sqrt(mean((YPredTrain - YTrain_actual).^2));
mae_train  = mean(abs(YPredTrain - YTrain_actual));
maxAE_train= max(abs(YPredTrain - YTrain_actual));
rmse_test = sqrt(mean((YPredTest - YTest_actual).^2));
mae_test  = mean(abs(YPredTest - YTest_actual));
maxAE_test= max(abs(YPredTest - YTest_actual));
rmse_full = sqrt(mean((YPredFull - YFull_actual).^2));
mae_full  = mean(abs(YPredFull - YFull_actual));
maxAE_full= max(abs(YPredFull - YFull_actual));

%% 📋 Print Metrics
fprintf('\n📊 Training Set:\n  RMSE = %.4f | MAE = %.4f | MaxAE = %.4f\n', rmse_train, mae_train, maxAE_train);
fprintf('📊 Testing Set:\n  RMSE = %.4f | MAE = %.4f | MaxAE = %.4f\n', rmse_test, mae_test, maxAE_test);
fprintf('📊 Full Dataset:\n  RMSE = %.4f | MAE = %.4f | MaxAE = %.4f\n', rmse_full, mae_full, maxAE_full);
fprintf('\n⏱️ Execution Time: %.2f seconds\n', elapsed_time);

%% 💾 Save Results to Excel
results = table(time, YFull_actual, YPredFull, abs(YFull_actual - YPredFull), ...
    'VariableNames', {'Time_s', 'Actual_SoC', 'Predicted_SoC', 'Absolute_Error'});
writetable(results, 'cnn_lstm_3conv_results.xlsx');
fprintf('✅ Saved predictions to cnn_lstm_3conv_results.xlsx\n');
