close all
clc
clear

%!!!IF YOU CHANGE THE ORDER OF THE INPUTS, BEFORE RUNNING MAKE NECESSARY
%CHANGES!!!

load("olamazi_.mat")
load("m_ref_predictions_5_100.mat")

m_ref_new = m_ref_predictions';

% Check if there are any negative values in m_ref_predictions
%if any(m_ref_new < 0)
 %   error('Error: Negative values found in m_ref_predictions. Stopping script.');
%end

%pressure_ratio = P_LP_Scroll_hp./P_LP_Scroll_lp;

% Input data
X = [Motor_Speed_Used_LP, Pump_Reference_Final, T_LP_hp_W, T_HP_L_hp_W, V_HP_L, V_LP, m_ref_new]'; % (inputs x samples)

% Output data
Y = Power_Net'; % (outputs x samples)

% Filter where P_LP_Scroll_hp > P_LP_Scroll_lp by at least 1.5
valid_output_indices = (P_LP_Scroll_hp - P_LP_Scroll_lp) >= 1.5;

% Apply the filter to X and Y
X = X(:, valid_output_indices);
Y = Y(:, valid_output_indices);

% Filter based on Motor_Speed_Used_LP difference
% Calculate the difference between consecutive Motor_Speed_Used_LP values
motor_speed_diff = abs(diff(X(1,:)));

% Create an array that consists of the forward differences between consecutive Motor_Speed_Used_LP values 
% Put first an additional difference equal to 0, to match the size of X 
motor_speed_diff_f = [0 motor_speed_diff];

% Create an array that consists of the backward differences between consecutive Motor_Speed_Used_LP values 
% Put last an additional difference equal to 0, to match the size of X
motor_speed_diff_b = [motor_speed_diff 0];

% Check if both backward and forward differences <= 80
valid_motor_speed_indices = (motor_speed_diff_b <= 80) & (motor_speed_diff_f <= 80); 

% Apply to X and Y 
X = X(:, valid_motor_speed_indices); 
Y = Y(:, valid_motor_speed_indices); 

% Filter based on motor_speed 
non_zero_indices = X(1, :) ~= 0; 

X = X(:, non_zero_indices);
Y = Y(:, non_zero_indices);

% Filter based on Pump_Reference_Final_ difference
Pump_Reference_Final_diff = abs(diff(X(2, :))); 
Pump_Reference_Final_diff_f = [0 Pump_Reference_Final_diff];
Pump_Reference_Final_diff_b = [Pump_Reference_Final_diff 0];
valid_Pump_Reference_Final_indices = (Pump_Reference_Final_diff_b <= 50) & (Pump_Reference_Final_diff_f <= 50); 

X = X(:, valid_Pump_Reference_Final_indices); 
Y = Y(:, valid_Pump_Reference_Final_indices); 

% Filter based on T_LP_hp_W, T_HP_L_hp_W, V_HP_L, V_LP
positive_indices = (X(3, :) > 0) & (X(4, :) > 0) & (X(5, :) > 0) & (X(6, :) > 0) & (X(7, :) > 0);

X = X(:, positive_indices);
Y = Y(:, positive_indices);

% Filter based on outputs
valid_indices =  (Y(1, :) < 0); 

X = X(:, valid_indices); 
Y = Y(:, valid_indices); 

X(1, :) = abs(X(1, :)); %motor_speed
Y(1, :) = abs(Y(1, :)); %power_net

final_indices = (Y(1, :) > 20) & (Y(1, :) < 400);

% Apply the filter to X and Y
X = X(:, final_indices);
Y = Y(:, final_indices);

% Check the size and type of input data
disp('Checking the type of input data:');
disp(['Size of X: ', mat2str(size(X))]); % Should be number of inputs x samples
disp(['Size of Y: ', mat2str(size(Y))]); % Should be number of outputs x samples

% Define the neural network
hiddenLayerSize = [30 30]; % Number of neurons in hidden layers
net = fitnet(hiddenLayerSize); % Create a feedforward network for regression

% rng(specific number) make the data division consistent
rng(0); 

% Set up division of data for training, validation, and testing
net.divideParam.trainRatio = 70/100; % 70% for training
net.divideParam.valRatio = 15/100;   % 15% for validation
net.divideParam.testRatio = 15/100;  % 15% for testing

net.trainFcn = 'trainlm';
net.trainParam.epochs = 3000;
% Train the network (uses training and validation data only)
[net, tr] = train(net, X, Y,'useParallel','yes'); 

% Evaluate on Training and Validation Data 

% Combine training and validation indices
trainValInd = [tr.trainInd tr.valInd];

% Extract training and validation data
X_train_val = X(:, trainValInd); 
Y_train_val = Y(:, trainValInd); 

% Predict on training and validation data
Y_pred_train_val = net(X_train_val); 

% Number of outputs
num_outputs = size(Y_train_val, 1); 

% Initialization of R^2 and MSE
R2_train_val = zeros(num_outputs, 1);  
trainValPerformance = zeros(num_outputs, 1); 

% Loop through each output
for i = 1:num_outputs
    % Calculate mean, SST, and SSE 
    mean_Y_train_val_i = mean(Y_train_val(i, :)); %calculate the mean of the actual values 
    SST_train_val_i = sum((Y_train_val(i, :) - mean_Y_train_val_i).^2); %calculate the total sum of squares (SST)
    SSE_train_val_i = sum((Y_train_val(i, :) - Y_pred_train_val(i, :)).^2); %calculate the sum squared regression (SSR)

    % Calculate R^2 (coefficient of determination)
    if SST_train_val_i == 0
        R2_train_val(i) = NaN;
    else
        R2_train_val(i) = 1 - (SSE_train_val_i / SST_train_val_i); %assign values
    end

    % Calculate Mean Squared Error (MSE) for each output
    MSE_i = mean((Y_train_val(i, :) - Y_pred_train_val(i, :)).^2);
    trainValPerformance(i) = MSE_i; %assign values

    % Display R^2 and MSE for each output
    %disp(['R^2 for Output ', num2str(i), ': ', num2str(R2_train_val(i))]);
    %disp(['Mean Squared Error for Output ', num2str(i), ': ', num2str(trainValPerformance(i))]);

    % Plot regression for each output 
    figure;
    h = plotregression(Y_train_val(i, :), Y_pred_train_val(i, :), ['Output ', num2str(i)]);
    grid on;
    title(['Regression Plot for Output ', num2str(i)]);
    xlabel('Actual Values');
    ylabel('Predicted Values');
    ax = gca;
    ax.FontSize = 12;
    ax.LineWidth = 1.5;

    % Add R^2 value to the plot
    R_text = sprintf('R^2 = %.4f', R2_train_val(i));
    text(0.1, 0.9, R_text, 'Units', 'normalized', 'FontSize', 12, 'Color', 'blue', 'FontWeight', 'bold');
end

% Evaluate on Testing Data

testInd = tr.testInd;
X_test = X(:, testInd); 
Y_test = Y(:, testInd); 
Y_pred_test = net(X_test);

% Number of outputs
num_outputs = size(Y_test, 1);

% Initialization of R^2 and MSE
R2_test = zeros(num_outputs, 1); 
testPerformance = zeros(num_outputs, 1); 

% Loop through each output
for i = 1:num_outputs
    mean_Y_test_i = mean(Y_test(i, :));
    SST_test_i = sum((Y_test(i, :) - mean_Y_test_i).^2);
    SSE_test_i = sum((Y_test(i, :) - Y_pred_test(i, :)).^2);

    % Calculate R^2
    if SST_test_i == 0
        R2_test(i) = NaN;
    else
        R2_test(i) = 1 - (SSE_test_i / SST_test_i);
    end

    % Calculate Mean Squared Error (MSE)
    MSE_i = mean((Y_test(i, :) - Y_pred_test(i, :)).^2);
    testPerformance(i) = MSE_i;

    % Display R^2 and MSE
    %disp(['R^2 for Output ', num2str(i), ': ', num2str(R2_test(i))]);
    %disp(['Mean Squared Error for Output ', num2str(i), ': ', num2str(testPerformance(i))]);

    % Plot regression
    figure;
    h = plotregression(Y_test(i, :), Y_pred_test(i, :), ['Output ', num2str(i)]);
    grid on;
    title(['Regression Plot for Output ', num2str(i), ' (Test Data)']);
    xlabel('Actual Values');
    ylabel('Predicted Values');
    ax = gca;
    ax.FontSize = 12;
    ax.LineWidth = 1.5;

    % Add R^2 value to the plot
    R_text = sprintf('R^2 = %.4f', R2_test(i));
    text(0.1, 0.9, R_text, 'Units', 'normalized', 'FontSize', 12, 'Color', 'blue', 'FontWeight', 'bold');
end

save('Hybridlm_5_100_nothing.mat')