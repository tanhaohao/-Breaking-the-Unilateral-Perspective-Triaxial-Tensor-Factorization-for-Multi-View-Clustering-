%% ------------------------------------------------------------------------
% Cleaned main script

%% ------------------------------------------------------------------------

%% Environment Setup
clc;
clear all;
addpath([pwd, '/dataset']);
addpath([pwd, '/funs']);

%% Load Dataset

dataset_list = {'UCI'};

for dataset_idx = 1:length(dataset_list)
dataname = dataset_list{dataset_idx};
    fprintf('\n\n==========================================\n');
    fprintf('处理数据集: %s\n', dataname);
    fprintf('==========================================\n\n');
    
    

load(strcat('dataset2/', dataname, '.mat'));
 %X = X';
    if exist('Y', 'var')
        gt = Y;
    end
cls_num = length(unique(gt));
Label = double(gt);
num_views = length(X);
for v = 1:num_views
    X{v} = NormalizeData(X{v});
end
N = size(X{1}, 2);  % sample number in each view

%% Data Preprocessing


%% Hyper-Parameters
lambda_range = 0.1:0.2:0.9;
p_range = 0.1:0.2:0.9;

% lambda_range = 0.1;
% p_range = 0.3;

beta = ones(num_views, 1);

%% Result Bookkeeping
results_matrix = zeros(length(lambda_range), length(p_range));
all_results = [];
best_acc = 0;
best_lambda = 0;
best_p = 0;
best_result = [];

fid = fopen(['result2_' dataname '_parameter_search.txt'], 'wt');

%% Parameter Search
for lambda_idx = 1:length(lambda_range)
    lambda = lambda_range(lambda_idx);

    for p_idx = 1:length(p_range)
        p = p_range(p_idx);

        fprintf( ...
            '=========== Processing parameter set: lambda = %.2f, p = %.2f ===========\n', ...
            lambda, p);
        fprintf('Processing lambda = %.2f\n', lambda);

        %% Initialize Variables
        Z = cell(1, num_views);
        W = cell(1, num_views);
        G = cell(1, num_views);
        E = cell(1, num_views);
        Y1 = cell(1, num_views);

        for k = 1:num_views
            Z{k} = zeros(N, N);
            W{k} = zeros(N, N);
            G{k} = zeros(N, N);
            E{k} = zeros(size(X{k}, 1), N);
            Y1{k} = zeros(size(X{k}, 1), N);
        end

        W2 = W;
        W3 = W;
        G2 = G;
        G3 = G;
        K = num_views;

        sX = [N, N, K];
        epson = 1e-6;
        mu = 10e-5;
        max_mu = 10e10;
        pho_mu = 1.4;
        rho = 0.0001;
        max_rho = 10e10;
        pho_rho = 2;

        W_tensor = cat(3, W{:,:});
        W_tensor2 = permute(cat(3, W2{:,:}), [2, 3, 1]);
        W_tensor3 = permute(cat(3, W3{:,:}), [3, 1, 2]);

        w = W_tensor(:);
        w2 = W_tensor2(:);
        w3 = W_tensor3(:);

        iter = 0;
        Isconverg = 0;
        num = 0;

        while Isconverg == 0
            % fprintf('---------processing iter %d--------\n', iter + 1);
            num = num + 1;

            for k = 1:K
                %% Update Z^k
                temp = (1 ./ rho) * (X{k}' * Y1{k}) ...
                    + (mu / rho) * X{k}' * (X{k} - E{k}) ...
                    - (1 / rho) * (W{k} + W2{k} + W3{k}) ...
                    + G{k} + G2{k} + G3{k};
                Z{k} = inv(3 * eye(N, N) + (mu / rho) * X{k}' * X{k}) * temp;

                %% Update E^k
                F = [];
                for v = 1:K
                    F = [F; X{v} - X{v} * Z{v} + Y1{v} / mu];
                end
                Econcat = solve_l1l2(F, lambda / mu);

                beg_ind = 0;
                end_ind = 0;
                for v = 1:K
                    if v > 1
                        beg_ind = beg_ind + size(X{v - 1}, 1);
                    else
                        beg_ind = 1;
                    end

                    end_ind = end_ind + size(X{v}, 1);
                    E{v} = Econcat(beg_ind:end_ind, :);
                end

                %% Update Multiplier Y1^k
                Y1{k} = Y1{k} + mu * (X{k} - X{k} * Z{k} - E{k});
            end

            %% Update G
            Z_tensor = cat(3, Z{:,:});
            Z_tensor2 = permute(Z_tensor, [2, 3, 1]);
            Z_tensor3 = permute(Z_tensor, [3, 1, 2]);

            W_tensor = cat(3, W{:,:});
            W_tensor2 = permute(cat(3, W2{:,:}), [2, 3, 1]);
            W_tensor3 = permute(cat(3, W3{:,:}), [3, 1, 2]);

            z = Z_tensor(:);
            z2 = Z_tensor2(:);
            z3 = Z_tensor3(:);

            w = W_tensor(:);
            w2 = W_tensor2(:);
            w3 = W_tensor3(:);

            sX2 = size(W_tensor2);
            sX3 = size(W_tensor3);

            [g, ~] = wshrinkObj_weight_lp(z + 1 / rho * w, beta / rho, sX, 0, 3, p);
            [g2, ~] = wshrinkObj_weight_lp(z2 + 1 / rho * w2, beta / rho, sX2, 0, 3, p);
            [g3, ~] = wshrinkObj_weight_lp(z3 + 1 / rho * w3, beta / rho, sX2, 0, 3, p);

            G_tensor = reshape(g, sX);
            G_tensor2 = ipermute(reshape(g2, sX2), [2, 3, 1]);
            G_tensor3 = ipermute(reshape(g3, sX3), [3, 1, 2]);

            %% Update W
            w = w + rho * (z - g);
            w2 = w2 + rho * (z - g2);
            w3 = w3 + rho * (z - g3);

            %% Convergence Check
            Isconverg = 1;

            for k = 1:K
                G{k} = G_tensor(:, :, k);
                G2{k} = G_tensor2(:, :, k);
                G3{k} = G_tensor3(:, :, k);

                W_tensor = reshape(w, sX);
                W_tensor2 = reshape(w2, sX);
                W_tensor3 = reshape(w3, sX);

                W{k} = W_tensor(:, :, k);
                W2{k} = W_tensor2(:, :, k);
                W3{k} = W_tensor3(:, :, k);

                if norm(Z{k} - G{k}, inf) > epson
                    Isconverg = 0;
                end
            end

            if iter > 200
                Isconverg = 1;
            end

            iter = iter + 1;
            mu = min(mu * pho_mu, max_mu);
            rho = min(rho * pho_rho, max_rho);

            S = 0;
            for k = 1:K
                S = S + abs(Z{k}) + abs(Z{k}');
            end

            C = SpectralClustering(S ./ K, cls_num);
            result(num, :) = ClusteringMeasure1(Label, C);
        end

        current_result = [lambda, p, result(num, :)];
        results_matrix(lambda_idx, p_idx) = result(num, 1);
        all_results = [all_results; current_result];

        if result(num, 1) >= best_acc
            best_acc = result(num, 1)
            best_lambda = lambda;
            best_p = p;
            best_result = current_result;
        end

        fprintf(fid, 'lambda: %.2f, p: %.2f\n', lambda, p);
        fprintf(fid, '%g %g %g %g %g %g %g %g %g\n', current_result);

        save( ...
            ['result_3' dataname '_lambda' num2str(lambda) '_p' num2str(p) '.mat'], ...
            'current_result', 'lambda', 'p');
    end
end

save( ...
    ['result3_' dataname '.mat'], ...
    'all_results', 'best_lambda', 'best_p', 'best_result', 'results_matrix');

fprintf(fid, '\nBest Result:\n');
fprintf(fid, 'Best lambda: %.2f, Best p: %.2f\n', best_lambda, best_p);
fprintf(fid, '%g %g %g %g %g %g %g %g %g\n', best_result);
end
%fclose(fid);
