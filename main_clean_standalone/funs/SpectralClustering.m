function labels = SpectralClustering(W, n_clusters)
%SPECTRALCLUSTERING Standard normalized spectral clustering implementation.

W = double(W);
W = max(W, W');
n = size(W, 1);
W(1:n+1:end) = 0;

d = sum(W, 2);
d(d < eps) = eps;
D_inv_sqrt = diag(1 ./ sqrt(d));
L = D_inv_sqrt * W * D_inv_sqrt;

try
    opts.isreal = true;
    opts.issym = true;
    [U, ~] = eigs(L, n_clusters, 'largestreal', opts);
catch
    [V, E] = eig(L);
    [~, order] = sort(diag(E), 'descend');
    U = V(:, order(1:n_clusters));
end

row_norms = sqrt(sum(U .^ 2, 2));
row_norms(row_norms < eps) = 1;
U = bsxfun(@rdivide, U, row_norms);

labels = local_kmeans(U, n_clusters, 100, 10);
end

function labels = local_kmeans(X, k, max_iter, n_restarts)
n = size(X, 1);
best_inertia = inf;
best_labels = ones(n, 1);

rng(0, 'twister');

for restart = 1:n_restarts
    seed_idx = randperm(n, k);
    centers = X(seed_idx, :);
    labels = ones(n, 1);

    for iter = 1:max_iter
        distances = pdist2_squared(X, centers);
        [~, new_labels] = min(distances, [], 2);

        if isequal(new_labels, labels)
            break;
        end
        labels = new_labels;

        for cluster_id = 1:k
            members = X(labels == cluster_id, :);
            if isempty(members)
                centers(cluster_id, :) = X(randi(n), :);
            else
                centers(cluster_id, :) = mean(members, 1);
            end
        end
    end

    inertia = 0;
    for cluster_id = 1:k
        members = X(labels == cluster_id, :);
        if ~isempty(members)
            diffs = bsxfun(@minus, members, centers(cluster_id, :));
            inertia = inertia + sum(sum(diffs .^ 2, 2));
        end
    end

    if inertia < best_inertia
        best_inertia = inertia;
        best_labels = labels;
    end
end

labels = best_labels;
end

function distances = pdist2_squared(X, C)
xx = sum(X .^ 2, 2);
cc = sum(C .^ 2, 2)';
distances = bsxfun(@plus, xx, cc) - 2 * (X * C');
distances = max(distances, 0);
end
