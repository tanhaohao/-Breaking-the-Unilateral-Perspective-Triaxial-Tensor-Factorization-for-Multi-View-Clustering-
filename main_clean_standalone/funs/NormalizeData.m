function X = NormalizeData(X)
%NORMALIZEDATA Normalize each sample column to unit L2 norm.

X = double(X);
col_norms = sqrt(sum(X .^ 2, 1));
col_norms(col_norms < eps) = 1;
X = bsxfun(@rdivide, X, col_norms);
end
