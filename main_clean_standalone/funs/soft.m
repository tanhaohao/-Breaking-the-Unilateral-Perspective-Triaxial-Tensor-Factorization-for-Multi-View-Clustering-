function X = soft(X, T)
%SOFT Element-wise soft-thresholding.

X = sign(X) .* max(abs(X) - T, 0);
end
