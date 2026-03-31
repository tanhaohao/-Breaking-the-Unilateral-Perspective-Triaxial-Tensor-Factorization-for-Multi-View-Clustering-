function Y = X2Yi(X, dim)
%X2YI Convert lateral slices to frontal slices.

if dim ~= 3
    error('X2Yi only supports dim = 3 in this package.');
end

Y = permute(X, [1, 3, 2]);
end
