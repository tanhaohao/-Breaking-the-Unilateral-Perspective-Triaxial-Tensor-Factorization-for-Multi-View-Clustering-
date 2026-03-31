function X = Yi2X(Y, dim)
%YI2X Inverse transform of X2Yi.

if dim ~= 3
    error('Yi2X only supports dim = 3 in this package.');
end

X = ipermute(Y, [1, 3, 2]);
end
