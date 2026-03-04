f = fopen('variance', 'r');
variance = fread(f, Inf, 'double');
fclose(f);

dim = sqrt(size(variance, 1))
variance = reshape(variance, dim, dim);

[v, d] = eig(variance);
d = diag(d);
[value, idx] = sort(d, 'descend');

% would be enough, but after all i save
% everything so we can check
% the projection is right
p = [v(:,idx(1))'; v(:,idx(2))'];

for i=1:size(d,1),
%    d(idx(i))
    p(i, :) = v(:, idx(i))';
end

f = fopen('projection', 'w');
fwrite(f, p, 'double');
fclose(f);
