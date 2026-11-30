function zero_out_with_prob(M::AbstractArray{T_FLOAT}, prob::T_FLOAT)
    if prob <= 0.0
        return copy(M)
    end
    mask = T_FLOAT.(rand(size(M)...) .>= prob)
    mask .* M
end


function get_ith_batch(X::AbstractMatrix, i::T_INT, batch_size::T_INT)
    start = (i - 1) * batch_size + 1
    finish = start + batch_size - 1
    X[:, start:finish]
end


function get_ith_batch(v::AbstractVector, i::T_INT, batch_size::T_INT)
    start = (i - 1) * batch_size + 1
    finish = start + batch_size - 1
    v[start:finish]
end


function num_data_matrix_inputs(T::T_2D_TENSOR)
    size(T, 2)
end


function num_data_matrix_features(T::T_2D_TENSOR)
    size(T, 1)
end


function squared_length(v::AbstractVector)
    sum(v .^ 2)
end


function zeroify(T::T_TENSOR)
    zeros(T_FLOAT, size(T))
end


function matrixify(v::AbstractVector)
    reshape(collect(v), :, 1)
end


function matrixify(x::Number)
    fill(T_FLOAT(x), 1, 1)
end


function vectorize(M::AbstractMatrix)
    vec(M)
end


function flipall(T::AbstractArray)
    reverse(T)
end


function squeezeall(T::AbstractArray)
    singleton_dims = Tuple(findall(==(1), collect(size(T))))
    isempty(singleton_dims) ? T : dropdims(T; dims=singleton_dims)
end
