"""
    Dense(in => out, activation=identity; T=Float32, init=glorot_uniform, dropout=0, corruption=0, rng=Random.default_rng())
    Dense(weights::AbstractMatrix, biases::AbstractVector, activation=identity; dropout=0, corruption=0)
    Dense(connections::AbstractMatrix{<:Integer}, activation=identity; T=Float32, init=glorot_uniform, dropout=0, corruption=0, rng=Random.default_rng())

Fully connected affine layer computing ``y = \\text{activation}(W x + b)``, where `W` has
shape `(out, in)` and `b` has shape `(out,)`.

# Keywords
- `T`: floating-point element type (default: `Float32`).
- `init`: weight initializer callable as `init(rng, T, out, in)` (default: [`glorot_uniform`](@ref)).
- `dropout`: inverted dropout probability in `[0, 1)` applied during training (default: `0`).
- `corruption`: input masking probability in `[0, 1)` for denoising autoencoders (default: `0`).
- `rng`: random number generator used for weight initialization.
"""
struct Dense{T<:AbstractFloat,F} <: AbstractLayer
    weights::Matrix{T}
    biases::Vector{T}
    activation::F
    dropout::T
    corruption::T

    function Dense(
        weights::AbstractMatrix{T},
        biases::AbstractVector{T},
        activation::F = identity;
        dropout::Real = zero(T),
        corruption::Real = zero(T),
    ) where {T<:AbstractFloat,F}
        if size(weights, 1) != length(biases)
            throw(
                DimensionMismatch(
                    "Weight output dimension ($(size(weights, 1))) must match bias length ($(length(biases)))",
                ),
            )
        end
        _validate_rate("dropout", dropout)
        _validate_rate("corruption", corruption)
        return new{T,F}(
            Matrix{T}(weights),
            Vector{T}(biases),
            activation,
            T(dropout),
            T(corruption),
        )
    end
end

function Dense(
    dims::Pair{<:Integer,<:Integer},
    activation = identity;
    T::Type{<:AbstractFloat} = Float32,
    init = glorot_uniform,
    dropout::Real = zero(T),
    corruption::Real = zero(T),
    rng::AbstractRNG = Random.default_rng(),
)
    in_dim, out_dim = Int(first(dims)), Int(last(dims))
    if in_dim <= 0 || out_dim <= 0
        throw(ArgumentError("Layer dimensions must be positive, got $in_dim => $out_dim"))
    end
    weights = init(rng, T, out_dim, in_dim)
    biases = zeros(T, out_dim)
    return Dense(weights, biases, activation; dropout = dropout, corruption = corruption)
end

function Dense(
    connections::AbstractMatrix{<:Integer},
    activation = identity;
    T::Type{<:AbstractFloat} = Float32,
    init = glorot_uniform,
    dropout::Real = zero(T),
    corruption::Real = zero(T),
    rng::AbstractRNG = Random.default_rng(),
)
    out_dim, in_dim = size(connections)
    weights = init(rng, T, out_dim, in_dim) .* T.(connections)
    biases = zeros(T, out_dim)
    return Dense(weights, biases, activation; dropout = dropout, corruption = corruption)
end

has_params(::Dense) = true
num_parameters(l::Dense) = length(l.weights) + length(l.biases)
layer_activation(l::Dense) = l.activation
layer_dropout(l::Dense) = l.dropout

function convert_eltype(::Type{T}, l::Dense) where {T<:AbstractFloat}
    return Dense(
        T.(l.weights),
        T.(l.biases),
        l.activation;
        dropout = T(l.dropout),
        corruption = T(l.corruption),
    )
end

function (l::Dense)(x::AbstractVecOrMat{<:Real})
    if size(x, 1) != size(l.weights, 2)
        throw(
            DimensionMismatch(
                "Input feature dimension ($(size(x, 1))) does not match Dense input size ($(size(l.weights, 2)))",
            ),
        )
    end
    return apply_activation(l.activation, l.weights * x .+ l.biases)
end

function forward_train(l::Dense, x::AbstractMatrix{<:Real}, rng::AbstractRNG)
    if size(x, 1) != size(l.weights, 2)
        throw(
            DimensionMismatch(
                "Input feature dimension ($(size(x, 1))) does not match Dense input size ($(size(l.weights, 2)))",
            ),
        )
    end
    x_in, corr_mask = _apply_corruption(x, l.corruption, rng)
    z = l.weights * x_in .+ l.biases
    a = apply_activation(l.activation, z)
    y, drop_mask = _apply_dropout(a, l.dropout, rng)
    cache = (
        input = x_in,
        pre_activation = z,
        activation = a,
        dropout_mask = drop_mask,
        corruption_mask = corr_mask,
    )
    return y, cache
end

function backward(
    l::Dense,
    dy::AbstractMatrix{<:Real},
    cache;
    pre_activation_grad::Bool = false,
)
    if pre_activation_grad
        dz = dy
    else
        da = cache.dropout_mask === nothing ? dy : dy .* cache.dropout_mask
        dz = backprop_activation(l.activation, da, cache.pre_activation, cache.activation)
    end
    dW = dz * cache.input'
    db = vec(sum(dz; dims = 2))
    dx = l.weights' * dz
    if cache.corruption_mask !== nothing
        dx = dx .* cache.corruption_mask
    end
    return dx, (weights = dW, biases = db)
end

function Base.show(io::IO, l::Dense{T}) where {T}
    out_dim, in_dim = size(l.weights)
    print(io, "Dense(", in_dim, " => ", out_dim)
    if l.activation !== identity
        print(io, ", ", l.activation)
    end
    extras = String[]
    l.dropout > 0 && push!(extras, "dropout=$(l.dropout)")
    l.corruption > 0 && push!(extras, "corruption=$(l.corruption)")
    T !== Float32 && push!(extras, "T=$T")
    if !isempty(extras)
        print(io, "; ", join(extras, ", "))
    end
    print(io, ")")
end
