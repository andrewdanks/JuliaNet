function _fan_in_out(dims::NTuple{2,Int})
    # Dense weight shape: (out_features, in_features)
    return dims[2], dims[1]
end

function _fan_in_out(dims::NTuple{4,Int})
    # Conv weight shape: (kH, kW, in_channels, out_channels)
    receptive_field = dims[1] * dims[2]
    return receptive_field * dims[3], receptive_field * dims[4]
end

function _fan_in_out(dims::Tuple{Vararg{Int}})
    length(dims) == 1 && return dims[1], dims[1]
    throw(ArgumentError("Cannot infer fan_in/fan_out for dimensions $dims"))
end

"""
    glorot_uniform([rng=Random.default_rng(),] [T=Float32,] dims...)

Glorot & Bengio (2010) uniform initializer sampling from ``[-a, a]`` with
``a = \\sqrt{6 / (\\text{fan\\_in} + \\text{fan\\_out})}``.
"""
function glorot_uniform(
    rng::AbstractRNG,
    ::Type{T},
    dims::Integer...,
) where {T<:AbstractFloat}
    idims = Int.(dims)
    fan_in, fan_out = _fan_in_out(idims)
    limit = sqrt(T(6) / T(fan_in + fan_out))
    return (T(2) * limit) .* rand(rng, T, idims...) .- limit
end

function glorot_uniform(
    dims::Integer...;
    T::Type{<:AbstractFloat} = Float32,
    rng::AbstractRNG = Random.default_rng(),
)
    return glorot_uniform(rng, T, dims...)
end

"""
    glorot_normal([rng=Random.default_rng(),] [T=Float32,] dims...)

Glorot & Bengio (2010) normal initializer with standard deviation
``\\sqrt{2 / (\\text{fan\\_in} + \\text{fan\\_out})}``.
"""
function glorot_normal(
    rng::AbstractRNG,
    ::Type{T},
    dims::Integer...,
) where {T<:AbstractFloat}
    idims = Int.(dims)
    fan_in, fan_out = _fan_in_out(idims)
    std_val = sqrt(T(2) / T(fan_in + fan_out))
    return std_val .* randn(rng, T, idims...)
end

function glorot_normal(
    dims::Integer...;
    T::Type{<:AbstractFloat} = Float32,
    rng::AbstractRNG = Random.default_rng(),
)
    return glorot_normal(rng, T, dims...)
end

"""
    he_normal([rng=Random.default_rng(),] [T=Float32,] dims...)

He et al. (2015) normal initializer with standard deviation ``\\sqrt{2 / \\text{fan\\_in}}``,
well-suited for ReLU networks.
"""
function he_normal(
    rng::AbstractRNG,
    ::Type{T},
    dims::Integer...,
) where {T<:AbstractFloat}
    idims = Int.(dims)
    fan_in, _ = _fan_in_out(idims)
    std_val = sqrt(T(2) / T(fan_in))
    return std_val .* randn(rng, T, idims...)
end

function he_normal(
    dims::Integer...;
    T::Type{<:AbstractFloat} = Float32,
    rng::AbstractRNG = Random.default_rng(),
)
    return he_normal(rng, T, dims...)
end
