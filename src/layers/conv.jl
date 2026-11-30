"""
    Conv(kernel::NTuple{2,Integer}, channels::Pair{<:Integer,<:Integer}, activation=identity; T=Float32, init=glorot_uniform, dropout=0, corruption=0, rng=Random.default_rng())
    Conv(weights::AbstractArray{T,4}, biases::AbstractVector{T}, activation=identity; dropout=0, corruption=0)

2D valid convolutional layer operating on column-major `WHCN` tensors of shape
`(height, width, channels, batch)`.

Kernel weights have shape `(kH, kW, in_channels, out_channels)` and biases have shape
`(out_channels,)`. Spatial dimensions are inferred dynamically from each input.
"""
struct Conv{T<:AbstractFloat,F} <: AbstractLayer
    weights::Array{T,4}
    biases::Vector{T}
    activation::F
    dropout::T
    corruption::T

    function Conv(
        weights::AbstractArray{T,4},
        biases::AbstractVector{T},
        activation::F = identity;
        dropout::Real = zero(T),
        corruption::Real = zero(T),
    ) where {T<:AbstractFloat,F}
        if size(weights, 4) != length(biases)
            throw(
                DimensionMismatch(
                    "Kernel output channels ($(size(weights, 4))) must match bias length ($(length(biases)))",
                ),
            )
        end
        _validate_rate("dropout", dropout)
        _validate_rate("corruption", corruption)
        return new{T,F}(
            Array{T,4}(weights),
            Vector{T}(biases),
            activation,
            T(dropout),
            T(corruption),
        )
    end
end

function Conv(
    kernel::NTuple{2,Integer},
    channels::Pair{<:Integer,<:Integer},
    activation = identity;
    T::Type{<:AbstractFloat} = Float32,
    init = glorot_uniform,
    dropout::Real = zero(T),
    corruption::Real = zero(T),
    rng::AbstractRNG = Random.default_rng(),
)
    kH, kW = Int(kernel[1]), Int(kernel[2])
    c_in, c_out = Int(first(channels)), Int(last(channels))
    if kH <= 0 || kW <= 0
        throw(ArgumentError("Kernel dimensions must be positive, got ($kH, $kW)"))
    end
    if c_in <= 0 || c_out <= 0
        throw(ArgumentError("Channel counts must be positive, got $c_in => $c_out"))
    end
    weights = init(rng, T, kH, kW, c_in, c_out)
    biases = zeros(T, c_out)
    return Conv(weights, biases, activation; dropout = dropout, corruption = corruption)
end

has_params(::Conv) = true
num_parameters(l::Conv) = length(l.weights) + length(l.biases)
layer_activation(l::Conv) = l.activation
layer_dropout(l::Conv) = l.dropout

function convert_eltype(::Type{T}, l::Conv) where {T<:AbstractFloat}
    return Conv(
        T.(l.weights),
        T.(l.biases),
        l.activation;
        dropout = T(l.dropout),
        corruption = T(l.corruption),
    )
end

function (l::Conv)(x::AbstractArray{<:Real,4})
    return apply_activation(l.activation, conv_forward(x, l.weights, l.biases))
end

function forward_train(l::Conv, x::AbstractArray{<:Real,4}, rng::AbstractRNG)
    x_in, corr_mask = _apply_corruption(x, l.corruption, rng)
    z = conv_forward(x_in, l.weights, l.biases)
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
    l::Conv,
    dy::AbstractArray{<:Real,4},
    cache;
    pre_activation_grad::Bool = false,
)
    if pre_activation_grad
        dz = dy
    else
        da = cache.dropout_mask === nothing ? dy : dy .* cache.dropout_mask
        dz = backprop_activation(l.activation, da, cache.pre_activation, cache.activation)
    end
    dx, dW, db = conv_backward(dz, cache.input, l.weights)
    if cache.corruption_mask !== nothing
        dx = dx .* cache.corruption_mask
    end
    return dx, (weights = dW, biases = db)
end

function Base.show(io::IO, l::Conv{T}) where {T}
    kH, kW, c_in, c_out = size(l.weights)
    print(io, "Conv((", kH, ", ", kW, "), ", c_in, " => ", c_out)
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
