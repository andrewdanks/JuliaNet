"""
    AbstractLayer

Abstract supertype for all neural network layers in `JuliaNet`.

Concrete subtypes should implement:
- `(layer)(x)` for inference forward passes
- `forward_train(layer, x, rng)` returning `(y, cache)`
- `backward(layer, dy, cache; pre_activation_grad=false)` returning `(dx, grads)`
"""
abstract type AbstractLayer end

has_params(::AbstractLayer) = false
num_parameters(::AbstractLayer) = 0
layer_activation(::AbstractLayer) = nothing
layer_dropout(::AbstractLayer) = 0
convert_eltype(::Type{T}, layer::AbstractLayer) where {T<:AbstractFloat} = layer

function _validate_rate(name::AbstractString, rate::Real)
    if !(zero(rate) <= rate < one(rate))
        throw(ArgumentError("$name must be in [0, 1), got $rate"))
    end
    return nothing
end

function _apply_corruption(x::AbstractArray, p::AbstractFloat, rng::AbstractRNG)
    if p <= zero(p)
        return x, nothing
    end
    T = float(eltype(x))
    mask = T.(rand(rng, T, size(x)...) .>= T(p))
    return T.(x) .* mask, mask
end

function _apply_dropout(y::AbstractArray, p::AbstractFloat, rng::AbstractRNG)
    if p <= zero(p)
        return y, nothing
    end
    T = float(eltype(y))
    scale = inv(one(T) - T(p))
    mask = T.(rand(rng, T, size(y)...) .>= T(p)) .* scale
    return T.(y) .* mask, mask
end
