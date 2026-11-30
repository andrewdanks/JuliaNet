"""
    sigmoid(x)

Compute the logistic sigmoid activation ``\\sigma(x) = \\frac{1}{1 + e^{-x}}`` in a
numerically stable manner. Works on scalars and arrays while preserving floating-point
precision.
"""
function sigmoid(x::Real)
    T = float(typeof(x))
    xf = T(x)
    if xf >= zero(T)
        return inv(one(T) + exp(-xf))
    else
        ex = exp(xf)
        return ex / (one(T) + ex)
    end
end

sigmoid(x::AbstractArray) = sigmoid.(x)

"""
    relu(x)

Rectified Linear Unit activation ``\\max(0, x)``.
"""
relu(x::Real) = max(zero(x), x)
relu(x::AbstractArray) = relu.(x)

"""
    leaky_relu(x, α=0.01)

Leaky ReLU activation: returns `x` for `x >= 0` and `α * x` otherwise.
"""
function leaky_relu(x::Real, α::Real = 0.01)
    T = float(typeof(x))
    xf = T(x)
    return xf >= zero(T) ? xf : T(α) * xf
end

leaky_relu(x::AbstractArray, α::Real = 0.01) = leaky_relu.(x, α)

"""
    lecun_tanh(x)

Scaled hyperbolic tangent activation ``1.7159 \\tanh(\\frac{2}{3} x)`` from LeCun et al. (1998).
"""
function lecun_tanh(x::Real)
    T = float(typeof(x))
    return T(1.7159) * tanh(T(2 / 3) * T(x))
end

lecun_tanh(x::AbstractArray) = lecun_tanh.(x)

"""
    softmax(x; dims=1)

Compute the numerically stable softmax distribution along dimension `dims` (columns by
default for `(classes, batch)` matrices).
"""
function softmax(x::AbstractMatrix; dims::Integer = 1)
    T = float(eltype(x))
    xf = T.(x)
    m = maximum(xf; dims = dims)
    ex = exp.(xf .- m)
    return ex ./ sum(ex; dims = dims)
end

function softmax(x::AbstractVector)
    T = float(eltype(x))
    xf = T.(x)
    ex = exp.(xf .- maximum(xf))
    return ex ./ sum(ex)
end

"""
    activation_derivative(f, x::Real)

Return the scalar derivative ``f'(x)`` for an elementwise activation function `f`.

To use a custom scalar activation function in [`Dense`](@ref) or [`Conv`](@ref) layers,
define a method for `JuliaNet.activation_derivative(::typeof(my_activation), x::Real)`.
"""
activation_derivative(::typeof(identity), x::Real) = one(float(x))

function activation_derivative(::typeof(sigmoid), x::Real)
    s = sigmoid(x)
    return s * (one(s) - s)
end

function activation_derivative(::typeof(tanh), x::Real)
    t = tanh(float(x))
    return one(t) - t * t
end

function activation_derivative(::typeof(lecun_tanh), x::Real)
    T = float(typeof(x))
    t = tanh(T(2 / 3) * T(x))
    return T(1.7159 * 2 / 3) * (one(T) - t * t)
end

function activation_derivative(::typeof(relu), x::Real)
    T = float(typeof(x))
    return x > zero(x) ? one(T) : zero(T)
end

function activation_derivative(::typeof(leaky_relu), x::Real)
    T = float(typeof(x))
    return x >= zero(x) ? one(T) : T(0.01)
end

# Internal dispatch helpers for applying activations and their pullbacks
apply_activation(::typeof(identity), z::AbstractArray) = z
apply_activation(::typeof(softmax), z::AbstractVecOrMat) = softmax(z)
apply_activation(f, z::AbstractArray) = f.(z)

backprop_activation(::typeof(identity), dy::AbstractArray, z::AbstractArray, y::AbstractArray) = dy

function backprop_activation(
    ::typeof(softmax),
    dy::AbstractMatrix,
    z::AbstractMatrix,
    y::AbstractMatrix,
)
    return y .* (dy .- sum(y .* dy; dims = 1))
end

function backprop_activation(
    ::typeof(softmax),
    dy::AbstractVector,
    z::AbstractVector,
    y::AbstractVector,
)
    return y .* (dy .- sum(y .* dy))
end

function backprop_activation(f, dy::AbstractArray, z::AbstractArray, y::AbstractArray)
    return dy .* activation_derivative.(Ref(f), z)
end
