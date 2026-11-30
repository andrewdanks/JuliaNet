"""
    AbstractOptimizer

Abstract supertype for parameter optimizers used with [`fit!`](@ref).
"""
abstract type AbstractOptimizer end

"""
    SGD(; lr=0.01, momentum=0.0, nesterov=false, weight_decay=0.0)

Stochastic Gradient Descent optimizer with optional classical or Nesterov momentum
(Sutskever et al., 2013) and L2 weight decay (applied to weights, not biases).
"""
Base.@kwdef struct SGD <: AbstractOptimizer
    lr::Float64 = 0.01
    momentum::Float64 = 0.0
    nesterov::Bool = false
    weight_decay::Float64 = 0.0

    function SGD(lr::Real, momentum::Real, nesterov::Bool, weight_decay::Real)
        lr > 0 || throw(ArgumentError("lr must be positive, got $lr"))
        zero(momentum) <= momentum < one(momentum) ||
            throw(ArgumentError("momentum must be in [0, 1), got $momentum"))
        weight_decay >= 0 ||
            throw(ArgumentError("weight_decay must be non-negative, got $weight_decay"))
        return new(Float64(lr), Float64(momentum), nesterov, Float64(weight_decay))
    end
end

struct SGDState{W<:AbstractArray,B<:AbstractVector}
    v_weights::W
    v_biases::B
end

init_layer_state(::SGD, layer::AbstractLayer) = nothing

function init_layer_state(::SGD, layer::Union{Dense,Conv})
    return SGDState(zero(layer.weights), zero(layer.biases))
end

function _sgd_step!(
    param::AbstractArray{T},
    grad::AbstractArray,
    velocity::AbstractArray{T},
    η::T,
    μ::T,
    nesterov::Bool,
) where {T<:AbstractFloat}
    if μ > zero(T) && nesterov
        velocity .= μ .* velocity .- η .* T.(grad)
        param .+= μ .* velocity .- η .* T.(grad)
    elseif μ > zero(T)
        velocity .= μ .* velocity .- η .* T.(grad)
        param .+= velocity
    else
        param .-= η .* T.(grad)
    end
    return nothing
end

update_layer!(::SGD, ::Nothing, ::AbstractLayer, ::Nothing) = nothing

function update_layer!(
    opt::SGD,
    state::SGDState,
    layer::Union{Dense{T},Conv{T}},
    grad::NamedTuple,
) where {T<:AbstractFloat}
    η = T(opt.lr)
    μ = T(opt.momentum)
    λ = T(opt.weight_decay)

    gw = λ > zero(T) ? (T.(grad.weights) .+ λ .* layer.weights) : T.(grad.weights)
    _sgd_step!(layer.weights, gw, state.v_weights, η, μ, opt.nesterov)
    _sgd_step!(layer.biases, grad.biases, state.v_biases, η, μ, opt.nesterov)
    return nothing
end

function Base.show(io::IO, opt::SGD)
    print(io, "SGD(lr=", opt.lr)
    opt.momentum > 0 && print(io, ", momentum=", opt.momentum)
    opt.nesterov && print(io, ", nesterov=true")
    opt.weight_decay > 0 && print(io, ", weight_decay=", opt.weight_decay)
    print(io, ")")
end

"""
    Adam(; lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0)

Adaptive Moment Estimation (Kingma & Ba, 2015) optimizer with optional L2 weight decay
(applied to weights, not biases).
"""
Base.@kwdef struct Adam <: AbstractOptimizer
    lr::Float64 = 0.001
    beta1::Float64 = 0.9
    beta2::Float64 = 0.999
    eps::Float64 = 1e-8
    weight_decay::Float64 = 0.0

    function Adam(lr::Real, beta1::Real, beta2::Real, eps::Real, weight_decay::Real)
        lr > 0 || throw(ArgumentError("lr must be positive, got $lr"))
        0 < beta1 < 1 || throw(ArgumentError("beta1 must be in (0, 1), got $beta1"))
        0 < beta2 < 1 || throw(ArgumentError("beta2 must be in (0, 1), got $beta2"))
        eps > 0 || throw(ArgumentError("eps must be positive, got $eps"))
        weight_decay >= 0 ||
            throw(ArgumentError("weight_decay must be non-negative, got $weight_decay"))
        return new(
            Float64(lr),
            Float64(beta1),
            Float64(beta2),
            Float64(eps),
            Float64(weight_decay),
        )
    end
end

mutable struct AdamState{W<:AbstractArray,B<:AbstractVector}
    m_weights::W
    v_weights::W
    m_biases::B
    v_biases::B
    step::Int
end

init_layer_state(::Adam, ::AbstractLayer) = nothing

function init_layer_state(::Adam, layer::Union{Dense,Conv})
    return AdamState(
        zero(layer.weights),
        zero(layer.weights),
        zero(layer.biases),
        zero(layer.biases),
        0,
    )
end

function _adam_step!(
    param::AbstractArray{T},
    grad::AbstractArray,
    m::AbstractArray{T},
    v::AbstractArray{T},
    η::T,
    β1::T,
    β2::T,
    ϵ::T,
    bc1::T,
    bc2::T,
) where {T<:AbstractFloat}
    g = T.(grad)
    m .= β1 .* m .+ (one(T) - β1) .* g
    v .= β2 .* v .+ (one(T) - β2) .* (g .^ 2)
    param .-= η .* (m ./ bc1) ./ (sqrt.(v ./ bc2) .+ ϵ)
    return nothing
end

update_layer!(::Adam, ::Nothing, ::AbstractLayer, ::Nothing) = nothing

function update_layer!(
    opt::Adam,
    state::AdamState,
    layer::Union{Dense{T},Conv{T}},
    grad::NamedTuple,
) where {T<:AbstractFloat}
    state.step += 1
    t = state.step
    η = T(opt.lr)
    β1 = T(opt.beta1)
    β2 = T(opt.beta2)
    ϵ = T(opt.eps)
    λ = T(opt.weight_decay)
    bc1 = one(T) - β1^t
    bc2 = one(T) - β2^t

    gw = λ > zero(T) ? (T.(grad.weights) .+ λ .* layer.weights) : T.(grad.weights)
    _adam_step!(layer.weights, gw, state.m_weights, state.v_weights, η, β1, β2, ϵ, bc1, bc2)
    _adam_step!(
        layer.biases,
        grad.biases,
        state.m_biases,
        state.v_biases,
        η,
        β1,
        β2,
        ϵ,
        bc1,
        bc2,
    )
    return nothing
end

function Base.show(io::IO, opt::Adam)
    print(io, "Adam(lr=", opt.lr, ", beta1=", opt.beta1, ", beta2=", opt.beta2)
    opt.weight_decay > 0 && print(io, ", weight_decay=", opt.weight_decay)
    print(io, ")")
end

# Type-stable tuple traversal for optimizer initialization and parameter updates
init_state(opt::AbstractOptimizer, nn::NeuralNetwork) =
    map(l -> init_layer_state(opt, l), nn.layers)

_update_chain!(::AbstractOptimizer, ::Tuple{}, ::Tuple{}, ::Tuple{}) = nothing

function _update_chain!(
    opt::AbstractOptimizer,
    states::Tuple,
    layers::Tuple,
    grads::Tuple,
)
    update_layer!(opt, first(states), first(layers), first(grads))
    _update_chain!(opt, Base.tail(states), Base.tail(layers), Base.tail(grads))
    return nothing
end

function update!(opt::AbstractOptimizer, state::Tuple, nn::NeuralNetwork, grads::Tuple)
    _update_chain!(opt, state, nn.layers, grads)
    return nothing
end
