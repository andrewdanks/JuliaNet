abstract type NeuralLayer end


mutable struct LinkedLayer{T<:NeuralLayer}
    data_layer::T

    prev::LinkedLayer
    next::LinkedLayer

    input::InputTensor
    pre_activation::T_TENSOR
    activation::InputTensor
    grad_weights::T_TENSOR
    grad_biases::T_1D_TENSOR
    weight_delta::Union{T_TENSOR, Nothing}
    bias_delta::Union{T_1D_TENSOR, Nothing}

    dropout_mask::Union{T_TENSOR, Nothing}

    # for pooling layer only
    max_masks::Union{T_TENSOR, Nothing}

    # constrain this layer's weights to be the same as this one
    tied_weights::LinkedLayer

    function LinkedLayer{T}(layer::T) where {T<:NeuralLayer}
        ll = new{T}(layer)
        ll.weight_delta = nothing
        ll.bias_delta = nothing
        ll.dropout_mask = nothing
        ll.max_masks = nothing
        ll
    end
end

LinkedLayer(layer::T) where {T<:NeuralLayer} = LinkedLayer{T}(layer)


has_prev(layer::LinkedLayer) = isdefined(layer, :prev)
has_next(layer::LinkedLayer) = isdefined(layer, :next)

get_dropout_coefficient(::NeuralLayer) = 0.0
get_corruption_level(::NeuralLayer) = 0.0
has_weights(::NeuralLayer) = true


function _compute_step(
    grad::AbstractArray{T_FLOAT},
    prev_v::Union{AbstractArray{T_FLOAT}, Nothing},
    η::T_FLOAT,
    μ::T_FLOAT,
    nesterov::Bool
)
    v_prev = prev_v === nothing ? zero(grad) : prev_v
    if nesterov && μ > 0.0
        v = μ .* v_prev .- η .* grad
        Δ = -μ .* v_prev .+ (1.0 + μ) .* v
    elseif μ > 0.0
        v = μ .* v_prev .- η .* grad
        Δ = v
    else
        v = -η .* grad
        Δ = v
    end
    return v, Δ
end


function update_weights!(layer::LinkedLayer{T}, params::HyperParams) where {T<:NeuralLayer}
    η = params.learning_rate
    μ = params.momentum
    λ = params.L2_decay

    dx = λ > 0.0 ? (layer.grad_weights .+ λ .* layer.data_layer.weights) : layer.grad_weights
    v_w, Δ_w = _compute_step(dx, layer.weight_delta, η, μ, params.nesterov)
    layer.weight_delta = v_w
    layer.data_layer.weights .+= Δ_w

    # Biases are updated without L2 weight decay
    v_b, Δ_b = _compute_step(layer.grad_biases, layer.bias_delta, η, μ, params.nesterov)
    layer.bias_delta = v_b
    layer.data_layer.biases .+= Δ_b
end


function compute_pre_activation!(layer::LinkedLayer, input::InputTensor)
    get_pre_activation(layer.data_layer, input)
end


function get_pre_activation(layer::NeuralLayer, input::InputTensor)
    layer.weights' * vectorized_data(input) .+ layer.biases
end


function get_grad_weights(
    layer::LinkedLayer{T},
    error_signal::T_2D_TENSOR
) where {T<:NeuralLayer}
    batch_size = size(error_signal, 2)
    (vectorized_data(layer.input) * error_signal') ./ batch_size
end


function get_grad_biases(
    layer::LinkedLayer{T},
    error_signal::T_2D_TENSOR
) where {T<:NeuralLayer}
    batch_size = size(error_signal, 2)
    vec(sum(error_signal; dims=2)) ./ batch_size
end


function get_grad_error_wrt_net(
    layer::LinkedLayer{T},
    error_signal::T_2D_TENSOR
) where {T<:NeuralLayer}
    ∇activate = get_∇activator(layer.prev.data_layer.activator)
    weights = layer.data_layer.weights
    d_act = weights * error_signal
    if layer.prev.dropout_mask !== nothing
        d_act = d_act .* vectorized_data(InputTensor(layer.prev.dropout_mask))
    end
    prev_pre_activation = vectorized_data(InputTensor(layer.prev.pre_activation))
    d_act .* ∇activate(prev_pre_activation)
end


function format_error_signal(layer::NeuralLayer, error_signal::T_TENSOR)
    if ndims(error_signal) == 4
        vectorized_data(InputTensor(error_signal))
    else
        error_signal
    end
end
