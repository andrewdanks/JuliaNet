function _sigmoid_scalar(x::Real)
    if x >= 0
        inv(1.0 + exp(-x))
    else
        ex = exp(x)
        ex / (1.0 + ex)
    end
end

sigmoid(x::Real) = _sigmoid_scalar(x)
sigmoid(x::AbstractArray) = _sigmoid_scalar.(x)


function grad_sigmoid(x)
    sig = sigmoid(x)
    sig .* (1.0 .- sig)
end


function grad_tanh(x)
    1.0 .- tanh.(x) .^ 2
end


function lecun_tanh(x)
    1.7159 .* tanh.((2.0 / 3.0) .* x)
end


function grad_lecun_tanh(x)
    (1.7159 * 2.0 / 3.0) .* (1.0 .- tanh.((2.0 / 3.0) .* x) .^ 2)
end


relu(x::Real) = max(zero(T_FLOAT), T_FLOAT(x))
relu(x::AbstractArray) = max.(zero(T_FLOAT), x)


grad_relu(x::Real) = x > 0 ? one(T_FLOAT) : zero(T_FLOAT)
grad_relu(x::AbstractArray) = T_FLOAT.(x .> 0)


grad_identity(x::Real) = one(T_FLOAT)
grad_identity(x::AbstractArray) = ones(T_FLOAT, size(x))


function log_sum_exp_over_rows(A::AbstractMatrix{T_FLOAT})
    maxs = maximum(A; dims=1)
    log.(sum(exp.(A .- maxs); dims=1)) .+ maxs
end


function softmax(input::AbstractMatrix{T_FLOAT})
    normalizer = log_sum_exp_over_rows(input)
    exp.(input .- normalizer)
end


function grad_squared_error(
    actual_output::AbstractMatrix{T_FLOAT},
    target_output::AbstractMatrix{T_FLOAT}
)
    actual_output .- target_output
end


const symbol_to_activator = Dict{Symbol, Function}(
    :identity => identity,
    :sigmoid => sigmoid,
    :tanh => x -> tanh.(x),
    :lecun_tanh => lecun_tanh,
    :relu => relu,
    :softmax => softmax
)


const symbol_to_∇activator = Dict{Symbol, Function}(
    :identity => grad_identity,
    :sigmoid => grad_sigmoid,
    :tanh => grad_tanh,
    :lecun_tanh => grad_lecun_tanh,
    :relu => grad_relu,
    :softmax => grad_identity
)


function get_activator(symbol::Symbol)
    symbol_to_activator[symbol]
end


function get_∇activator(symbol::Symbol)
    symbol_to_∇activator[symbol]
end
