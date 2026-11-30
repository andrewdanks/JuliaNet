_batch_count(y::AbstractVector) = 1
_batch_count(y::AbstractArray) = size(y, ndims(y))

"""
    mse_loss(y_hat, y)

Half mean squared error averaged across the batch (last dimension):
``\\frac{1}{2N} \\sum \\| \\hat{y} - y \\|_2^2``.
"""
function mse_loss(y_hat::AbstractArray{<:Real}, y::AbstractArray{<:Real})
    if size(y_hat) != size(y)
        throw(
            DimensionMismatch(
                "Prediction size $(size(y_hat)) does not match target size $(size(y))",
            ),
        )
    end
    T = float(promote_type(eltype(y_hat), eltype(y)))
    N = T(_batch_count(y))
    return T(0.5) * sum(abs2, T.(y_hat) .- T.(y)) / N
end

"""
    cross_entropy(y_hat, y)

Categorical cross-entropy loss averaged across the batch (last dimension):
``-\\frac{1}{N} \\sum y \\log(\\hat{y})``.
"""
function cross_entropy(y_hat::AbstractArray{<:Real}, y::AbstractArray{<:Real})
    if size(y_hat) != size(y)
        throw(
            DimensionMismatch(
                "Prediction size $(size(y_hat)) does not match target size $(size(y))",
            ),
        )
    end
    T = float(promote_type(eltype(y_hat), eltype(y)))
    eps_val = floatmin(T)
    N = T(_batch_count(y))
    return -sum(T.(y) .* log.(clamp.(T.(y_hat), eps_val, one(T)))) / N
end

"""
    loss_gradient(loss, y_hat, y)

Return the gradient ``\\frac{\\partial L}{\\partial \\hat{y}}`` of `loss(y_hat, y)` with respect
to `y_hat`.

To use a custom loss function with [`fit!`](@ref), define a method for
`JuliaNet.loss_gradient(::typeof(my_loss), y_hat, y)`.
"""
function loss_gradient(::typeof(mse_loss), y_hat::AbstractArray, y::AbstractArray)
    T = float(promote_type(eltype(y_hat), eltype(y)))
    N = T(_batch_count(y))
    return (T.(y_hat) .- T.(y)) ./ N
end

function loss_gradient(::typeof(cross_entropy), y_hat::AbstractArray, y::AbstractArray)
    T = float(promote_type(eltype(y_hat), eltype(y)))
    eps_val = floatmin(T)
    N = T(_batch_count(y))
    safe = clamp.(T.(y_hat), eps_val, one(T))
    return (-T.(y) ./ safe) ./ N
end

# Fused gradient w.r.t. pre-activation logits when cross_entropy is paired with softmax.
# Returns `nothing` when no fused form applies.
fused_output_gradient(loss, activation, y_hat, y) = nothing

function fused_output_gradient(
    ::typeof(cross_entropy),
    ::typeof(softmax),
    y_hat::AbstractMatrix,
    y::AbstractMatrix,
)
    T = float(promote_type(eltype(y_hat), eltype(y)))
    N = T(size(y, 2))
    return (T.(y_hat) .* sum(T.(y); dims = 1) .- T.(y)) ./ N
end

function fused_output_gradient(
    ::typeof(cross_entropy),
    ::typeof(softmax),
    y_hat::AbstractVector,
    y::AbstractVector,
)
    T = float(promote_type(eltype(y_hat), eltype(y)))
    return T.(y_hat) .* sum(T.(y)) .- T.(y)
end
