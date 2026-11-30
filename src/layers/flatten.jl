"""
    Flatten()

Reshape a multi-dimensional tensor (such as a 4D `WHCN` feature map) into a 2D matrix of
shape `(features, batch)` without copying memory.
"""
struct Flatten <: AbstractLayer end

function (::Flatten)(x::AbstractArray)
    if ndims(x) < 2
        throw(
            ArgumentError(
                "Flatten expects an array with at least 2 dimensions (batch last), got $(ndims(x))D",
            ),
        )
    end
    return reshape(x, :, size(x, ndims(x)))
end

function forward_train(l::Flatten, x::AbstractArray, ::AbstractRNG)
    return l(x), size(x)
end

function backward(
    ::Flatten,
    dy::AbstractMatrix,
    input_size::Tuple;
    pre_activation_grad::Bool = false,
)
    return reshape(dy, input_size), nothing
end

Base.show(io::IO, ::Flatten) = print(io, "Flatten()")
