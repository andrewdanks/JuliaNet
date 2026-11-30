function _predict_from_output(classes::AbstractVector, output::AbstractMatrix)
    n = size(output, 2)
    preds = Vector{eltype(classes)}(undef, n)
    @inbounds for j in 1:n
        _, idx = findmax(@view output[:, j])
        preds[j] = classes[idx]
    end
    return preds
end

function _predict_from_output(classes::AbstractVector, output::AbstractVector)
    _, idx = findmax(output)
    return classes[idx]
end

"""
    predict(nn::NeuralNetwork, X)

Run `nn(X)` and map the resulting output scores/probabilities to class labels using
`nn.classes`. Throws an `ArgumentError` if `nn.classes === nothing`.
"""
function predict(nn::NeuralNetwork, X::AbstractArray)
    if nn.classes === nothing
        throw(
            ArgumentError(
                "Cannot predict class labels for a NeuralNetwork without `classes` configured",
            ),
        )
    end
    return _predict_from_output(nn.classes, nn(X))
end

"""
    classification_error(predictions, targets)

Return the fraction of misclassified examples in `[0.0, 1.0]`.
"""
function classification_error(predictions::AbstractVector, targets::AbstractVector)
    if length(predictions) != length(targets)
        throw(
            DimensionMismatch(
                "Predictions length ($(length(predictions))) must match targets length ($(length(targets)))",
            ),
        )
    end
    isempty(targets) && throw(ArgumentError("Cannot compute error on empty vectors"))
    return count(predictions .!= targets) / length(targets)
end

"""
    accuracy(predictions, targets)

Return the classification accuracy (`1 - classification_error(predictions, targets)`).
"""
function accuracy(predictions::AbstractVector, targets::AbstractVector)
    return 1.0 - classification_error(predictions, targets)
end
