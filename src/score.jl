function predict_from_output(nn::NeuralNetwork, output::Matrix{T_FLOAT})
    cases = num_data_matrix_inputs(output)
    predictions = Vector{eltype(nn.classes)}(undef, cases)
    for i = 1:cases
        output_vec = output[:, i]
        predictions[i] = get_class_from_output(nn.classes, output_vec)
    end
    predictions
end

function predict(nn::NeuralNetwork, X::InputTensor)
    predict_from_output(nn, forward_pass(nn, X))
end

function predict(nn::NeuralNetwork, X::T_TENSOR)
    if isempty(nn.layers) && ndims(X) == 2
        return predict_from_output(nn, X)
    end
    predict(nn, InputTensor(X))
end

# Backward-compatible 3-arg overloads (target vector ignored)
function predict(nn::NeuralNetwork, X::InputTensor, _t::AbstractVector)
    predict(nn, X)
end

function predict(nn::NeuralNetwork, X::T_TENSOR, _t::AbstractVector)
    predict(nn, InputTensor(X))
end

function test_error(predictions::AbstractVector, targets::AbstractVector)
    @assert length(predictions) == length(targets)
    count(predictions .!= targets) / length(targets)
end

function accuracy(predictions::AbstractVector, targets::AbstractVector)
    1.0 - test_error(predictions, targets)
end

function get_class_from_output(classes::AbstractVector, output::AbstractVector)
    _, class_idx = findmax(output)
    classes[class_idx]
end
