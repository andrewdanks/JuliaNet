mutable struct HiddenLayer <: NeuralLayer
    activator::Symbol

    # Dimensions: <previous layer size x this layer size>
    # Value (i, j) is the weight from neuron i in the previous layer
    # to neuron j in this layer.
    weights::Matrix{T_FLOAT}

    # Dimensions: <this layer size>
    # Component j represents the bias for the j'th neuron.
    biases::Vector{T_FLOAT}

    dropout_coefficient::T_FLOAT
    corruption_level::T_FLOAT

    function HiddenLayer(
        activator::Symbol,
        weights::Matrix{T_FLOAT},
        biases::Vector{T_FLOAT}=zeros(T_FLOAT, size(weights, 2))
    )
        @assert length(biases) == size(weights, 2)
        new(activator, weights, biases, 0.0, 0.0)
    end

    function HiddenLayer(
        activator::Symbol,

        # Dimensions: <previous layer size x this layer size>
        # Matrix of 1s and 0s where 1s indicate where a connection is present
        connections::Matrix{T_INT},

        # A function taking a 2-tuple of dimensions and returning sampled weights
        weight_sampler::Function
    )
        weights = weight_sampler(size(connections))
        # Zero-out the spots where we want no connections
        weights = weights .* connections
        biases = zeros(T_FLOAT, size(connections, 2))

        new(activator, weights, biases, 0.0, 0.0)
    end
end


get_dropout_coefficient(layer::HiddenLayer) = layer.dropout_coefficient
get_corruption_level(layer::HiddenLayer) = layer.corruption_level


function input_size(layer::HiddenLayer)
    size(layer.weights, 1)
end


function Base.size(layer::HiddenLayer)
    size(layer.weights, 2)
end
