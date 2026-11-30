mutable struct NeuralNetwork
    layers::Vector{NeuralLayer}
    classes::Vector

    NeuralNetwork() = new(NeuralLayer[], Any[])
    NeuralNetwork(layers::Vector{T}) where {T<:NeuralLayer} = new(NeuralLayer[l for l in layers], Any[])
    NeuralNetwork(layers::Vector{T}, classes::AbstractVector) where {T<:NeuralLayer} =
        new(NeuralLayer[l for l in layers], collect(classes))
end


function Autoencoder(
    input_size::T_UINT,
    hidden_layer_size::T_UINT,
    activator::Symbol,
    corruption_level::T_FLOAT=0.0,
    weight_sampler::Function=default_weight_sampler
)
    StackedAutoencoder(input_size, [hidden_layer_size], activator, [corruption_level], weight_sampler)
end


function StackedAutoencoder(
    input_size::T_UINT,
    hidden_layer_sizes::Vector{T_UINT},
    activator::Symbol,
    corruption_levels::Vector{T_FLOAT}=zeros(T_FLOAT, length(hidden_layer_sizes)),
    weight_sampler::Function=default_weight_sampler
)
    @assert !isempty(hidden_layer_sizes) "hidden_layer_sizes must not be empty"
    @assert length(corruption_levels) == length(hidden_layer_sizes)

    layers = HiddenLayer[]

    # Encoder: input_size -> h_1 -> h_2 -> ... -> h_k
    prev_size = input_size
    for (idx, layer_size) in enumerate(hidden_layer_sizes)
        enc_layer = HiddenLayer(activator, weight_sampler(prev_size, layer_size))
        enc_layer.corruption_level = corruption_levels[idx]
        push!(layers, enc_layer)
        prev_size = layer_size
    end

    # Symmetric decoder: h_k -> ... -> h_2 -> h_1 -> input_size
    decoder_sizes = vcat(reverse(hidden_layer_sizes[1:end-1]), [input_size])
    for layer_size in decoder_sizes
        dec_layer = HiddenLayer(activator, weight_sampler(prev_size, layer_size))
        push!(layers, dec_layer)
        prev_size = layer_size
    end

    NeuralNetwork(layers)
end


function Base.size(nn::NeuralNetwork)
    length(nn.layers)
end


function input_layer(nn::NeuralNetwork)
    nn.layers[1]
end


function output_layer(nn::NeuralNetwork)
    nn.layers[end]
end
