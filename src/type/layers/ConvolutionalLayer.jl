mutable struct ConvolutionalLayer <: FeatureMapLayer
    activator::Symbol

    weights::T_4D_TENSOR
    biases::Vector{T_FLOAT}

    feature_map_size::T_2D
    kernel_size::T_2D
    num_maps::T_UINT
    num_input_maps::T_UINT

    dropout_coefficient::T_FLOAT
    corruption_level::T_FLOAT

    function ConvolutionalLayer(
        num_input_maps::T_UINT,
        input_map_size::T_2D,
        kernel_size::T_2D,
        num_maps::T_INT,
        activator::Symbol,
        weight_sampler::Function=default_weight_sampler
    )
        map_size = get_feature_map_size(input_map_size, kernel_size)
        @assert map_size[1] > 0 && map_size[2] > 0 "Kernel size $kernel_size exceeds input map size $input_map_size"

        weights = make_weights(
            (num_input_maps, num_maps, kernel_size[1], kernel_size[2]),
            weight_sampler
        )
        biases = zeros(T_FLOAT, num_maps)

        new(
            activator,
            weights,
            biases,
            map_size,
            kernel_size,
            num_maps,
            num_input_maps,
            0.0,
            0.0
        )
    end
end


get_dropout_coefficient(layer::ConvolutionalLayer) = layer.dropout_coefficient
get_corruption_level(layer::ConvolutionalLayer) = layer.corruption_level


function get_feature_map_size(input_map_size::T_2D, kernel_size::T_2D)
    (input_map_size[1] - kernel_size[1] + 1, input_map_size[2] - kernel_size[2] + 1)
end


function get_kernel_weights(layer::ConvolutionalLayer, input_map_idx::T_INT, map_idx::T_INT)
    @inbounds return layer.weights[input_map_idx, map_idx, :, :]
end


function get_kernel_weights_3d(weights::T_2D_TENSOR)
    reshape(weights, 1, size(weights, 1), size(weights, 2))
end


function get_pre_activation(layer::ConvolutionalLayer, input::InputTensor)
    pre_activation = zeros(
        T_FLOAT,
        input.batch_size,
        layer.num_maps,
        layer.feature_map_size[1],
        layer.feature_map_size[2]
    )

    for map_idx = 1:layer.num_maps
        map_pre_activation = fill(
            layer.biases[map_idx],
            input.batch_size,
            layer.feature_map_size[1],
            layer.feature_map_size[2]
        )
        for input_map_idx = 1:layer.num_input_maps
            input_map = map_data(input, input_map_idx)
            weights = get_kernel_weights(layer, input_map_idx, map_idx)
            map_pre_activation .+= convn_valid(input_map, get_kernel_weights_3d(weights))
        end
        @inbounds pre_activation[:, map_idx, :, :] = map_pre_activation
    end
    pre_activation
end


function get_grad_weights(
    layer::LinkedLayer{ConvolutionalLayer},
    error_signal::T_4D_TENSOR
)
    batch_size = size(error_signal, 1)

    grad_weights = zeros(
        T_FLOAT,
        layer.data_layer.num_input_maps,
        layer.data_layer.num_maps,
        layer.data_layer.kernel_size[1],
        layer.data_layer.kernel_size[2]
    )

    for i = 1:layer.data_layer.num_input_maps
        map_input = map_data(layer.input, i)
        rotated_map_input = flipall(map_input)
        for j = 1:layer.data_layer.num_maps
            map_error = error_signal[:, j, :, :]
            # convn_valid(flipall(map_input), map_error) already yields dL/dW in kernel orientation
            grad_map_weights = convn_valid(rotated_map_input, map_error)
            @inbounds grad_weights[i, j, :, :] = reshape(grad_map_weights, layer.data_layer.kernel_size)
        end
    end

    grad_weights ./ batch_size
end


function get_grad_biases(
    layer::LinkedLayer{ConvolutionalLayer},
    error_signal::T_4D_TENSOR
)
    batch_size = size(error_signal, 1)
    grad_biases = zeros(T_FLOAT, layer.data_layer.num_maps)
    for j = 1:layer.data_layer.num_maps
        @inbounds grad_biases[j] = sum(@view error_signal[:, j, :, :]) / batch_size
    end
    grad_biases
end


function get_grad_error_wrt_net(
    layer::LinkedLayer{T},
    error_signal::T_4D_TENSOR
) where {T<:ConvolutionalLayer}
    batch_size = size(error_signal, 1)

    next_error_signal = zeros(
        T_FLOAT,
        batch_size,
        layer.prev.data_layer.num_maps,
        layer.prev.data_layer.feature_map_size[1],
        layer.prev.data_layer.feature_map_size[2]
    )

    for i = 1:layer.prev.data_layer.num_maps
        next_map_error = zeros(
            T_FLOAT,
            batch_size,
            layer.prev.data_layer.feature_map_size[1],
            layer.prev.data_layer.feature_map_size[2]
        )
        for j = 1:layer.data_layer.num_maps
            map_error = error_signal[:, j, :, :]
            weights = flipall(get_kernel_weights(layer.data_layer, i, j))
            next_map_error .+= convn_full(map_error, get_kernel_weights_3d(weights))
        end
        @inbounds next_error_signal[:, i, :, :] = next_map_error
    end

    if layer.prev.dropout_mask !== nothing
        next_error_signal = next_error_signal .* layer.prev.dropout_mask
    end

    ∇activate = get_∇activator(layer.prev.data_layer.activator)
    next_error_signal .* ∇activate(layer.prev.pre_activation)
end
