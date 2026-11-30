mutable struct PoolingLayer <: FeatureMapLayer
    activator::Symbol

    feature_map_size::T_2D
    kernel_size::T_2D
    input_map_size::T_2D
    num_maps::T_UINT
    num_input_maps::T_UINT

    function PoolingLayer(
        num_input_maps::T_UINT,
        input_map_size::T_2D,
        kernel_size::T_2D
    )
        @assert input_map_size[1] % kernel_size[1] == 0 "Input map height $(input_map_size[1]) must be divisible by pool height $(kernel_size[1])"
        @assert input_map_size[2] % kernel_size[2] == 0 "Input map width $(input_map_size[2]) must be divisible by pool width $(kernel_size[2])"

        num_maps = num_input_maps
        map_size = (div(input_map_size[1], kernel_size[1]), div(input_map_size[2], kernel_size[2]))

        new(
            :identity,
            map_size,
            kernel_size,
            input_map_size,
            num_maps,
            num_input_maps
        )
    end
end


has_weights(::PoolingLayer) = false


function update_weights!(
    linked_layer::LinkedLayer{PoolingLayer},
    params::HyperParams
)
    # no-op
    nothing
end


function get_grad_weights(
    layer::LinkedLayer{PoolingLayer},
    error_signal::T_4D_TENSOR
)
    zeros(T_FLOAT, 0, 0)
end


function get_grad_biases(
    layer::LinkedLayer{PoolingLayer},
    error_signal::T_4D_TENSOR
)
    zeros(T_FLOAT, 0)
end


function _pool_forward(
    layer::PoolingLayer,
    input_tensor::InputTensor
)
    pre_activation = zeros(
        T_FLOAT,
        input_tensor.batch_size,
        layer.num_maps,
        layer.feature_map_size[1],
        layer.feature_map_size[2]
    )

    max_masks = zeros(
        T_FLOAT,
        input_tensor.batch_size,
        layer.num_maps,
        layer.feature_map_size[1] * layer.kernel_size[1],
        layer.feature_map_size[2] * layer.kernel_size[2]
    )

    for input_idx = 1:input_tensor.batch_size
        for map_idx = 1:layer.num_maps
            input_map = input_map_data(input_tensor, input_idx, map_idx)
            for p = 1:layer.feature_map_size[1]
                kernel_range1 = non_overlapping_receptive_field_range(
                    layer.kernel_size[1], p
                )
                for q = 1:layer.feature_map_size[2]
                    kernel_range2 = non_overlapping_receptive_field_range(
                        layer.kernel_size[2], q
                    )
                    kernel = @view input_map[kernel_range1, kernel_range2]

                    max_val, max_idx = findmax(kernel)
                    max_mask = zeros(T_FLOAT, layer.kernel_size)
                    max_mask[max_idx] = 1.0

                    @inbounds max_masks[input_idx, map_idx, kernel_range1, kernel_range2] = max_mask
                    @inbounds pre_activation[input_idx, map_idx, p, q] = max_val
                end
            end
        end
    end

    return pre_activation, max_masks
end


function compute_pre_activation!(
    layer::LinkedLayer{PoolingLayer},
    input_tensor::InputTensor
)
    pre_activation, max_masks = _pool_forward(layer.data_layer, input_tensor)
    layer.max_masks = max_masks
    pre_activation
end


function get_pre_activation(
    layer::PoolingLayer,
    input_tensor::InputTensor
)
    pre_activation, _ = _pool_forward(layer, input_tensor)
    pre_activation
end


function get_grad_error_wrt_net(
    layer::LinkedLayer{PoolingLayer},
    error_signal::T_4D_TENSOR
)
    upsample(l::PoolingLayer, x::T_2D_TENSOR) = kron(x, ones(T_FLOAT, l.kernel_size))

    batch_size = size(error_signal, 1)

    next_error_signal = zeros(
        T_FLOAT,
        batch_size,
        layer.prev.data_layer.num_maps,
        layer.prev.data_layer.feature_map_size[1],
        layer.prev.data_layer.feature_map_size[2]
    )

    ∇activate = get_∇activator(layer.prev.data_layer.activator)
    prev_dropout_mask = layer.prev.dropout_mask

    for x = 1:batch_size
        for i = 1:layer.data_layer.num_maps
            map_error = error_signal[x, i, :, :]
            max_mask = layer.max_masks[x, i, :, :]
            d_act = max_mask .* upsample(layer.data_layer, map_error)
            if prev_dropout_mask !== nothing
                d_act = d_act .* prev_dropout_mask[x, i, :, :]
            end
            grad_pre_activation = ∇activate(layer.prev.pre_activation[x, i, :, :])
            @inbounds next_error_signal[x, i, :, :] = d_act .* grad_pre_activation
        end
    end

    next_error_signal
end


function receptive_field(
    feature_map::Matrix{T_FLOAT},
    kernel_size::T_2D,
    i::T_INT,
    j::T_INT
)
    range1 = receptive_field_range(kernel_size[1], i)
    range2 = receptive_field_range(kernel_size[2], j)
    feature_map[range1, range2]
end


function receptive_field_range(kernel_size::T_INT, i::T_INT)
    i:(i + kernel_size - 1)
end


function non_overlapping_receptive_field(
    layer::FeatureMapLayer,
    kernel_idxs::T_2D,
    input_map::T_2D_TENSOR
)
    range1 = non_overlapping_receptive_field_range(layer.kernel_size[1], kernel_idxs[1])
    range2 = non_overlapping_receptive_field_range(layer.kernel_size[2], kernel_idxs[2])
    input_map[range1, range2]
end


function non_overlapping_receptive_field_range(
    kernel_size::T_INT,
    kernel_idx::T_INT
)
    start = (kernel_idx - 1) * kernel_size + 1
    stop = kernel_idx * kernel_size
    start:stop
end
