abstract type FeatureMapLayer <: NeuralLayer end


function format_error_signal(layer::FeatureMapLayer, error_signal::T_TENSOR)
    if ndims(error_signal) == 2
        batch_size = size(error_signal, 2)

        new_error_signal = zeros(
            T_FLOAT,
            batch_size,
            layer.num_maps,
            layer.feature_map_size[1],
            layer.feature_map_size[2]
        )

        for x = 1:batch_size
            new_error_signal[x, :, :, :] = reshape(
                error_signal[:, x],
                layer.num_maps,
                layer.feature_map_size[1],
                layer.feature_map_size[2]
            )
        end

        return new_error_signal
    end

    error_signal
end


function Base.size(layer::FeatureMapLayer)
    layer.num_maps * prod(layer.feature_map_size)
end
