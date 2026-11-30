function zero_mean(M::AbstractMatrix{T_FLOAT})
    M .- mean(M; dims=2)
end

function zero_mean(M::AbstractMatrix{T_FLOAT}, means::AbstractArray)
    M .- means
end


function unit_variance(M::AbstractMatrix{T_FLOAT})
    std_devs = std(M; dims=2)
    std_devs[std_devs .== 0.0] .= 1.0
    M ./ std_devs
end

function unit_variance(M::AbstractMatrix{T_FLOAT}, std_devs::AbstractArray)
    s = copy(std_devs)
    s[s .== 0.0] .= 1.0
    M ./ s
end


function default_weight_sampler(dims::Tuple{T_UINT, T_UINT})
    default_weight_sampler(dims[1], dims[2])
end


function default_weight_sampler(rows::T_UINT, cols::T_UINT=1)
    val = 4.0 * sqrt(6.0 / (rows + cols))
    rand_range(-val, val, rows, cols)
end


function make_weights(dims::T_2D, weight_sampler::Function=default_weight_sampler)
    weight_sampler(dims)
end


function make_weights(dims::T_4D, weight_sampler::Function=default_weight_sampler)
    if weight_sampler === default_weight_sampler
        # Glorot/Bengio initialization scaled by conv fan_in and fan_out
        fan_in = dims[1] * dims[3] * dims[4]
        fan_out = dims[2] * dims[3] * dims[4]
        val = sqrt(6.0 / (fan_in + fan_out))
        return (2.0 * val) .* rand(T_FLOAT, dims...) .- val
    end
    weights = zeros(T_FLOAT, dims)
    for i = 1:dims[2]
        for j = 1:dims[1]
            weights[j, i, :, :] = weight_sampler(dims[3], dims[4])
        end
    end
    weights
end


function get_target_output_matrix(
    classes::AbstractVector,
    target_classes::AbstractVector
)
    num_classes = length(classes)
    output_size = length(target_classes)
    target_output = zeros(T_FLOAT, num_classes, output_size)
    for j = 1:output_size
        idx = findfirst(==(target_classes[j]), classes)
        @assert idx !== nothing "Target class $(target_classes[j]) not found in classes $classes"
        target_output[idx, j] = 1.0
    end
    target_output
end


function make_batch(
    data::T_TENSOR,
    classes::AbstractVector,
    target_classes::AbstractVector,
    input_map_size=nothing
)
    if input_map_size !== nothing
        data_tensor = InputTensor(data, input_map_size)
    else
        data_tensor = InputTensor(data)
    end
    make_batch(data_tensor, 1:length(target_classes), classes, target_classes)
end


function make_batch(
    data::InputTensor,
    range::UnitRange{T_INT},
    classes::AbstractVector,
    target_classes::AbstractVector
)
    Batch(
        InputTensor(input_range(data, range)),
        get_target_output_matrix(classes, target_classes[range]),
        collect(target_classes[range])
    )
end


function make_batches(
    data::T_TENSOR,
    batch_size::T_INT,
    classes::AbstractVector,
    target_classes::AbstractVector,
    input_map_size=nothing
)
    batches = Batch[]
    if input_map_size !== nothing
        data_tensor = InputTensor(data, input_map_size)
    else
        data_tensor = InputTensor(data)
    end
    i = 1
    while i <= data_tensor.batch_size
        range = i:min(i + batch_size - 1, data_tensor.batch_size)
        push!(batches, make_batch(data_tensor, range, classes, target_classes))
        i += batch_size
    end
    batches
end


function make_batch(
    data::T_TENSOR,
    input_map_size=nothing
)
    if input_map_size !== nothing
        input = InputTensor(data, input_map_size)
    else
        input = InputTensor(data)
    end
    Batch(input, vectorized_data(input))
end


function make_batches(
    data::T_TENSOR,
    batch_size::T_INT,
    input_map_size=nothing
)
    batches = Batch[]
    if input_map_size !== nothing
        data_tensor = InputTensor(data, input_map_size)
    else
        data_tensor = InputTensor(data)
    end
    i = 1
    while i <= data_tensor.batch_size
        range = i:min(i + batch_size - 1, data_tensor.batch_size)
        input = InputTensor(input_range(data_tensor, range))
        push!(batches, Batch(input, vectorized_data(input)))
        i += batch_size
    end
    batches
end
