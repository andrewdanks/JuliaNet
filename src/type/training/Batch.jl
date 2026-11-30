struct Batch
    input::InputTensor
    target_output::T_TENSOR
    target_classes::Union{Vector, Nothing}

    Batch(input::InputTensor, target_output::T_TENSOR) = new(input, target_output, nothing)
    Batch(input::InputTensor, target_output::T_TENSOR, target_classes::Union{Vector, Nothing}) =
        new(input, target_output, target_classes)
end


function Base.size(batch::Batch)
    batch.input.batch_size
end


function get_chunk_from_batch(batch::Batch, range::UnitRange{T_INT})
    tc = batch.target_classes === nothing ? nothing : batch.target_classes[range]
    Batch(
        InputTensor(input_range(batch.input, range)),
        batch.target_output[:, range],
        tc
    )
end


function get_batch_chunks(batches::Vector{Batch}, num_chunks::T_INT=max(1, Threads.nthreads()))
    batch_chunks = Vector{Batch}[]
    for batch in batches
        batch_size = size(batch)
        n = min(num_chunks, batch_size)
        chunks = Batch[]
        base_size = div(batch_size, n)
        remainder = batch_size % n
        start_idx = 1
        for k = 1:n
            chunk_len = base_size + (k <= remainder ? 1 : 0)
            stop_idx = start_idx + chunk_len - 1
            push!(chunks, get_chunk_from_batch(batch, start_idx:stop_idx))
            start_idx = stop_idx + 1
        end
        push!(batch_chunks, chunks)
    end
    batch_chunks
end
