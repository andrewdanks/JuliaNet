"""
    FitHistory

Records per-epoch training and validation metrics returned by [`fit!`](@ref).

# Fields
- `train_loss::Vector{Float64}`: mean training loss per epoch.
- `val_loss::Vector{Float64}`: validation loss per epoch (when `val_data` is provided).
- `val_error::Vector{Float64}`: validation classification error per epoch (when `val_data`
  includes class labels and `nn.classes !== nothing`).
"""
struct FitHistory
    train_loss::Vector{Float64}
    val_loss::Vector{Float64}
    val_error::Vector{Float64}

    FitHistory() = new(Float64[], Float64[], Float64[])
end

Base.length(h::FitHistory) = length(h.train_loss)

function Base.show(io::IO, h::FitHistory)
    print(io, "FitHistory(", length(h), " epochs")
    if !isempty(h.train_loss)
        print(io, ", train_loss=", round(h.train_loss[end]; digits = 5))
    end
    if !isempty(h.val_loss)
        print(io, ", val_loss=", round(h.val_loss[end]; digits = 5))
    end
    print(io, ")")
end

function _show_epoch(io::IO, h::FitHistory, epoch::Int)
    print(io, "Epoch ", epoch, ": train_loss=", round(h.train_loss[epoch]; digits = 5))
    if length(h.val_loss) >= epoch
        print(io, ", val_loss=", round(h.val_loss[epoch]; digits = 5))
    end
    if length(h.val_error) >= epoch
        print(io, ", val_error=", round(h.val_error[epoch]; digits = 5))
    end
    println(io)
end

function Base.show(io::IO, ::MIME"text/plain", h::FitHistory)
    println(io, "FitHistory (", length(h), " epochs):")
    for epoch in 1:length(h)
        print(io, "  ")
        _show_epoch(io, h, epoch)
    end
end

# Compute output, scalar loss, and parameter gradient tuple for one batch.
function compute_gradients(
    nn::NeuralNetwork,
    batch::Batch,
    loss,
    rng::AbstractRNG = Random.default_rng(),
)
    output, caches = _forward_train_chain(nn.layers, batch.input, rng)
    batch_loss = Float64(loss(output, batch.target))

    last_layer = nn.layers[end]
    fused =
        layer_dropout(last_layer) == 0 ?
        fused_output_gradient(loss, layer_activation(last_layer), output, batch.target) :
        nothing

    if fused !== nothing
        _, grads = _backward_chain(nn.layers, fused, caches; pre_activation_grad = true)
    else
        d_out = loss_gradient(loss, output, batch.target)
        _, grads = _backward_chain(nn.layers, d_out, caches; pre_activation_grad = false)
    end

    return output, batch_loss, grads
end

_scale_grad(::Nothing, ::Real) = nothing

function _scale_grad(g::NamedTuple, w::Real)
    wt = oftype(first(g.weights), w)
    return (weights = g.weights .* wt, biases = g.biases .* wt)
end

_add_grad!(::Nothing, ::Nothing, ::Real) = nothing

function _add_grad!(acc::NamedTuple, g::NamedTuple, w::Real)
    wt = oftype(first(acc.weights), w)
    acc.weights .+= wt .* g.weights
    acc.biases .+= wt .* g.biases
    return nothing
end

function _fit_epoch!(
    nn::NeuralNetwork,
    opt::AbstractOptimizer,
    opt_state::Tuple,
    batches::AbstractVector{<:Batch},
    loss,
    rng::AbstractRNG,
)
    total_loss = 0.0
    for batch in batches
        _, batch_loss, grads = compute_gradients(nn, batch, loss, rng)
        update!(opt, opt_state, nn, grads)
        total_loss += batch_loss
    end
    return total_loss / length(batches)
end

function _fit_epoch_parallel!(
    nn::NeuralNetwork,
    opt::AbstractOptimizer,
    opt_state::Tuple,
    batch_chunks::Vector{Vector{Batch}},
    loss,
    rng::AbstractRNG,
)
    total_loss = 0.0
    for chunks in batch_chunks
        nchunks = length(chunks)
        chunk_sizes = [length(c) for c in chunks]
        total_n = sum(chunk_sizes)
        chunk_losses = Vector{Float64}(undef, nchunks)
        chunk_grads = Vector{Any}(undef, nchunks)
        # Derive deterministic, independent per-chunk RNGs from the parent rng
        chunk_rngs = [Xoshiro(rand(rng, UInt64)) for _ in 1:nchunks]

        Threads.@threads for k in 1:nchunks
            _, closs, cgrads = compute_gradients(nn, chunks[k], loss, chunk_rngs[k])
            chunk_losses[k] = closs
            chunk_grads[k] = cgrads
        end

        w1 = chunk_sizes[1] / total_n
        agg_grads = map(g -> _scale_grad(g, w1), chunk_grads[1])
        for k in 2:nchunks
            wk = chunk_sizes[k] / total_n
            foreach((a, g) -> _add_grad!(a, g, wk), agg_grads, chunk_grads[k])
        end

        update!(opt, opt_state, nn, agg_grads)
        batch_loss = sum((chunk_sizes[k] / total_n) * chunk_losses[k] for k in 1:nchunks)
        total_loss += batch_loss
    end
    return total_loss / length(batch_chunks)
end

function _evaluate_validation!(
    nn::NeuralNetwork,
    val_batch::Batch,
    history::FitHistory,
    loss,
)
    val_out = nn(val_batch.input)
    push!(history.val_loss, Float64(loss(val_out, val_batch.target)))
    if val_batch.labels !== nothing && nn.classes !== nothing
        preds = _predict_from_output(nn.classes, val_out)
        push!(history.val_error, classification_error(preds, val_batch.labels))
    end
    return nothing
end

"""
    fit!(nn::NeuralNetwork, train_batches; kwargs...) -> FitHistory

Train `nn` in place over `train_batches` and return a [`FitHistory`](@ref).

# Keywords
- `optimizer::AbstractOptimizer = SGD()`: parameter update rule (e.g., [`SGD`](@ref), [`Adam`](@ref)).
- `loss = mse_loss`: loss function (e.g., [`mse_loss`](@ref), [`cross_entropy`](@ref)).
- `epochs::Integer = 1`: number of passes over `train_batches`.
- `val_data::Union{Batch,Nothing} = nothing`: optional validation [`Batch`](@ref).
- `verbose::Bool = true`: print per-epoch metrics to `io`.
- `io::IO = stdout`: output stream used when `verbose=true`.
- `parallel::Bool = false`: parallelize mini-batch gradient computation across Julia threads.
- `save_path::Union{AbstractString,Nothing} = nothing`: checkpoint path saved after each epoch via [`save_model`](@ref) (requires `using JLD2`).
- `stop_when = nothing`: optional callable `(epoch, history) -> Bool` for early stopping.
- `on_epoch = nothing`: optional callable `(epoch, history, optimizer)` invoked after each epoch; if it returns an `AbstractOptimizer`, that optimizer is used for subsequent epochs.
- `rng::AbstractRNG = Random.default_rng()`: RNG for dropout, corruption, and parallel chunk seeding.
"""
function fit!(
    nn::NeuralNetwork,
    train_batches::AbstractVector{<:Batch};
    optimizer::AbstractOptimizer = SGD(),
    loss = mse_loss,
    epochs::Integer = 1,
    val_data::Union{Batch,Nothing} = nothing,
    verbose::Bool = true,
    io::IO = stdout,
    parallel::Bool = false,
    save_path::Union{AbstractString,Nothing} = nothing,
    stop_when = nothing,
    on_epoch = nothing,
    rng::AbstractRNG = Random.default_rng(),
)
    isempty(nn.layers) && throw(ArgumentError("Cannot fit a NeuralNetwork with no layers"))
    isempty(train_batches) && throw(ArgumentError("train_batches must not be empty"))
    epochs >= 1 || throw(ArgumentError("epochs must be >= 1, got $epochs"))

    batch_chunks =
        parallel ? [_chunk_batch(b, max(1, Threads.nthreads())) for b in train_batches] :
        Vector{Batch}[]

    opt = optimizer
    opt_state = init_state(opt, nn)
    history = FitHistory()

    if verbose
        println(io, "Training ", nn, " with ", opt)
    end

    for epoch in 1:Int(epochs)
        train_loss = if parallel
            _fit_epoch_parallel!(nn, opt, opt_state, batch_chunks, loss, rng)
        else
            _fit_epoch!(nn, opt, opt_state, train_batches, loss, rng)
        end
        push!(history.train_loss, train_loss)

        if val_data !== nothing
            _evaluate_validation!(nn, val_data, history, loss)
        end

        if verbose
            _show_epoch(io, history, epoch)
        end

        if save_path !== nothing
            save_model(save_path, nn; history = history, optimizer = opt)
        end

        if stop_when !== nothing && stop_when(epoch, history)
            verbose && println(io, "Early stopping at epoch ", epoch)
            break
        end

        if on_epoch !== nothing
            updated = on_epoch(epoch, history, opt)
            if updated isa AbstractOptimizer
                if typeof(updated) !== typeof(opt)
                    opt_state = init_state(updated, nn)
                end
                opt = updated
            end
        end
    end

    return history
end
