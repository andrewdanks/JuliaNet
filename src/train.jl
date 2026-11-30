function fit!(
    nn::NeuralNetwork,
    params::HyperParams,
    training_batches::Vector{Batch},
    validation_batch=nothing,
    config::FitConfig=FitConfig();
    loss_fn::Function=mean_squared_error,
    stop_criterion_fn=nothing,
    params_update_fn=nothing,
    history_watcher_fn=nothing
)
    if config.verbose
        show(params)
    end

    batch_chunks = Vector{Batch}[]
    if config.parallelize
        batch_chunks = get_batch_chunks(training_batches)
    end

    # Keep linked_layers alive across epochs so momentum velocity persists
    linked_layers = get_linked_layers(nn.layers)

    history = FitHistory()
    for current_epoch = 1:params.epochs
        if config.parallelize
            training_loss = fit_epoch_parallel!(nn, linked_layers, params, batch_chunks, loss_fn)
        else
            training_loss = fit_epoch!(linked_layers, params, training_batches, loss_fn)
        end
        record_training_history!(history, training_loss)

        if validation_batch !== nothing
            fit_validation!(nn, params, validation_batch, history, loss_fn)
        end

        if isa(history_watcher_fn, Function)
            history_watcher_fn(history)
        end

        if config.verbose
            show_epoch(stdout, history, current_epoch)
        end

        if config.save_file !== nothing
            if config.verbose
                print("Saving model to ", config.save_file, "...")
            end
            JLD2.jldsave(
                config.save_file;
                model=nn,
                hyper_params=params,
                history=history,
                num_batches=length(training_batches),
                loss_fn=string(loss_fn),
                stop_criterion_fn=string(stop_criterion_fn),
                params_update_fn=string(params_update_fn),
                JULIANET_VERSION=string(JULIANET_VERSION)
            )
            if config.verbose
                println(" Done.")
            end
        end

        if isa(stop_criterion_fn, Function) && stop_criterion_fn(EarlyStopCriterion(current_epoch, history))
            if config.verbose
                println("Early stopping after ", current_epoch, " epochs...")
            end
            break
        end

        if isa(params_update_fn, Function)
            params = params_update_fn(ParamUpdateCriterion(params, current_epoch, history))
        end
    end

    return history
end


function load_model(path::AbstractString)
    JLD2.load(path, "model")
end


function fit_validation!(
    nn::NeuralNetwork,
    params::HyperParams,
    validation_batch::Batch,
    history::FitHistory,
    loss_fn::Function
)
    valid_output = forward_pass(nn, validation_batch.input)
    validation_loss = loss_fn(valid_output, validation_batch.target_output)
    if validation_batch.target_classes !== nothing && !isempty(nn.classes)
        validation_classification_error = test_error(predict_from_output(nn, valid_output), validation_batch.target_classes)
        record_validation_history!(history, validation_loss, validation_classification_error)
    else
        record_validation_history!(history, validation_loss)
    end
end


function fit_epoch!(
    linked_layers::Vector{<:LinkedLayer},
    params::HyperParams,
    batches::Vector{Batch},
    loss_fn::Function
)
    total_loss = 0.0
    for batch in batches
        output = fit_batch!(linked_layers, batch, loss_fn)
        update_weights!(linked_layers, params)
        total_loss += loss_fn(output, batch.target_output)
    end
    total_loss / length(batches)
end


function fit_epoch!(
    nn::NeuralNetwork,
    params::HyperParams,
    batches::Vector{Batch},
    loss_fn::Function
)
    linked_layers = get_linked_layers(nn.layers)
    fit_epoch!(linked_layers, params, batches, loss_fn)
end


function update_weights!(linked_layers::Vector{<:LinkedLayer}, params::HyperParams)
    for layer in linked_layers
        update_weights!(layer, params)
    end
end


function fit_epoch_parallel!(
    nn::NeuralNetwork,
    linked_layers::Vector{<:LinkedLayer},
    params::HyperParams,
    batch_chunks::Vector{Vector{Batch}},
    loss_fn::Function
)
    total_loss = 0.0
    num_layers = length(linked_layers)

    for chunks in batch_chunks
        nchunks = length(chunks)
        chunk_lls = [get_linked_layers(nn.layers) for _ in 1:nchunks]
        chunk_losses = zeros(T_FLOAT, nchunks)
        chunk_sizes = [size(c) for c in chunks]
        total_batch_size = sum(chunk_sizes)

        Threads.@threads for k in 1:nchunks
            output = fit_batch!(chunk_lls[k], chunks[k], loss_fn)
            chunk_losses[k] = loss_fn(output, chunks[k].target_output)
        end

        # Aggregate sample-weighted gradients onto main linked_layers
        for l in 1:num_layers
            if has_weights(linked_layers[l].data_layer)
                agg_gw = zero(chunk_lls[1][l].grad_weights)
                agg_gb = zero(chunk_lls[1][l].grad_biases)
                for k in 1:nchunks
                    w = chunk_sizes[k] / total_batch_size
                    agg_gw .+= w .* chunk_lls[k][l].grad_weights
                    agg_gb .+= w .* chunk_lls[k][l].grad_biases
                end
                linked_layers[l].grad_weights = agg_gw
                linked_layers[l].grad_biases = agg_gb
            end
        end

        update_weights!(linked_layers, params)
        batch_loss = sum((chunk_sizes[k] / total_batch_size) * chunk_losses[k] for k in 1:nchunks)
        total_loss += batch_loss
    end

    total_loss / length(batch_chunks)
end


function fit_batch!(
    linked_layers::Vector{<:LinkedLayer},
    batch::Batch,
    loss_fn::Function=mean_squared_error
)
    output = forward_pass!(batch.input, linked_layers[1])

    last_layer = linked_layers[end]
    error_signal = get_output_error_signal(
        loss_fn,
        last_layer.data_layer.activator,
        output,
        last_layer.pre_activation,
        batch.target_output
    )
    backward_pass!(error_signal, last_layer)

    output
end


function forward_pass!(
    input::InputTensor,
    layer::LinkedLayer
)
    corr = get_corruption_level(layer.data_layer)
    if corr > 0.0
        input = zero_out_with_prob(input, corr)
    end

    layer.input = input
    layer.pre_activation = compute_pre_activation!(layer, input)
    activation = InputTensor(
        get_activator(layer.data_layer.activator)(layer.pre_activation)
    )

    drop_p = get_dropout_coefficient(layer.data_layer)
    if drop_p > 0.0
        @assert drop_p < 1.0 "dropout_coefficient must be < 1.0"
        scale = 1.0 / (1.0 - drop_p)
        mask = T_FLOAT.(rand(size(activation.data)...) .>= drop_p) .* scale
        activation = InputTensor(activation.data .* mask)
        layer.dropout_mask = mask
    else
        layer.dropout_mask = nothing
    end
    layer.activation = activation

    if has_next(layer)
        forward_pass!(layer.activation, layer.next)
    else
        vectorized_data(layer.activation)
    end
end


function forward_pass(nn::NeuralNetwork, input::InputTensor)
    for layer in nn.layers
        pre_activation = get_pre_activation(layer, input)
        activation = get_activator(layer.activator)(pre_activation)
        input = InputTensor(activation)
    end
    vectorized_data(input)
end


function forward_pass(nn::NeuralNetwork, batch::Batch)
    forward_pass(nn, batch.input)
end


function backward_pass!(
    error_signal::T_TENSOR,
    layer::LinkedLayer
)
    layer.grad_weights = get_grad_weights(layer, error_signal)
    layer.grad_biases = get_grad_biases(layer, error_signal)
    if has_prev(layer)
        backward_pass!(
            format_error_signal(
                layer.prev.data_layer,
                get_grad_error_wrt_net(layer, error_signal)
            ),
            layer.prev
        )
    end
end
