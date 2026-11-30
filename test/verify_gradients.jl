using JuliaNet
using Random
using Test

const GRAD_EPSILON = 1e-6
const GRAD_THRESHOLD = 1e-5


function _finite_diff_check(nn::NeuralNetwork, linked_layers, batch::Batch, loss_fn::Function; use_training_forward::Bool=false, seed::Int=999)
    max_err = 0.0
    num_bad = 0
    total = 0

    function eval_loss()
        if use_training_forward
            Random.seed!(seed)
            tmp_ll = JuliaNet.get_linked_layers(nn.layers)
            out = JuliaNet.forward_pass!(batch.input, tmp_ll[1])
            return loss_fn(out, batch.target_output)
        else
            out = forward_pass(nn, batch.input)
            return loss_fn(out, batch.target_output)
        end
    end

    for L in 1:length(nn.layers)
        data_layer = nn.layers[L]
        JuliaNet.has_weights(data_layer) || continue
        layer = linked_layers[L]

        # Check weight gradients
        for i in eachindex(data_layer.weights)
            orig = data_layer.weights[i]

            data_layer.weights[i] = orig + GRAD_EPSILON
            loss1 = eval_loss()

            data_layer.weights[i] = orig - GRAD_EPSILON
            loss2 = eval_loss()

            data_layer.weights[i] = orig  # Restore original weight!

            num_grad = (loss1 - loss2) / (2.0 * GRAD_EPSILON)
            ana_grad = layer.grad_weights[i]
            e = abs(num_grad - ana_grad)
            max_err = max(max_err, e)
            if e > GRAD_THRESHOLD
                num_bad += 1
            end
            total += 1
        end

        # Check bias gradients
        for i in eachindex(data_layer.biases)
            orig = data_layer.biases[i]

            data_layer.biases[i] = orig + GRAD_EPSILON
            loss1 = eval_loss()

            data_layer.biases[i] = orig - GRAD_EPSILON
            loss2 = eval_loss()

            data_layer.biases[i] = orig  # Restore original bias!

            num_grad = (loss1 - loss2) / (2.0 * GRAD_EPSILON)
            ana_grad = layer.grad_biases[i]
            e = abs(num_grad - ana_grad)
            max_err = max(max_err, e)
            if e > GRAD_THRESHOLD
                num_bad += 1
            end
            total += 1
        end
    end

    if num_bad > 0
        @warn "Gradient check failed" num_bad total max_err
        return false
    end
    return true
end


function verify_network(nn::NeuralNetwork, batch::Batch, loss_fn::Function; use_training_forward::Bool=false, seed::Int=999)
    linked_layers = JuliaNet.get_linked_layers(nn.layers)
    if use_training_forward
        Random.seed!(seed)
    end
    JuliaNet.fit_batch!(linked_layers, batch, loss_fn)
    _finite_diff_check(nn, linked_layers, batch, loss_fn; use_training_forward=use_training_forward, seed=seed)
end


@testset "Numerical Gradient Checks" begin
    Random.seed!(12345)
    input_dimensions = (8, 8)
    NUM_FEATURES = prod(input_dimensions)
    X = rand(NUM_FEATURES, 6)
    Y = [0, 1, 2, 0, 1, 2]
    classes = [0, 1, 2]
    NUM_CLASSES = length(classes)

    @testset "MLP + Softmax + Cross Entropy (sigmoid, tanh, lecun_tanh, identity, relu)" begin
        batch = make_batch(X, classes, Y)
        for act in (:sigmoid, :tanh, :lecun_tanh, :identity, :relu)
            hidden_layers, output_layer = FullyConnectedHiddenAndOutputLayers(
                NUM_FEATURES, [8, 6], NUM_CLASSES, act, :softmax
            )
            # Non-zero biases so bias gradients are exercised away from 0
            for l in vcat(hidden_layers, output_layer)
                l.biases .= randn(length(l.biases)) .* 0.1
            end
            nn = NeuralNetwork(vcat(hidden_layers, output_layer), classes)
            @test verify_network(nn, batch, cross_entropy_error)
        end
    end

    @testset "MLP + Softmax + Mean Squared Error" begin
        batch = make_batch(X, classes, Y)
        hidden_layers, output_layer = FullyConnectedHiddenAndOutputLayers(
            NUM_FEATURES, [8, 6], NUM_CLASSES, :tanh, :softmax
        )
        nn = NeuralNetwork(vcat(hidden_layers, output_layer), classes)
        @test verify_network(nn, batch, mean_squared_error)
    end

    @testset "Autoencoder & StackedAutoencoder" begin
        batch = make_batch(X)
        ae = Autoencoder(NUM_FEATURES, 10, :sigmoid)
        @test verify_network(ae, batch, mean_squared_error)

        sae = StackedAutoencoder(NUM_FEATURES, [12, 6], :tanh)
        @test length(sae.layers) == 4
        @test size(sae.layers[1]) == 12
        @test size(sae.layers[2]) == 6
        @test size(sae.layers[3]) == 12
        @test size(sae.layers[4]) == NUM_FEATURES
        @test verify_network(sae, batch, mean_squared_error)
    end

    @testset "CNN: Conv -> Pool -> FC -> Softmax (CE)" begin
        X_img = rand(4, 2, 8, 8)
        Y_img = [0, 1, 2, 1]
        batch = make_batch(X_img, classes, Y_img)

        conv1 = ConvolutionalLayer(2, (8, 8), (3, 3), 3, :sigmoid)
        conv1.biases .= randn(3) .* 0.1
        pool1 = PoolingLayer(conv1.num_maps, conv1.feature_map_size, (2, 2))
        fc_hidden, fc_out = FullyConnectedHiddenAndOutputLayers(size(pool1), [5], NUM_CLASSES, :tanh, :softmax)

        nn = NeuralNetwork(vcat(NeuralLayer[conv1, pool1], fc_hidden, fc_out), classes)
        @test verify_network(nn, batch, cross_entropy_error)
    end

    @testset "CNN: Stacked Conv -> Conv -> Non-square Pool -> FC" begin
        # 7x9 input -> 3x2 kernel -> 5x8 -> 2x3 kernel -> 4x6 -> 2x2 pool -> 2x3
        X_rect = rand(3, 1, 7, 9)
        Y_rect = [0, 1, 2]
        batch = make_batch(X_rect, classes, Y_rect)

        conv1 = ConvolutionalLayer(1, (7, 9), (3, 2), 2, :lecun_tanh)
        conv1.biases .= randn(2) .* 0.1
        conv2 = ConvolutionalLayer(conv1.num_maps, conv1.feature_map_size, (2, 3), 3, :sigmoid)
        conv2.biases .= randn(3) .* 0.1
        pool1 = PoolingLayer(conv2.num_maps, conv2.feature_map_size, (2, 2))
        fc_out = FullyConnectedOutputLayer(size(pool1), NUM_CLASSES, :softmax)

        nn = NeuralNetwork(NeuralLayer[conv1, conv2, pool1, fc_out], classes)
        @test verify_network(nn, batch, cross_entropy_error)
    end

    @testset "Dropout Gradient Check (MLP + CNN)" begin
        batch = make_batch(X, classes, Y)
        hidden_layers, output_layer = FullyConnectedHiddenAndOutputLayers(
            NUM_FEATURES, [10, 8], NUM_CLASSES, :sigmoid, :softmax
        )
        hidden_layers[1].dropout_coefficient = 0.4
        hidden_layers[2].dropout_coefficient = 0.3
        nn = NeuralNetwork(vcat(hidden_layers, output_layer), classes)
        @test verify_network(nn, batch, cross_entropy_error; use_training_forward=true, seed=777)

        X_img = rand(4, 1, 6, 6)
        Y_img = [0, 1, 2, 0]
        batch_cnn = make_batch(X_img, classes, Y_img)
        conv1 = ConvolutionalLayer(1, (6, 6), (3, 3), 2, :sigmoid)
        conv1.dropout_coefficient = 0.3
        pool1 = PoolingLayer(conv1.num_maps, conv1.feature_map_size, (2, 2))
        fc_out = FullyConnectedOutputLayer(size(pool1), NUM_CLASSES, :softmax)
        nn_cnn = NeuralNetwork(NeuralLayer[conv1, pool1, fc_out], classes)
        @test verify_network(nn_cnn, batch_cnn, cross_entropy_error; use_training_forward=true, seed=888)
    end
end
