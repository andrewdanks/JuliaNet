using JuliaNet
using Random
using Test

@testset "JuliaNet" begin
    include("util/convolution_test.jl")
    include("type/InputTensor_test.jl")
    include("preprocess_test.jl")
    include("score_test.jl")
    include("verify_gradients.jl")

    @testset "Training, Optimizers, Parallel, and JLD2 Serialization" begin
        @testset "XOR Convergence (tests biases + non-linear hidden layer)" begin
            Random.seed!(42)
            X = [0.0 0.0 1.0 1.0;
                 0.0 1.0 0.0 1.0]
            Y = [0, 1, 1, 0]
            classes = [0, 1]

            hidden, out = FullyConnectedHiddenAndOutputLayers(2, [8], 2, :tanh, :softmax)
            nn = NeuralNetwork(vcat(hidden, out), classes)
            batches = make_batches(X, 4, classes, Y)

            params = HyperParams(epochs=300, learning_rate=0.2, momentum=0.8, nesterov=true)
            history = fit!(nn, params, batches, nothing, FitConfig(verbose=false); loss_fn=cross_entropy_error)

            @test history.training_loss[end] < 0.05
            @test predict(nn, X) == Y
            @test accuracy(predict(nn, X), Y) == 1.0
        end

        @testset "Momentum Persists Across Epochs & Nesterov Update" begin
            # Single-weight quadratic test: f(w) = 0.5 * (w - 3)^2 -> grad = w - 3
            layer = HiddenLayer(:identity, fill(0.0, 1, 1), [0.0])
            ll = JuliaNet.LinkedLayer(layer)
            ll.grad_weights = fill(-3.0, 1, 1)
            ll.grad_biases = [0.0]

            params = HyperParams(epochs=2, learning_rate=0.1, momentum=0.9, nesterov=true)
            # Step 1: v1 = 0.9*0 - 0.1*(-3) = 0.3; Δ1 = 0 + 1.9*0.3 = 0.57
            JuliaNet.update_weights!(ll, params)
            @test ll.weight_delta ≈ fill(0.3, 1, 1)
            @test layer.weights ≈ fill(0.57, 1, 1)

            # Step 2 with zero grad: v2 = 0.9*0.3 = 0.27; Δ2 = -0.9*0.3 + 1.9*0.27 = 0.243
            ll.grad_weights = fill(0.0, 1, 1)
            JuliaNet.update_weights!(ll, params)
            @test ll.weight_delta ≈ fill(0.27, 1, 1)
            @test layer.weights ≈ fill(0.57 + 0.243, 1, 1)

            # Verify full-batch momentum actually persists across epochs in fit!
            Random.seed!(7)
            X = randn(4, 8)
            Y = [0, 1, 0, 1, 0, 1, 0, 1]
            h1, o1 = FullyConnectedHiddenAndOutputLayers(4, [5], 2, :tanh, :softmax)
            nn_mom = NeuralNetwork(vcat(h1, o1), [0, 1])
            nn_sgd = deepcopy(nn_mom)
            batches = make_batches(X, 8, [0, 1], Y)

            hist_mom = fit!(nn_mom, HyperParams(epochs=5, learning_rate=0.1, momentum=0.9), batches, nothing, FitConfig(verbose=false); loss_fn=cross_entropy_error)
            hist_sgd = fit!(nn_sgd, HyperParams(epochs=5, learning_rate=0.1, momentum=0.0), batches, nothing, FitConfig(verbose=false); loss_fn=cross_entropy_error)
            @test hist_mom.training_loss[end] != hist_sgd.training_loss[end]
        end

        @testset "Parallel Training Matches Serial Training" begin
            Random.seed!(101)
            X = randn(16, 12)
            Y = repeat([0, 1, 2], 4)
            classes = [0, 1, 2]

            h, o = FullyConnectedHiddenAndOutputLayers(16, [6], 3, :sigmoid, :softmax)
            nn_serial = NeuralNetwork(vcat(h, o), classes)
            nn_parallel = deepcopy(nn_serial)

            batches = make_batches(X, 6, classes, Y)
            params = HyperParams(epochs=5, learning_rate=0.2, momentum=0.5, L2_decay=0.01)

            hist_s = fit!(nn_serial, params, batches, nothing, FitConfig(verbose=false, parallelize=false); loss_fn=cross_entropy_error)
            hist_p = fit!(nn_parallel, params, batches, nothing, FitConfig(verbose=false, parallelize=true); loss_fn=cross_entropy_error)

            @test hist_s.training_loss ≈ hist_p.training_loss
            for (ls, lp) in zip(nn_serial.layers, nn_parallel.layers)
                @test ls.weights ≈ lp.weights
                @test ls.biases ≈ lp.biases
            end
        end

        @testset "CNN End-to-End Training & JLD2 Save/Load" begin
            Random.seed!(202)
            # Two linearly-separable 6x6 image patterns: horizontal vs vertical bar
            N = 20
            X_img = zeros(N, 1, 6, 6)
            Y_img = Int[]
            for i in 1:N
                if i <= N ÷ 2
                    X_img[i, 1, 3, :] .= 1.0
                    push!(Y_img, 0)
                else
                    X_img[i, 1, :, 3] .= 1.0
                    push!(Y_img, 1)
                end
                X_img[i, 1, :, :] .+= 0.05 .* randn(6, 6)
            end
            classes = [0, 1]

            conv = ConvolutionalLayer(1, (6, 6), (3, 3), 2, :sigmoid)
            pool = PoolingLayer(conv.num_maps, conv.feature_map_size, (2, 2))
            out = FullyConnectedOutputLayer(size(pool), 2, :softmax)
            nn = NeuralNetwork(NeuralLayer[conv, pool, out], classes)

            batches = make_batches(X_img, 10, classes, Y_img)
            val_batch = make_batch(X_img, classes, Y_img)

            mktempdir() do tmpdir
                save_path = joinpath(tmpdir, "cnn_model.jld2")
                params = HyperParams(epochs=40, learning_rate=0.5, momentum=0.7)
                history = fit!(
                    nn, params, batches, val_batch,
                    FitConfig(save_file=save_path, verbose=false);
                    loss_fn=cross_entropy_error
                )

                @test isfile(save_path)
                @test history.training_loss[end] < history.training_loss[1]
                @test accuracy(predict(nn, X_img), Y_img) >= 0.9

                loaded_nn = load_model(save_path)
                @test forward_pass(loaded_nn, InputTensor(X_img)) ≈ forward_pass(nn, InputTensor(X_img))
                @test predict(loaded_nn, X_img) == predict(nn, X_img)
            end
        end
    end
end
