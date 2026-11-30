@testset "JLD2 Extension Guard Before Loading JLD2" begin
    nn_dummy = NeuralNetwork(Dense(2 => 2))
    @test_throws ErrorException save_model("unused.jld2", nn_dummy)
    @test_throws ErrorException load_model("unused.jld2")
end

using JLD2

@testset "Training, Optimizers, Parallel, & JLD2 Extension" begin

    @testset "XOR Convergence (SGD Nesterov & Adam)" begin
        X = Float32[
            0 0 1 1
            0 1 0 1
        ]
        Y = [0, 1, 1, 0]
        classes = [0, 1]
        batches = make_batches(X, Y; batch_size = 4, classes = classes)

        nn_sgd = dense_network([2, 8, 2], tanh; output_activation = softmax, classes = classes, rng = MersenneTwister(42))
        hist_sgd = fit!(
            nn_sgd,
            batches;
            optimizer = SGD(; lr = 0.2, momentum = 0.8, nesterov = true),
            loss = cross_entropy,
            epochs = 300,
            verbose = false,
        )
        @test length(hist_sgd) == 300
        @test hist_sgd.train_loss[end] < 0.05
        @test predict(nn_sgd, X) == Y
        @test accuracy(predict(nn_sgd, X), Y) == 1.0

        nn_adam = dense_network([2, 8, 2], tanh; output_activation = softmax, classes = classes, rng = MersenneTwister(42))
        hist_adam = fit!(
            nn_adam,
            batches;
            optimizer = Adam(; lr = 0.05),
            loss = cross_entropy,
            epochs = 200,
            verbose = false,
        )
        @test hist_adam.train_loss[end] < 0.05
        @test predict(nn_adam, X) == Y
    end

    @testset "Nesterov Update Exactness & Momentum Persistence" begin
        layer = Dense(fill(0.0, 1, 1), [0.0], identity)
        nn = NeuralNetwork(layer)
        opt = SGD(; lr = 0.1, momentum = 0.9, nesterov = true)
        state = JuliaNet.init_state(opt, nn)

        # Step 1: v1 = 0.9*0 - 0.1*(-3) = 0.3; Δ1 = 0.9*0.3 - 0.1*(-3) = 0.57
        JuliaNet.update!(opt, state, nn, ((weights = fill(-3.0, 1, 1), biases = [0.0]),))
        @test state[1].v_weights ≈ fill(0.3, 1, 1)
        @test layer.weights ≈ fill(0.57, 1, 1)

        # Step 2 with zero grad: v2 = 0.9*0.3 = 0.27; Δ2 = 0.9*0.27 = 0.243
        JuliaNet.update!(opt, state, nn, ((weights = fill(0.0, 1, 1), biases = [0.0]),))
        @test state[1].v_weights ≈ fill(0.27, 1, 1)
        @test layer.weights ≈ fill(0.57 + 0.243, 1, 1)

        # Full-batch momentum must persist across epochs in fit!
        rng = MersenneTwister(7)
        X = randn(rng, Float32, 4, 8)
        Y = [0, 1, 0, 1, 0, 1, 0, 1]
        nn_mom = dense_network([4, 5, 2], tanh; output_activation = softmax, classes = [0, 1], rng = rng)
        nn_plain = deepcopy(nn_mom)
        batches = make_batches(X, Y; batch_size = 8, classes = [0, 1])

        h_mom = fit!(nn_mom, batches; optimizer = SGD(; lr = 0.1, momentum = 0.9), loss = cross_entropy, epochs = 5, verbose = false)
        h_plain = fit!(nn_plain, batches; optimizer = SGD(; lr = 0.1, momentum = 0.0), loss = cross_entropy, epochs = 5, verbose = false)
        @test h_mom.train_loss[end] != h_plain.train_loss[end]
    end

    @testset "Callbacks (stop_when & on_epoch Optimizer Schedule)" begin
        rng = MersenneTwister(55)
        X = randn(rng, Float32, 4, 8)
        Y = [0, 1, 0, 1, 0, 1, 0, 1]
        batches = make_batches(X, Y; batch_size = 4, classes = [0, 1])
        nn = dense_network([4, 4, 2], relu; output_activation = softmax, classes = [0, 1], rng = rng)

        seen_lrs = Float64[]
        hist = fit!(
            nn,
            batches;
            optimizer = SGD(; lr = 0.1),
            loss = cross_entropy,
            epochs = 10,
            verbose = false,
            stop_when = (epoch, h) -> epoch >= 3,
            on_epoch = (epoch, h, opt) -> begin
                push!(seen_lrs, opt.lr)
                SGD(; lr = opt.lr * 0.5)
            end,
        )
        @test length(hist) == 3
        @test seen_lrs == [0.1, 0.05]
    end

    @testset "Parallel Training Matches Serial Training" begin
        rng = MersenneTwister(101)
        X = randn(rng, Float64, 16, 12)
        Y = repeat([0, 1, 2], 4)
        classes = [0, 1, 2]

        nn_serial = dense_network([16, 6, 3], sigmoid; output_activation = softmax, classes = classes, T = Float64, rng = rng)
        nn_parallel = deepcopy(nn_serial)

        batches = make_batches(X, Y; batch_size = 6, classes = classes)
        opt = SGD(; lr = 0.2, momentum = 0.5, weight_decay = 0.01)

        hist_s = fit!(nn_serial, batches; optimizer = opt, loss = cross_entropy, epochs = 5, verbose = false, parallel = false)
        hist_p = fit!(nn_parallel, batches; optimizer = opt, loss = cross_entropy, epochs = 5, verbose = false, parallel = true)

        @test hist_s.train_loss ≈ hist_p.train_loss
        for (ls, lp) in zip(nn_serial, nn_parallel)
            @test ls.weights ≈ lp.weights
            @test ls.biases ≈ lp.biases
        end
    end

    @testset "CNN End-to-End Training & JLD2 Package Extension" begin
        rng = MersenneTwister(202)
        N = 20
        X_img = zeros(Float32, 6, 6, 1, N)
        Y_img = Int[]
        for n in 1:N
            if n <= N ÷ 2
                X_img[3, :, 1, n] .= 1.0f0
                push!(Y_img, 0)
            else
                X_img[:, 3, 1, n] .= 1.0f0
                push!(Y_img, 1)
            end
            X_img[:, :, 1, n] .+= 0.05f0 .* randn(rng, Float32, 6, 6)
        end
        classes = [0, 1]

        nn = NeuralNetwork(
            Conv((3, 3), 1 => 2, sigmoid; rng = rng),
            MaxPool((2, 2)),
            Flatten(),
            Dense(2 * 2 * 2 => 2, softmax; rng = rng);
            classes = classes,
        )

        batches = make_batches(X_img, Y_img; batch_size = 10, classes = classes)
        val_batch = make_batch(X_img, Y_img; classes = classes)

        mktempdir() do tmpdir
            save_path = joinpath(tmpdir, "cnn_model.jld2")
            history = fit!(
                nn,
                batches;
                val_data = val_batch,
                optimizer = SGD(; lr = 0.5, momentum = 0.7),
                loss = cross_entropy,
                epochs = 40,
                verbose = false,
                save_path = save_path,
            )

            @test isfile(save_path)
            @test history.train_loss[end] < history.train_loss[1]
            @test length(history.val_loss) == 40
            @test length(history.val_error) == 40
            @test accuracy(predict(nn, X_img), Y_img) >= 0.9

            loaded_nn = load_model(save_path)
            @test loaded_nn(X_img) ≈ nn(X_img)
            @test predict(loaded_nn, X_img) == predict(nn, X_img)
        end
    end
end
