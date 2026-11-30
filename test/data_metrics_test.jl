@testset "Data, Preprocessing, & Metrics" begin
    @testset "Standardization" begin
        M = rand(10, 20)
        @test all(abs.(mean(zero_mean(M); dims = 2)) .< 1e-12)
        @test all(abs.(var(unit_variance(M); dims = 2) .- 1.0) .< 1e-12)

        # Constant feature must not produce NaN
        M_const = ones(Float32, 3, 5)
        M_std, μ, σ = standardize(M_const)
        @test all(isfinite, M_std)
        @test all(isfinite, standardize(M_const, μ, σ))
    end

    @testset "one_hot & Batches (2D & 4D WHCN)" begin
        classes = [1, 2]
        targets = [1, 2, 1, 1, 2, 2, 1]
        Y = one_hot(targets, classes; T = Float32)
        @test eltype(Y) == Float32
        @test Y == Float32[1 0 1 1 0 0 1; 0 1 0 0 1 1 0]
        @test_throws ArgumentError one_hot([1, 99], classes)

        X2d = rand(Float32, 4, 7)
        batches = make_batches(X2d, targets; batch_size = 2, classes = classes)
        @test length(batches) == 4
        @test length.(batches) == [2, 2, 2, 1]
        @test batches[1].input == X2d[:, 1:2]
        @test batches[1].labels == [1, 2]
        @test batches[4].input == X2d[:, 7:7]
        @test batches[4].labels == [1]

        # 4D WHCN batching
        X4d = rand(Float32, 6, 6, 3, 7)
        batches4d = make_batches(X4d, targets; batch_size = 3, classes = classes)
        @test length(batches4d) == 3
        @test length.(batches4d) == [3, 3, 1]
        @test batches4d[1].input == X4d[:, :, :, 1:3]
        @test batches4d[3].input == X4d[:, :, :, 7:7]

        # Unsupervised batching
        ae_batches = make_batches(X2d; batch_size = 3)
        @test length(ae_batches) == 3
        @test ae_batches[1].input == ae_batches[1].target
        @test ae_batches[1].labels === nothing
    end

    @testset "Predict & Metrics" begin
        nn_id = NeuralNetwork(Dense(Matrix{Float32}(I, 2, 2), zeros(Float32, 2)); classes = [1, 2])
        @test predict(nn_id, Float32[0.3 0.7; 1.0 0.0]) == [2, 1]
        @test predict(nn_id, Float32[0.1, 0.9]) == 2

        nn_str = NeuralNetwork(
            Dense(Matrix{Float32}(I, 2, 2), zeros(Float32, 2));
            classes = ["cat", "dog"],
        )
        @test predict(nn_str, Float32[0.2 0.9; 0.8 0.1]) == ["dog", "cat"]

        nn_no_cls = NeuralNetwork(Dense(2 => 2))
        @test_throws ArgumentError predict(nn_no_cls, Float32[1.0; 2.0;;])

        @test classification_error([-1, 2, 3, 4, 5], [1, -2, 3, 4, 4]) ≈ 0.6
        @test accuracy([-1, 2, 3, 4, 5], [1, -2, 3, 4, 4]) ≈ 0.4
        @test_throws DimensionMismatch classification_error([1, 2], [1])
    end
end
