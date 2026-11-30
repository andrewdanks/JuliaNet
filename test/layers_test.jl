@testset "Layers, Models, & Type Stability" begin
    rng = MersenneTwister(123)

    @testset "Dense Layer" begin
        d = Dense(4 => 3, relu; rng = rng)
        @test eltype(d.weights) == Float32
        @test size(d.weights) == (3, 4)
        @test length(d.biases) == 3
        @test num_parameters(d) == 15

        x_mat = randn(rng, Float32, 4, 5)
        y_mat = @inferred d(x_mat)
        @test size(y_mat) == (3, 5)
        @test eltype(y_mat) == Float32

        x_vec = randn(rng, Float32, 4)
        y_vec = @inferred d(x_vec)
        @test size(y_vec) == (3,)

        # Custom connection mask
        mask = [1 0 1; 0 1 0]
        dm = Dense(mask, sigmoid; T = Float64, rng = rng)
        @test dm.weights[1, 2] == 0.0
        @test dm.weights[2, 1] == 0.0
        @test dm.weights[2, 3] == 0.0

        # Validation errors
        @test_throws ArgumentError Dense(0 => 3)
        @test_throws ArgumentError Dense(4 => 3; dropout = 1.0)
        @test_throws ArgumentError Dense(4 => 3; corruption = -0.1)
        @test_throws DimensionMismatch Dense(zeros(Float32, 3, 4), zeros(Float32, 2))
        @test_throws DimensionMismatch d(randn(Float32, 5, 2))
    end

    @testset "Conv, MaxPool, & Flatten" begin
        conv = Conv((3, 3), 2 => 4, relu; rng = rng)
        pool = MaxPool((2, 2))
        flat = Flatten()

        @test eltype(conv.weights) == Float32
        @test size(conv.weights) == (3, 3, 2, 4)
        @test num_parameters(conv) == 3 * 3 * 2 * 4 + 4
        @test num_parameters(pool) == 0
        @test num_parameters(flat) == 0

        x = randn(rng, Float32, 8, 8, 2, 5)
        y_conv = @inferred conv(x)
        @test size(y_conv) == (6, 6, 4, 5)

        y_pool = @inferred pool(y_conv)
        @test size(y_pool) == (3, 3, 4, 5)

        y_flat = @inferred flat(y_pool)
        @test size(y_flat) == (36, 5)

        # Size-agnostic: same Conv + MaxPool works on a different spatial input size!
        x_big = randn(rng, Float32, 12, 10, 2, 2)
        @test size(pool(conv(x_big))) == (5, 4, 4, 2)

        @test_throws ArgumentError Conv((0, 3), 1 => 2)
        @test_throws ArgumentError MaxPool((0, 2))
        @test_throws ArgumentError pool(randn(Float32, 1, 1, 1, 1))
        @test_throws ArgumentError flat(randn(Float32, 4))
    end

    @testset "NeuralNetwork, Builders, f32/f64, & Base Methods" begin
        nn = NeuralNetwork(
            Conv((3, 3), 1 => 2, sigmoid; rng = rng),
            MaxPool((2, 2)),
            Flatten(),
            Dense(18 => 3, softmax; rng = rng);
            classes = ["a", "b", "c"],
        )
        @test length(nn) == 4
        @test nn[1] isa Conv
        @test length(collect(nn)) == 4
        @test num_parameters(nn) == (3 * 3 * 1 * 2 + 2) + (3 * 18 + 3)

        x = randn(rng, Float32, 8, 8, 1, 4)
        out = @inferred nn(x)
        @test size(out) == (3, 4)
        @test eltype(out) == Float32

        # f64 / f32 conversion
        nn64 = f64(nn)
        @test eltype(nn64[1].weights) == Float64
        @test eltype(nn64[4].weights) == Float64
        @test eltype(nn64(f64(x))) == Float64
        nn32 = f32(nn64)
        @test eltype(nn32[1].weights) == Float32

        # Builders
        mlp = dense_network([10, 8, 4, 3], relu; dropout = 0.2, classes = 1:3, rng = rng)
        @test length(mlp) == 3
        @test mlp[1].dropout ≈ 0.2f0
        @test mlp[2].dropout ≈ 0.2f0
        @test mlp[3].dropout == 0.0f0

        ae = autoencoder(12, 4, sigmoid; corruption = 0.1, rng = rng)
        @test length(ae) == 2
        @test size(ae(randn(Float32, 12, 5))) == (12, 5)

        sae = stacked_autoencoder(12, [8, 4], tanh; corruption = [0.2, 0.1], rng = rng)
        @test length(sae) == 4
        @test size(sae[1].weights) == (8, 12)
        @test size(sae[2].weights) == (4, 8)
        @test size(sae[3].weights) == (8, 4)
        @test size(sae[4].weights) == (12, 8)

        # Compact & text/plain show
        compact = sprint(show, nn)
        @test occursin("NeuralNetwork(4 layers", compact)
        detailed = sprint(show, MIME("text/plain"), nn)
        @test occursin("Conv((3, 3), 1 => 2, sigmoid)", detailed)
        @test occursin("MaxPool((2, 2))", detailed)
        @test occursin("Flatten()", detailed)
        @test occursin("Dense(18 => 3, softmax)", detailed)
    end
end
