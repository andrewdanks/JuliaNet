@testset "Convolution Operations" begin
    @testset "2D Valid & Full Convolution" begin
        a = reshape([1.0, 2.0, 3.0], 3, 1)
        b = reshape([4.0, 5.0], 2, 1)
        @test JuliaNet.conv2_valid(a, b) ≈ reshape([13.0, 22.0], 2, 1)
        @test JuliaNet.conv2_full(a, b) ≈ reshape([4.0, 13.0, 22.0, 15.0], 4, 1)

        A32 = rand(Float32, 8, 9)
        K32 = rand(Float32, 3, 4)
        V32 = JuliaNet.conv2_valid(A32, K32)
        F32 = JuliaNet.conv2_full(A32, K32)
        @test eltype(V32) == Float32
        @test eltype(F32) == Float32
        @test size(V32) == (6, 6)
        @test size(F32) == (10, 12)

        @test_throws ArgumentError JuliaNet.conv2_valid(rand(2, 2), rand(3, 3))
    end

    @testset "4D WHCN Conv Matches 2D Valid Convolution" begin
        rng = MersenneTwister(11)
        X = randn(rng, Float32, 7, 9, 2, 3)
        W = randn(rng, Float32, 3, 2, 2, 4)
        b = randn(rng, Float32, 4)

        Z = JuliaNet.conv_forward(X, W, b)
        @test eltype(Z) == Float32
        @test size(Z) == (5, 8, 4, 3)

        for n in 1:3, c_out in 1:4
            expected = fill(b[c_out], 5, 8)
            for c_in in 1:2
                expected .+= JuliaNet.conv2_valid(X[:, :, c_in, n], W[:, :, c_in, c_out])
            end
            @test Z[:, :, c_out, n] ≈ expected
        end

        @test_throws DimensionMismatch JuliaNet.conv_forward(X, randn(Float32, 3, 2, 5, 4), b)
        @test_throws ArgumentError JuliaNet.conv_forward(randn(Float32, 2, 2, 2, 1), W, b)
    end
end
