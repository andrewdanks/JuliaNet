@testset "Activations & Losses" begin
    @testset "Float32 Precision Preservation" begin
        x32 = Float32[-100.0, -1.0, 0.0, 1.0, 100.0]
        @test eltype(sigmoid(x32)) == Float32
        @test all(isfinite, sigmoid(x32))
        @test sigmoid(0.0f0) === 0.5f0

        @test eltype(relu(x32)) == Float32
        @test relu(-2.0f0) === 0.0f0
        @test relu(3.0f0) === 3.0f0

        @test eltype(leaky_relu(x32)) == Float32
        @test leaky_relu(-2.0f0) ≈ -0.02f0
        @test leaky_relu(3.0f0) === 3.0f0

        @test eltype(lecun_tanh(x32)) == Float32
        @test lecun_tanh(0.0f0) === 0.0f0

        M32 = Float32[1000.0 1.0; 1001.0 2.0; 999.0 3.0]
        s32 = softmax(M32)
        @test eltype(s32) == Float32
        @test all(isfinite, s32)
        @test all(isapprox.(sum(s32; dims = 1), 1.0f0; atol = 1f-6))

        v32 = Float32[1.0, 2.0, 3.0]
        sv32 = softmax(v32)
        @test eltype(sv32) == Float32
        @test sum(sv32) ≈ 1.0f0
    end

    @testset "Loss Functions & Validation" begin
        y_hat = Float32[0.7 0.2; 0.3 0.8]
        y = Float32[1.0 0.0; 0.0 1.0]

        @test mse_loss(y_hat, y) isa Float32
        @test mse_loss(y, y) === 0.0f0
        @test mse_loss(y_hat, y) ≈ 0.5f0 * ((0.09f0 + 0.09f0) + (0.04f0 + 0.04f0)) / 2.0f0

        @test cross_entropy(y_hat, y) isa Float32
        @test cross_entropy(y_hat, y) ≈ -(log(0.7f0) + log(0.8f0)) / 2.0f0

        # Guard against log(0)
        @test isfinite(cross_entropy(Float32[0.0; 1.0;;], Float32[1.0; 0.0;;]))

        @test_throws DimensionMismatch mse_loss(zeros(2, 3), zeros(2, 4))
        @test_throws DimensionMismatch cross_entropy(zeros(2, 3), zeros(3, 3))
    end
end
