using JuliaNet
using Test

@testset "Convolution" begin
    M = rand(10, 12, 14)
    k = rand(1, 5, 3)

    konvn_valid = JuliaNet.convn_valid(M, k)
    @test size(konvn_valid) == (10, 8, 12)

    konv2_valid = zeros(10, 8, 12)
    k2 = k[1, :, :]
    for i = 1:10
        konv2_valid[i, :, :] = JuliaNet.conv2_valid(M[i, :, :], k2)
    end
    @test konvn_valid ≈ konv2_valid

    konvn_full = JuliaNet.convn_full(M, k)
    @test size(konvn_full) == (10, 16, 16)

    konv2_full = zeros(10, 16, 16)
    for i = 1:10
        konv2_full[i, :, :] = JuliaNet.conv2_full(M[i, :, :], k2)
    end
    @test konvn_full ≈ konv2_full

    # Direct verification against 1D mathematical convolution
    a = reshape([1.0, 2.0, 3.0], 3, 1)
    b = reshape([4.0, 5.0], 2, 1)
    @test JuliaNet.conv2_valid(a, b) ≈ reshape([13.0, 22.0], 2, 1)
    @test JuliaNet.conv2_full(a, b) ≈ reshape([4.0, 13.0, 22.0, 15.0], 4, 1)
end
