using JuliaNet
using Test

@testset "InputTensor" begin
    # 1D tests
    M = rand(784)
    input_tensor = InputTensor(M)

    @test M == vec(JuliaNet.vectorized_data(input_tensor))
    @test M == vec(JuliaNet.input_data(input_tensor, 1))
    @test M == vec(JuliaNet.map_data(input_tensor, 1))
    @test M == vec(JuliaNet.input_map_data(input_tensor, 1, 1))

    # 2D tests
    M = rand(784, 100)
    input_tensor = InputTensor(M)

    @test M == JuliaNet.vectorized_data(input_tensor)
    @test M[:, 99] == vec(JuliaNet.input_data(input_tensor, 99))
    @test M == dropdims(JuliaNet.map_data(input_tensor, 1); dims=2)'
    @test M[:, 99] == vec(JuliaNet.input_map_data(input_tensor, 99, 1))
    @test M[:, 5:12] == dropdims(JuliaNet.input_range(input_tensor, 5:12); dims=(2, 3))'

    # 3D tests
    M = rand(100, 3, 784)

    input_tensor = InputTensor(M)
    @test M[99, :, :] == dropdims(JuliaNet.input_data(input_tensor, 99); dims=3)
    @test M[:, 2, :] == dropdims(JuliaNet.map_data(input_tensor, 2); dims=3)
    @test M[99, 2, :] == dropdims(JuliaNet.input_map_data(input_tensor, 99, 2); dims=2)
    @test M[5:12, :, :] == dropdims(JuliaNet.input_range(input_tensor, 5:12); dims=4)

    input_tensor = InputTensor(M, (28, 28))
    @test reshape(M[99, :, :], 3, 28, 28) == JuliaNet.input_data(input_tensor, 99)
    @test reshape(M[:, 2, :], 100, 28, 28) == JuliaNet.map_data(input_tensor, 2)
    @test reshape(M[99, 2, :], 28, 28) == JuliaNet.input_map_data(input_tensor, 99, 2)
    @test reshape(M[5:12, :, :], 8, 3, 28, 28) == JuliaNet.input_range(input_tensor, 5:12)

    # 4D tests
    M = rand(100, 3, 28, 28)
    input_tensor = InputTensor(M)
    @test M[99, :, :, :] == JuliaNet.input_data(input_tensor, 99)
    @test M[:, 2, :, :] == JuliaNet.map_data(input_tensor, 2)
    @test M[99, 2, :, :] == JuliaNet.input_map_data(input_tensor, 99, 2)
    @test M[5:12, :, :, :] == JuliaNet.input_range(input_tensor, 5:12)
end
