using JuliaNet
using Statistics
using Test

@testset "Preprocess" begin
    EPSILON = 1e-8

    @test all(abs.(mean(zero_mean(rand(10, 10)); dims=2)) .< EPSILON)
    @test all(abs.(var(unit_variance(rand(10, 10)); dims=2) .- 1.0) .< EPSILON)

    # Constant feature should not produce NaN
    M_const = ones(3, 5)
    @test all(isfinite, unit_variance(zero_mean(M_const)))

    @test JuliaNet.get_target_output_matrix(
        [1, 2], [1, 2, 1, 1, 2, 2]
    ) == [1 0; 0 1; 1 0; 1 0; 0 1; 0 1]'

    batch_size = 2
    classes = [1, 2]
    target_classes = [1, 2, 1, 1, 2, 2, 1]

    data = rand(2, 7)
    batches = make_batches(data, batch_size, classes, target_classes)
    @test length(batches) == 4
    @test batches[1].input == InputTensor(data[:, 1:2])
    @test batches[1].target_output == [1 0; 0 1]'
    @test batches[1].target_classes == [1, 2]
    @test batches[2].input == InputTensor(data[:, 3:4])
    @test batches[2].target_output == [1 0; 1 0]'
    @test batches[2].target_classes == [1, 1]
    @test batches[3].input == InputTensor(data[:, 5:6])
    @test batches[3].target_output == [0 1; 0 1]'
    @test batches[3].target_classes == [2, 2]
    @test batches[4].input == InputTensor(data[:, 7])
    @test batches[4].target_output == [1 0]'
    @test batches[4].target_classes == [1]

    data4d = rand(7, 3, 28, 28)
    batches = make_batches(data4d, batch_size, classes, target_classes)
    @test length(batches) == 4
    @test batches[1].input == InputTensor(data4d[1:2, :, :, :])
    @test batches[2].input == InputTensor(data4d[3:4, :, :, :])
    @test batches[3].input == InputTensor(data4d[5:6, :, :, :])
    @test batches[4].input == InputTensor(data4d[7:7, :, :, :])

    # Unsupervised batches with input_map_size
    data_img = rand(16, 5)
    ae_batches = make_batches(data_img, 2, (4, 4))
    @test length(ae_batches) == 3
    @test size(ae_batches[1].input) == (2, 1, 4, 4)
    @test size(ae_batches[3].input) == (1, 1, 4, 4)
end
