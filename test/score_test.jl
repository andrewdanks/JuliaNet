using JuliaNet
using Test

@testset "Score" begin
    nn = NeuralNetwork()
    nn.classes = [1, 2]

    @test predict(nn, [0.3 0.7; 1.0 0.0]) == [2, 1]
    @test test_error([-1, 2, 3, 4, 5], [1, -2, 3, 4, 4]) ≈ 0.6
    @test accuracy([-1, 2, 3, 4, 5], [1, -2, 3, 4, 4]) ≈ 0.4

    # Non-numeric class labels
    nn_str = NeuralNetwork()
    nn_str.classes = ["cat", "dog"]
    @test predict(nn_str, [0.2 0.9; 0.8 0.1]) == ["dog", "cat"]
    @test test_error(["dog", "cat"], ["dog", "dog"]) ≈ 0.5
end
