using JuliaNet
using LinearAlgebra
using Random
using Statistics
using Test

@testset "JuliaNet" begin
    @testset "Package Quality" begin
        @test isempty(Test.detect_ambiguities(JuliaNet))
        @test isempty(Test.detect_unbound_args(JuliaNet))
    end

    include("activations_losses_test.jl")
    include("conv_ops_test.jl")
    include("layers_test.jl")
    include("data_metrics_test.jl")
    include("gradients_test.jl")
    include("training_test.jl")
end
