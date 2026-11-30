module JuliaNetJLD2Ext

using JLD2: JLD2
using JuliaNet: JuliaNet, NeuralNetwork

function JuliaNet._save_model_jld2(path::AbstractString, nn::NeuralNetwork; kwargs...)
    JLD2.jldsave(
        path;
        model = nn,
        julianet_version = string(pkgversion(JuliaNet)),
        kwargs...,
    )
    return path
end

function JuliaNet._load_model_jld2(path::AbstractString)
    return JLD2.load(path, "model")
end

end
