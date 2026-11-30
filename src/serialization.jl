# Extension hook functions implemented by `ext/JuliaNetJLD2Ext.jl` when `JLD2` is loaded.
function _save_model_jld2 end
function _load_model_jld2 end

"""
    save_model(path::AbstractString, nn::NeuralNetwork; kwargs...)

Save `nn` (and any optional metadata keyword arguments such as `history` or `optimizer`)
to a JLD2 file at `path`.

Requires `JLD2` to be loaded (`using JLD2`).
"""
function save_model(path::AbstractString, nn::NeuralNetwork; kwargs...)
    if isempty(methods(_save_model_jld2))
        error(
            "JLD2 is required for saving models. Add and load it with `using JLD2` first.",
        )
    end
    return _save_model_jld2(path, nn; kwargs...)
end

"""
    load_model(path::AbstractString) -> NeuralNetwork

Load a [`NeuralNetwork`](@ref) saved with [`save_model`](@ref) from `path`.

Requires `JLD2` to be loaded (`using JLD2`).
"""
function load_model(path::AbstractString)
    if isempty(methods(_load_model_jld2))
        error(
            "JLD2 is required for loading models. Add and load it with `using JLD2` first.",
        )
    end
    return _load_model_jld2(path)
end
