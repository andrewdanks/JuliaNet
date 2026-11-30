"""
    JuliaNet

A lightweight, pure-Julia deep neural network framework supporting MLPs, CNNs,
autoencoders, custom activations and losses, multithreaded mini-batch training, and
optional JLD2 checkpointing.
"""
module JuliaNet

using LinearAlgebra: LinearAlgebra
using Random: AbstractRNG, Random, Xoshiro, randperm
using Statistics: mean, std

include("activations.jl")
include("initializers.jl")
include("conv_ops.jl")
include("losses.jl")

include("layers/abstract.jl")
include("layers/dense.jl")
include("layers/conv.jl")
include("layers/pool.jl")
include("layers/flatten.jl")

include("network.jl")
include("optimizers.jl")
include("data.jl")
include("metrics.jl")
include("serialization.jl")
include("training.jl")

# Layers & models
export AbstractLayer,
    Dense,
    Conv,
    MaxPool,
    Flatten,
    NeuralNetwork,
    dense_network,
    autoencoder,
    stacked_autoencoder,
    num_parameters,
    f32,
    f64

# Activations & extensibility
export sigmoid,
    relu,
    leaky_relu,
    lecun_tanh,
    softmax,
    activation_derivative

# Initializers
export glorot_uniform,
    glorot_normal,
    he_normal

# Losses & extensibility
export mse_loss,
    cross_entropy,
    loss_gradient

# Optimizers
export AbstractOptimizer,
    SGD,
    Adam

# Data & preprocessing
export Batch,
    make_batch,
    make_batches,
    one_hot,
    zero_mean,
    unit_variance,
    standardize

# Training, evaluation, & serialization
export FitHistory,
    fit!,
    predict,
    accuracy,
    classification_error,
    save_model,
    load_model

end
