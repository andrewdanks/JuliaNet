module JuliaNet

using JLD2
using LinearAlgebra
using Random
using Statistics

import Base: +, ==, push!, size, ndims, getindex, show

include("constants.jl")

include("util/activation.jl")

include("type/InputTensor.jl")
include("preprocess.jl")
include("type/training/Batch.jl")
include("type/training/FitHistory.jl")
include("type/training/other.jl")
include("type/layers/NeuralLayer.jl")
include("type/layers/HiddenLayer.jl")
include("type/layers/FeatureMapLayer.jl")
include("type/layers/ConvolutionalLayer.jl")
include("type/layers/PoolingLayer.jl")
include("type/NeuralNetwork.jl")

# Factories for the data types
include("factory/NeuralLayer.jl")

include("util/linked_layers.jl")
include("util/misc.jl")
include("util/matrix.jl")
include("util/convolution.jl")

include("loss.jl")
include("train.jl")
include("score.jl")
include("early_stopping.jl")

export fit!,
       forward_pass,
       predict,
       predict_from_output,
       test_error,
       sample_weights,
       accuracy,
       load_model

export NeuralNetwork,
       NeuralLayer,
       Autoencoder,
       StackedAutoencoder,
       HiddenLayer,
       ConvolutionalLayer,
       PoolingLayer,
       HyperParams,
       FitConfig,
       FitHistory,
       EarlyStopCriterion,
       ParamUpdateCriterion,
       InputTensor,
       Batch

export FullyConnectedHiddenLayers,
       FullyConnectedOutputLayer,
       FullyConnectedHiddenAndOutputLayers

export cross_entropy_error,
       mean_squared_error

export zero_mean,
       unit_variance,
       make_batch,
       make_batches

export sigmoid,
       grad_sigmoid,
       grad_tanh,
       lecun_tanh,
       grad_lecun_tanh,
       relu,
       grad_relu,
       softmax,
       grad_squared_error

export rand_range

end
