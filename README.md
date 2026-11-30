# JuliaNet.jl

A lightweight, pure-Julia deep neural network framework with zero external runtime
dependencies.

## Features

- **Layers**: `Dense`, `Conv` (2D valid convolution), `MaxPool`, `Flatten`
- **Column-major `WHCN` tensors**: plain Julia `AbstractArray`s (`(features, batch)` for MLPs, `(height, width, channels, batch)` for CNNs)
- **Type-stable & precision-generic**: `Float32` by default, with full `Float64` support (`T = Float64`, `f32`, `f64`)
- **Models & builders**: callable `NeuralNetwork`, `dense_network`, `autoencoder`, `stacked_autoencoder`
- **Optimizers**: `SGD` (classical & Nesterov momentum [3], L2 weight decay) and `Adam`
- **Regularization**: inverted dropout [2], denoising input corruption, custom connection masks
- **Extensible**: custom scalar activations via `JuliaNet.activation_derivative` and custom losses via `JuliaNet.loss_gradient`
- **Training**: mini-batch / full-batch / online learning, multithreaded mini-batch parallelism, validation monitoring, early stopping (`stop_when`), epoch callbacks (`on_epoch`)
- **Checkpointing**: optional `JLD2` package extension (`save_model` / `load_model`)
- **Initialization & preprocessing**: Glorot [1] & He initializers, `zero_mean`, `unit_variance`, `standardize`, `one_hot`

## Quick Start

```julia
using JuliaNet

model = NeuralNetwork(
    Dense(784 => 256, relu; dropout = 0.2),
    Dense(256 => 10, softmax);
    classes = 0:9,
)

batches = make_batches(trainX, trainY; batch_size = 32, classes = 0:9, shuffle = true)
val     = make_batch(validX, validY; classes = 0:9)

history = fit!(
    model,
    batches;
    val_data  = val,
    loss      = cross_entropy,
    optimizer = Adam(; lr = 1e-3),
    epochs    = 10,
)

preds = predict(model, testX)
println("Test accuracy: ", accuracy(preds, testY))
```

See [examples/mlp_mnist.jl](examples/mlp_mnist.jl) and [examples/cnn_mnist.jl](examples/cnn_mnist.jl) for full examples.

## Requirements

- Julia 1.10 or above
- `JLD2` (optional package extension for `save_model` / `load_model`)
- `MLDatasets` (optional, for MNIST examples)

## Running Tests

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

## References

1. Glorot, X. and Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. *AISTATS*.
2. Hinton, G. E., Srivastava, N., Krizhevsky, A., Sutskever, I., and Salakhutdinov, R. (2012). Improving neural networks by preventing co-adaptation of feature detectors. *arXiv:1207.0580*.
3. Sutskever, I., Martens, J., Dahl, G. E., and Hinton, G. E. (2013). On the importance of initialization and momentum in deep learning. *ICML*.
4. Kingma, D. P. and Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*.
