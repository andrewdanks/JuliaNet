```@meta
CurrentModule = JuliaNet
```

# JuliaNet.jl

A lightweight, pure-Julia deep neural network framework with zero external runtime
dependencies (optional `JLD2` package extension for checkpointing).

## Quick Start

```julia
using JuliaNet

# Build a multi-layer perceptron
model = NeuralNetwork(
    Dense(784 => 256, relu; dropout = 0.2),
    Dense(256 => 10, softmax);
    classes = 0:9,
)

# Run inference directly on plain arrays
probs = model(X_test)
preds = predict(model, X_test)
acc   = accuracy(preds, y_test)

# Train with mini-batches
batches = make_batches(X_train, y_train; batch_size = 32, classes = 0:9, shuffle = true)
val     = make_batch(X_val, y_val; classes = 0:9)

history = fit!(
    model, batches;
    val_data  = val,
    loss      = cross_entropy,
    optimizer = Adam(; lr = 1e-3),
    epochs    = 10,
)
```

## Tensor Layout Convention

`JuliaNet` follows Julia's column-major ecosystem convention (`Flux`, `NNlib`, `MLDatasets`):
- **Tabular / MLP inputs**: `(features, batch)`
- **Image / CNN inputs (`WHCN`)**: `(height, width, channels, batch)`
- **Targets**: `(outputs, batch)`
- **Default precision**: `Float32` (pass `T = Float64` to constructors or call `f64(model)` for `Float64`).

## Custom Activations & Losses

Extend [`activation_derivative`](@ref) or [`loss_gradient`](@ref) via multiple dispatch:

```julia
swish(x) = x * sigmoid(x)
function JuliaNet.activation_derivative(::typeof(swish), x::Real)
    s = sigmoid(x)
    return s + x * s * (1 - s)
end

layer = Dense(64 => 32, swish)
```

## Checkpointing with JLD2

```julia
using JLD2

save_model("checkpoint.jld2", model; history)
restored = load_model("checkpoint.jld2")
```
