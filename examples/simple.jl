using JuliaNet
using MLDatasets
using Random
using Statistics

Random.seed!(34455)

# Load MNIST via MLDatasets (install with: Pkg.add("MLDatasets"))
train_data = MNIST(:train)
test_data = MNIST(:test)

X = Float64.(reshape(train_data.features, 28 * 28, :))
Y = train_data.targets
trainX, trainY = X[:, 1:50000], Y[1:50000]
validX, validY = X[:, 50001:end], Y[50001:end]
testX = Float64.(reshape(test_data.features, 28 * 28, :))
testY = test_data.targets

# Fit normalization stats on training data only to avoid data leakage
train_means = mean(trainX; dims=2)
train_stds = std(trainX; dims=2)
trainX = unit_variance(zero_mean(trainX, train_means), train_stds)
validX = unit_variance(zero_mean(validX, train_means), train_stds)
testX = unit_variance(zero_mean(testX, train_means), train_stds)

classes = collect(0:9)
num_features = 28 * 28
num_classes = length(classes)

hidden_layers, output_layer = FullyConnectedHiddenAndOutputLayers(
    num_features, [1200, 1200], num_classes, :sigmoid, :softmax
)
hidden_layers[1].dropout_coefficient = 0.5
hidden_layers[2].dropout_coefficient = 0.5

nn = NeuralNetwork(vcat(hidden_layers, output_layer), classes)
batches = make_batches(trainX, 20, classes, trainY)
validation_batch = make_batch(validX, classes, validY)

params = HyperParams(epochs=100, learning_rate=0.1, momentum=0.7)
fit!(
    nn,
    params,
    batches,
    validation_batch,
    FitConfig(save_file="simple.jld2");
    loss_fn=cross_entropy_error
)

predictions = predict(nn, testX)
println("test error: ", test_error(predictions, testY))
println("test accuracy: ", accuracy(predictions, testY))
