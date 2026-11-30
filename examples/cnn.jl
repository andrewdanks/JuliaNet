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

input_maps = 1
input_map_size = (28, 28)
classes = collect(0:9)
num_classes = length(classes)

conv_layer = ConvolutionalLayer(
    input_maps, input_map_size,
    (5, 5), 4,
    :sigmoid
)

pooling_layer = PoolingLayer(
    conv_layer.num_maps,
    conv_layer.feature_map_size,
    (2, 2)
)

cnn_layers = NeuralLayer[conv_layer, pooling_layer]

hidden_layers, output_layer = FullyConnectedHiddenAndOutputLayers(
    size(cnn_layers[end]), [120, 84], num_classes, :sigmoid, :softmax
)
hidden_layers[1].dropout_coefficient = 0.5
hidden_layers[2].dropout_coefficient = 0.5

nn = NeuralNetwork(vcat(cnn_layers, hidden_layers, output_layer), classes)
batches = make_batches(trainX, 100, classes, trainY, input_map_size)
validation_batch = make_batch(validX, classes, validY, input_map_size)

params = HyperParams(epochs=10, learning_rate=0.1, momentum=0.4)

fit!(
    nn,
    params,
    batches,
    validation_batch,
    FitConfig(parallelize=false);
    loss_fn=cross_entropy_error
)

predictions = predict(nn, InputTensor(testX, input_map_size))
println("test error: ", test_error(predictions, testY))
println("test accuracy: ", accuracy(predictions, testY))
