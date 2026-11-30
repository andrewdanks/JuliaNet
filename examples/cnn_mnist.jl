using JuliaNet
using MLDatasets
using Random

Random.seed!(34455)

# Load MNIST via MLDatasets (install with: Pkg.add("MLDatasets"))
train_data = MNIST(:train)
test_data = MNIST(:test)

X_flat = Float32.(reshape(train_data.features, 28 * 28, :))
Y_all = train_data.targets

trainX_flat, trainY = X_flat[:, 1:50000], Y_all[1:50000]
validX_flat, validY = X_flat[:, 50001:end], Y_all[50001:end]
testX_flat = Float32.(reshape(test_data.features, 28 * 28, :))
testY = test_data.targets

# Fit normalization stats on training data only to avoid data leakage
trainX_std, means, stds = standardize(trainX_flat)
validX_std = standardize(validX_flat, means, stds)
testX_std = standardize(testX_flat, means, stds)

# Reshape into Julia column-major WHCN layout: (height, width, channels, batch)
trainX = reshape(trainX_std, 28, 28, 1, :)
validX = reshape(validX_std, 28, 28, 1, :)
testX = reshape(testX_std, 28, 28, 1, :)

classes = 0:9

# 28x28 -> Conv(5x5) -> 24x24 -> MaxPool(2x2) -> 12x12x4 -> Flatten -> 576
model = NeuralNetwork(
    Conv((5, 5), 1 => 4, sigmoid),
    MaxPool((2, 2)),
    Flatten(),
    Dense(12 * 12 * 4 => 120, sigmoid; dropout = 0.5),
    Dense(120 => 84, sigmoid; dropout = 0.5),
    Dense(84 => length(classes), softmax);
    classes = classes,
)

batches = make_batches(trainX, trainY; batch_size = 100, classes = classes, shuffle = true)
val_batch = make_batch(validX, validY; classes = classes)

history = fit!(
    model,
    batches;
    val_data = val_batch,
    loss = cross_entropy,
    optimizer = SGD(; lr = 0.1, momentum = 0.4),
    epochs = 10,
    parallel = false,
)

predictions = predict(model, testX)
println("Test error:    ", classification_error(predictions, testY))
println("Test accuracy: ", accuracy(predictions, testY))
