using JLD2
using JuliaNet
using MLDatasets
using Random

Random.seed!(34455)

# Load MNIST via MLDatasets (install with: Pkg.add("MLDatasets"))
train_data = MNIST(:train)
test_data = MNIST(:test)

X_all = Float32.(reshape(train_data.features, 28 * 28, :))
Y_all = train_data.targets

trainX_raw, trainY = X_all[:, 1:50000], Y_all[1:50000]
validX_raw, validY = X_all[:, 50001:end], Y_all[50001:end]
testX_raw = Float32.(reshape(test_data.features, 28 * 28, :))
testY = test_data.targets

# Fit normalization stats on training data only to avoid data leakage
trainX, means, stds = standardize(trainX_raw)
validX = standardize(validX_raw, means, stds)
testX = standardize(testX_raw, means, stds)

classes = 0:9

model = NeuralNetwork(
    Dense(28 * 28 => 1200, sigmoid; dropout = 0.5),
    Dense(1200 => 1200, sigmoid; dropout = 0.5),
    Dense(1200 => length(classes), softmax);
    classes = classes,
)

batches = make_batches(trainX, trainY; batch_size = 20, classes = classes, shuffle = true)
val_batch = make_batch(validX, validY; classes = classes)

history = fit!(
    model,
    batches;
    val_data = val_batch,
    loss = cross_entropy,
    optimizer = SGD(; lr = 0.1, momentum = 0.7, nesterov = true),
    epochs = 20,
    save_path = "mlp_mnist.jld2",
)

predictions = predict(model, testX)
println("Test error:    ", classification_error(predictions, testY))
println("Test accuracy: ", accuracy(predictions, testY))
