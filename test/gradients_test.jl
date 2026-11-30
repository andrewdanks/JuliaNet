# Custom activation and custom loss used to verify extensibility
_test_swish(x::Real) = x * sigmoid(x)
function JuliaNet.activation_derivative(::typeof(_test_swish), x::Real)
    s = sigmoid(x)
    return s + x * s * (one(s) - s)
end

function _test_quad_loss(y_hat::AbstractArray, y::AbstractArray)
    n = size(y, ndims(y))
    return sum((y_hat .- y) .^ 4) / (4.0 * n)
end

function JuliaNet.loss_gradient(::typeof(_test_quad_loss), y_hat::AbstractArray, y::AbstractArray)
    n = size(y, ndims(y))
    return ((y_hat .- y) .^ 3) ./ n
end

const _GRAD_EPS = 1e-6
const _GRAD_TOL = 1e-5

function _verify_gradients(
    nn::NeuralNetwork,
    batch::Batch,
    loss;
    stochastic::Bool = false,
    seed::Int = 999,
)
    rng = MersenneTwister(seed)
    _, _, grads = JuliaNet.compute_gradients(nn, batch, loss, rng)

    function eval_loss()
        if stochastic
            out, _ = JuliaNet._forward_train_chain(nn.layers, batch.input, MersenneTwister(seed))
            return Float64(loss(out, batch.target))
        else
            return Float64(loss(nn(batch.input), batch.target))
        end
    end

    max_err = 0.0
    num_bad = 0

    for (layer, g) in zip(nn.layers, grads)
        g === nothing && continue

        for i in eachindex(layer.weights)
            orig = layer.weights[i]
            layer.weights[i] = orig + _GRAD_EPS
            l1 = eval_loss()
            layer.weights[i] = orig - _GRAD_EPS
            l2 = eval_loss()
            layer.weights[i] = orig

            num_g = (l1 - l2) / (2.0 * _GRAD_EPS)
            err = abs(num_g - g.weights[i])
            max_err = max(max_err, err)
            err > _GRAD_TOL && (num_bad += 1)
        end

        for i in eachindex(layer.biases)
            orig = layer.biases[i]
            layer.biases[i] = orig + _GRAD_EPS
            l1 = eval_loss()
            layer.biases[i] = orig - _GRAD_EPS
            l2 = eval_loss()
            layer.biases[i] = orig

            num_g = (l1 - l2) / (2.0 * _GRAD_EPS)
            err = abs(num_g - g.biases[i])
            max_err = max(max_err, err)
            err > _GRAD_TOL && (num_bad += 1)
        end
    end

    if num_bad > 0
        @warn "Gradient check failed" num_bad max_err
        return false
    end
    return true
end

@testset "Numerical Gradient Checks" begin
    rng = MersenneTwister(12345)
    X = rand(rng, Float64, 16, 5)
    Y = [0, 1, 2, 0, 1]
    classes = [0, 1, 2]
    batch = make_batch(X, Y; classes = classes)

    @testset "MLP + Softmax + Cross Entropy (all activations + custom)" begin
        for act in (sigmoid, tanh, lecun_tanh, identity, relu, leaky_relu, _test_swish)
            nn = dense_network([16, 8, 6, 3], act; output_activation = softmax, T = Float64, rng = rng)
            for l in nn
                l.biases .= randn(rng, length(l.biases)) .* 0.1
            end
            @test _verify_gradients(nn, batch, cross_entropy)
        end
    end

    @testset "MLP + Softmax + MSE & Custom Loss" begin
        nn = dense_network([16, 8, 3], tanh; output_activation = softmax, T = Float64, rng = rng)
        @test _verify_gradients(nn, batch, mse_loss)
        @test _verify_gradients(nn, batch, _test_quad_loss)
    end

    @testset "Autoencoder & Stacked Denoising Autoencoder" begin
        ae_batch = make_batch(X)
        ae = autoencoder(16, 6, sigmoid; T = Float64, rng = rng)
        @test _verify_gradients(ae, ae_batch, mse_loss)

        sae = stacked_autoencoder(16, [10, 5], tanh; corruption = [0.25, 0.2], T = Float64, rng = rng)
        @test _verify_gradients(sae, ae_batch, mse_loss; stochastic = true, seed = 42)
    end

    @testset "CNN: Conv -> MaxPool -> Flatten -> Dense (WHCN)" begin
        X_img = rand(rng, Float64, 8, 8, 2, 4)
        Y_img = [0, 1, 2, 1]
        img_batch = make_batch(X_img, Y_img; classes = classes)

        conv1 = Conv((3, 3), 2 => 3, sigmoid; T = Float64, rng = rng)
        conv1.biases .= randn(rng, 3) .* 0.1
        nn = NeuralNetwork(
            conv1,
            MaxPool((2, 2)),
            Flatten(),
            Dense(3 * 3 * 3 => 5, tanh; T = Float64, rng = rng),
            Dense(5 => 3, softmax; T = Float64, rng = rng);
            classes = classes,
        )
        @test _verify_gradients(nn, img_batch, cross_entropy)
    end

    @testset "CNN: Stacked Conv -> Conv -> Non-square / Overlapping MaxPool -> Dense" begin
        # 7x9 -> Conv(3,2) -> 5x8 -> Conv(2,3) -> 4x6 -> MaxPool((2,2); stride=(1,2)) -> 3x3x3 -> 27
        X_rect = rand(rng, Float64, 7, 9, 1, 3)
        Y_rect = [0, 1, 2]
        rect_batch = make_batch(X_rect, Y_rect; classes = classes)

        c1 = Conv((3, 2), 1 => 2, lecun_tanh; T = Float64, rng = rng)
        c1.biases .= randn(rng, 2) .* 0.1
        c2 = Conv((2, 3), 2 => 3, sigmoid; T = Float64, rng = rng)
        c2.biases .= randn(rng, 3) .* 0.1
        nn = NeuralNetwork(
            c1,
            c2,
            MaxPool((2, 2); stride = (1, 2)),
            Flatten(),
            Dense(3 * 3 * 3 => 3, softmax; T = Float64, rng = rng);
            classes = classes,
        )
        @test _verify_gradients(nn, rect_batch, cross_entropy)
    end

    @testset "Dropout Gradient Check (MLP + CNN)" begin
        nn_mlp = dense_network(
            [16, 10, 8, 3],
            sigmoid;
            output_activation = softmax,
            dropout = 0.35,
            T = Float64,
            rng = rng,
        )
        @test _verify_gradients(nn_mlp, batch, cross_entropy; stochastic = true, seed = 777)

        X_img = rand(rng, Float64, 6, 6, 1, 4)
        Y_img = [0, 1, 2, 0]
        cnn_batch = make_batch(X_img, Y_img; classes = classes)
        nn_cnn = NeuralNetwork(
            Conv((3, 3), 1 => 2, sigmoid; dropout = 0.3, T = Float64, rng = rng),
            MaxPool((2, 2)),
            Flatten(),
            Dense(2 * 2 * 2 => 3, softmax; T = Float64, rng = rng);
            classes = classes,
        )
        @test _verify_gradients(nn_cnn, cnn_batch, cross_entropy; stochastic = true, seed = 888)
    end
end
