"""
    NeuralNetwork(layers::AbstractLayer...; classes=nothing)
    NeuralNetwork(layers::Tuple; classes=nothing)
    NeuralNetwork(layers::AbstractVector{<:AbstractLayer}; classes=nothing)

Sequential feed-forward neural network storing layers as a type-stable `Tuple`.

A `NeuralNetwork` is directly callable as `nn(x)` to run inference. Pass `classes` (e.g.,
`0:9` or `["cat", "dog"]`) for classification tasks using [`predict`](@ref).
"""
struct NeuralNetwork{L<:Tuple{Vararg{AbstractLayer}},C<:Union{AbstractVector,Nothing}}
    layers::L
    classes::C
end

function NeuralNetwork(
    layers::Tuple{Vararg{AbstractLayer}};
    classes::Union{AbstractVector,Nothing} = nothing,
)
    c = classes === nothing ? nothing : collect(classes)
    return NeuralNetwork{typeof(layers),typeof(c)}(layers, c)
end

function NeuralNetwork(
    layers::AbstractLayer...;
    classes::Union{AbstractVector,Nothing} = nothing,
)
    return NeuralNetwork(layers; classes = classes)
end

function NeuralNetwork(
    layers::AbstractVector{<:AbstractLayer};
    classes::Union{AbstractVector,Nothing} = nothing,
)
    return NeuralNetwork(Tuple(layers); classes = classes)
end

# Type-stable recursive forward & backward passes over the layer tuple
_apply_chain(::Tuple{}, x) = x
_apply_chain(layers::Tuple, x) = _apply_chain(Base.tail(layers), first(layers)(x))

(nn::NeuralNetwork)(x::AbstractArray) = _apply_chain(nn.layers, x)

_forward_train_chain(::Tuple{}, x, ::AbstractRNG) = x, ()

function _forward_train_chain(layers::Tuple, x, rng::AbstractRNG)
    y, cache = forward_train(first(layers), x, rng)
    out, rest_caches = _forward_train_chain(Base.tail(layers), y, rng)
    return out, (cache, rest_caches...)
end

function _backward_chain(
    ::Tuple{},
    dy,
    ::Tuple{};
    pre_activation_grad::Bool = false,
)
    return dy, ()
end

function _backward_chain(
    layers::Tuple{AbstractLayer},
    dy,
    caches::Tuple{Any};
    pre_activation_grad::Bool = false,
)
    dx, g = backward(
        first(layers),
        dy,
        first(caches);
        pre_activation_grad = pre_activation_grad,
    )
    return dx, (g,)
end

function _backward_chain(
    layers::Tuple,
    dy,
    caches::Tuple;
    pre_activation_grad::Bool = false,
)
    dy_mid, rest_grads = _backward_chain(
        Base.tail(layers),
        dy,
        Base.tail(caches);
        pre_activation_grad = pre_activation_grad,
    )
    dx, g = backward(first(layers), dy_mid, first(caches))
    return dx, (g, rest_grads...)
end

Base.length(nn::NeuralNetwork) = length(nn.layers)
Base.getindex(nn::NeuralNetwork, i) = nn.layers[i]
Base.iterate(nn::NeuralNetwork, args...) = iterate(nn.layers, args...)

"""
    num_parameters(nn::NeuralNetwork)

Return the total number of trainable scalar parameters in `nn`.
"""
num_parameters(nn::NeuralNetwork) = isempty(nn.layers) ? 0 : sum(num_parameters, nn.layers)

"""
    f32(x)

Convert a `NeuralNetwork`, `AbstractLayer`, or `AbstractArray` to `Float32` precision.
"""
f32(x::AbstractArray{<:Real}) = Float32.(x)
f32(l::AbstractLayer) = convert_eltype(Float32, l)

function f32(nn::NeuralNetwork)
    return NeuralNetwork(
        map(l -> convert_eltype(Float32, l), nn.layers);
        classes = nn.classes,
    )
end

"""
    f64(x)

Convert a `NeuralNetwork`, `AbstractLayer`, or `AbstractArray` to `Float64` precision.
"""
f64(x::AbstractArray{<:Real}) = Float64.(x)
f64(l::AbstractLayer) = convert_eltype(Float64, l)

function f64(nn::NeuralNetwork)
    return NeuralNetwork(
        map(l -> convert_eltype(Float64, l), nn.layers);
        classes = nn.classes,
    )
end

function Base.show(io::IO, nn::NeuralNetwork)
    print(io, "NeuralNetwork(", length(nn), " layers, ", num_parameters(nn), " params)")
end

function Base.show(io::IO, ::MIME"text/plain", nn::NeuralNetwork)
    println(io, "NeuralNetwork(")
    for (i, layer) in enumerate(nn.layers)
        println(io, "  ", layer, i < length(nn.layers) ? "," : "")
    end
    if nn.classes !== nothing
        println(io, "; classes = ", nn.classes)
    end
    print(io, ")  # ", num_parameters(nn), " trainable parameters")
end

"""
    dense_network(dims, activation=relu; output_activation=softmax, classes=nothing, dropout=0, T=Float32, init=glorot_uniform, rng=Random.default_rng())

Construct a fully connected [`NeuralNetwork`](@ref) from a sequence of layer widths `dims`
(e.g., `[784, 256, 128, 10]`).

`dropout` is applied only to hidden layers (not the output layer).
"""
function dense_network(
    dims::AbstractVector{<:Integer},
    activation = relu;
    output_activation = softmax,
    classes::Union{AbstractVector,Nothing} = nothing,
    dropout::Real = 0,
    T::Type{<:AbstractFloat} = Float32,
    init = glorot_uniform,
    rng::AbstractRNG = Random.default_rng(),
)
    if length(dims) < 2
        throw(ArgumentError("dims must contain at least input and output sizes, got $dims"))
    end
    n_layers = length(dims) - 1
    layers = Vector{AbstractLayer}(undef, n_layers)
    for i in 1:n_layers
        is_output = (i == n_layers)
        act = is_output ? output_activation : activation
        drop = is_output ? zero(T) : T(dropout)
        layers[i] = Dense(
            Int(dims[i]) => Int(dims[i + 1]),
            act;
            T = T,
            init = init,
            dropout = drop,
            rng = rng,
        )
    end
    return NeuralNetwork(Tuple(layers); classes = classes)
end

"""
    autoencoder(input_size, hidden_size, activation=sigmoid; corruption=0, T=Float32, init=glorot_uniform, rng=Random.default_rng())

Construct a single-hidden-layer (optionally denoising) autoencoder `NeuralNetwork`.
"""
function autoencoder(
    input_size::Integer,
    hidden_size::Integer,
    activation = sigmoid;
    corruption::Real = 0,
    T::Type{<:AbstractFloat} = Float32,
    init = glorot_uniform,
    rng::AbstractRNG = Random.default_rng(),
)
    return stacked_autoencoder(
        input_size,
        [Int(hidden_size)],
        activation;
        corruption = [corruption],
        T = T,
        init = init,
        rng = rng,
    )
end

"""
    stacked_autoencoder(input_size, hidden_sizes, activation=sigmoid; corruption=zeros(length(hidden_sizes)), T=Float32, init=glorot_uniform, rng=Random.default_rng())

Construct a symmetric stacked (optionally denoising) autoencoder `NeuralNetwork` with
encoder widths `input_size -> hidden_sizes[1] -> ... -> hidden_sizes[end]` and mirror
decoder widths back to `input_size`.
"""
function stacked_autoencoder(
    input_size::Integer,
    hidden_sizes::AbstractVector{<:Integer},
    activation = sigmoid;
    corruption::Union{Real,AbstractVector{<:Real}} = zeros(Float32, length(hidden_sizes)),
    T::Type{<:AbstractFloat} = Float32,
    init = glorot_uniform,
    rng::AbstractRNG = Random.default_rng(),
)
    if isempty(hidden_sizes)
        throw(ArgumentError("hidden_sizes must not be empty"))
    end
    corr_vec = corruption isa Real ? fill(T(corruption), length(hidden_sizes)) : T.(corruption)
    if length(corr_vec) != length(hidden_sizes)
        throw(
            DimensionMismatch(
                "corruption length ($(length(corr_vec))) must match hidden_sizes length ($(length(hidden_sizes)))",
            ),
        )
    end

    layers = AbstractLayer[]
    prev = Int(input_size)
    for (i, h) in enumerate(hidden_sizes)
        push!(
            layers,
            Dense(
                prev => Int(h),
                activation;
                T = T,
                init = init,
                corruption = corr_vec[i],
                rng = rng,
            ),
        )
        prev = Int(h)
    end

    decoder_sizes = vcat(reverse(Int.(hidden_sizes[1:(end - 1)])), [Int(input_size)])
    for h in decoder_sizes
        push!(layers, Dense(prev => h, activation; T = T, init = init, rng = rng))
        prev = h
    end

    return NeuralNetwork(Tuple(layers))
end
