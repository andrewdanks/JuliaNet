"""
    zero_mean(M::AbstractMatrix)
    zero_mean(M::AbstractMatrix, means::AbstractArray)

Center each feature (row) of `M` to have zero mean, or subtract precomputed `means`.
"""
zero_mean(M::AbstractMatrix{<:Real}) = M .- mean(M; dims = 2)
zero_mean(M::AbstractMatrix{<:Real}, means::AbstractArray) = M .- means

"""
    unit_variance(M::AbstractMatrix)
    unit_variance(M::AbstractMatrix, stds::AbstractArray)

Scale each feature (row) of `M` to have unit standard deviation, guarding against zero
variance by leaving constant features unscaled.
"""
function unit_variance(M::AbstractMatrix{<:Real})
    stds = std(M; dims = 2)
    return unit_variance(M, stds)
end

function unit_variance(M::AbstractMatrix{<:Real}, stds::AbstractArray)
    T = float(promote_type(eltype(M), eltype(stds)))
    s = T.(stds)
    s[s .== zero(T)] .= one(T)
    return T.(M) ./ s
end

"""
    standardize(M::AbstractMatrix) -> (M_std, means, stds)
    standardize(M::AbstractMatrix, means, stds) -> M_std

Center and scale each feature (row) of `M`. The 1-argument form returns the standardized
matrix along with `(means, stds)` so the same statistics can be applied to validation and
test sets without data leakage.
"""
function standardize(M::AbstractMatrix{<:Real})
    means = mean(M; dims = 2)
    stds = std(M; dims = 2)
    return standardize(M, means, stds), means, stds
end

function standardize(M::AbstractMatrix{<:Real}, means::AbstractArray, stds::AbstractArray)
    return unit_variance(zero_mean(M, means), stds)
end

"""
    one_hot(targets::AbstractVector, classes::AbstractVector; T=Float32)

Encode `targets` into a `(length(classes), length(targets))` one-hot matrix of element
type `T`.
"""
function one_hot(
    targets::AbstractVector,
    classes::AbstractVector;
    T::Type{<:AbstractFloat} = Float32,
)
    num_classes = length(classes)
    num_samples = length(targets)
    Y = zeros(T, num_classes, num_samples)
    for (j, lbl) in enumerate(targets)
        idx = findfirst(==(lbl), classes)
        if idx === nothing
            throw(ArgumentError("Target class $lbl not found in classes $classes"))
        end
        Y[idx, j] = one(T)
    end
    return Y
end

"""
    Batch(input, target, labels=nothing)

A mini-batch of `input` samples, `target` outputs, and optional ground-truth class `labels`.
The batch dimension is always the last dimension of `input` and `target`.
"""
struct Batch{X<:AbstractArray,Y<:AbstractArray,L<:Union{AbstractVector,Nothing}}
    input::X
    target::Y
    labels::L

    function Batch(
        input::X,
        target::Y,
        labels::L = nothing,
    ) where {X<:AbstractArray,Y<:AbstractArray,L<:Union{AbstractVector,Nothing}}
        n_in = size(input, ndims(input))
        n_tgt = size(target, ndims(target))
        if n_in != n_tgt
            throw(
                DimensionMismatch(
                    "Input batch size ($n_in) must match target batch size ($n_tgt)",
                ),
            )
        end
        if labels !== nothing && length(labels) != n_in
            throw(
                DimensionMismatch(
                    "Labels length ($(length(labels))) must match batch size ($n_in)",
                ),
            )
        end
        return new{X,Y,L}(input, target, labels)
    end
end

Base.length(b::Batch) = size(b.input, ndims(b.input))

function Base.show(io::IO, b::Batch)
    print(io, "Batch(n=", length(b), ", input=", size(b.input), ", target=", size(b.target), ")")
end

function _slice_last(A::AbstractArray{T,N}, idxs) where {T,N}
    return A[ntuple(_ -> Colon(), Val(N - 1))..., idxs]
end

function _view_last(A::AbstractArray{T,N}, idxs) where {T,N}
    return @view A[ntuple(_ -> Colon(), Val(N - 1))..., idxs]
end

"""
    make_batch(X, targets::AbstractVector; classes, T=float(eltype(X)))
    make_batch(X, Y::AbstractArray)
    make_batch(X)

Construct a single [`Batch`](@ref):
- With class `targets` and `classes`: one-hot encodes `targets` and stores class labels.
- With target array `Y`: regression / general supervised batch.
- With only `X`: unsupervised / autoencoder batch where `target == X`.
"""
function make_batch(
    X::AbstractArray{<:Real},
    targets::AbstractVector;
    classes::AbstractVector,
    T::Type{<:AbstractFloat} = float(eltype(X)),
)
    Xf = T.(X)
    Y = one_hot(targets, classes; T = T)
    return Batch(Xf, Y, collect(targets))
end

function make_batch(X::AbstractArray{<:Real}, Y::AbstractArray{<:Real})
    T = float(promote_type(eltype(X), eltype(Y)))
    return Batch(T.(X), T.(Y), nothing)
end

function make_batch(X::AbstractArray{<:Real})
    Xf = float.(X)
    return Batch(Xf, Xf, nothing)
end

"""
    make_batches(X, targets::AbstractVector; batch_size, classes, shuffle=false, rng=Random.default_rng(), T=float(eltype(X)))
    make_batches(X, Y::AbstractArray; batch_size, shuffle=false, rng=Random.default_rng())
    make_batches(X; batch_size, shuffle=false, rng=Random.default_rng())

Partition data along the last (batch) dimension into a `Vector` of [`Batch`](@ref)es of
size up to `batch_size`.
"""
function make_batches(
    X::AbstractArray{<:Real},
    targets::AbstractVector;
    batch_size::Integer,
    classes::AbstractVector,
    shuffle::Bool = false,
    rng::AbstractRNG = Random.default_rng(),
    T::Type{<:AbstractFloat} = float(eltype(X)),
)
    batch_size > 0 || throw(ArgumentError("batch_size must be positive, got $batch_size"))
    n = size(X, ndims(X))
    if length(targets) != n
        throw(
            DimensionMismatch(
                "Number of targets ($(length(targets))) must match batch dimension of X ($n)",
            ),
        )
    end
    Xf = T.(X)
    order = shuffle ? randperm(rng, n) : (1:n)
    bs = Int(batch_size)
    batches = [
        begin
            idxs = order[i:min(i + bs - 1, n)]
            sub_targets = collect(targets[idxs])
            Batch(_slice_last(Xf, idxs), one_hot(sub_targets, classes; T = T), sub_targets)
        end for i in 1:bs:n
    ]
    return batches
end

function make_batches(
    X::AbstractArray{<:Real},
    Y::AbstractArray{<:Real};
    batch_size::Integer,
    shuffle::Bool = false,
    rng::AbstractRNG = Random.default_rng(),
)
    batch_size > 0 || throw(ArgumentError("batch_size must be positive, got $batch_size"))
    n = size(X, ndims(X))
    if size(Y, ndims(Y)) != n
        throw(
            DimensionMismatch(
                "Target batch dimension ($(size(Y, ndims(Y)))) must match input batch dimension ($n)",
            ),
        )
    end
    T = float(promote_type(eltype(X), eltype(Y)))
    Xf = T.(X)
    Yf = T.(Y)
    order = shuffle ? randperm(rng, n) : (1:n)
    bs = Int(batch_size)
    return [
        begin
            idxs = order[i:min(i + bs - 1, n)]
            Batch(_slice_last(Xf, idxs), _slice_last(Yf, idxs), nothing)
        end for i in 1:bs:n
    ]
end

function make_batches(
    X::AbstractArray{<:Real};
    batch_size::Integer,
    shuffle::Bool = false,
    rng::AbstractRNG = Random.default_rng(),
)
    batch_size > 0 || throw(ArgumentError("batch_size must be positive, got $batch_size"))
    n = size(X, ndims(X))
    Xf = float.(X)
    order = shuffle ? randperm(rng, n) : (1:n)
    bs = Int(batch_size)
    return [
        begin
            idxs = order[i:min(i + bs - 1, n)]
            sub_x = _slice_last(Xf, idxs)
            Batch(sub_x, sub_x, nothing)
        end for i in 1:bs:n
    ]
end

function _chunk_batch(batch::Batch, num_chunks::Int)
    n = length(batch)
    k = min(max(1, num_chunks), n)
    base = div(n, k)
    rem = n % k
    chunks = Vector{Batch}(undef, k)
    start_idx = 1
    for i in 1:k
        len = base + (i <= rem ? 1 : 0)
        stop_idx = start_idx + len - 1
        r = start_idx:stop_idx
        lbls = batch.labels === nothing ? nothing : @view(batch.labels[r])
        chunks[i] = Batch(_view_last(batch.input, r), _view_last(batch.target, r), lbls)
        start_idx = stop_idx + 1
    end
    return chunks
end
