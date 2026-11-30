"""
    MaxPool(window::NTuple{2,Integer}; stride=window)
    MaxPool(k::Integer; stride=k)

2D max-pooling layer operating on column-major `WHCN` tensors of shape
`(height, width, channels, batch)`.
"""
struct MaxPool <: AbstractLayer
    window::NTuple{2,Int}
    stride::NTuple{2,Int}

    function MaxPool(
        window::NTuple{2,Integer};
        stride::NTuple{2,Integer} = window,
    )
        w = (Int(window[1]), Int(window[2]))
        s = (Int(stride[1]), Int(stride[2]))
        if w[1] <= 0 || w[2] <= 0
            throw(ArgumentError("Pool window must be positive, got $w"))
        end
        if s[1] <= 0 || s[2] <= 0
            throw(ArgumentError("Pool stride must be positive, got $s"))
        end
        return new(w, s)
    end
end

MaxPool(k::Integer; stride::Integer = k) = MaxPool((k, k); stride = (stride, stride))

function _maxpool_forward(
    x::AbstractArray{<:Real,4},
    window::NTuple{2,Int},
    stride::NTuple{2,Int},
)
    H, W, C, N = size(x)
    kH, kW = window
    sH, sW = stride
    if H < kH || W < kW
        throw(
            ArgumentError(
                "Input spatial size ($H, $W) must be >= pool window ($kH, $kW)",
            ),
        )
    end
    H_out = div(H - kH, sH) + 1
    W_out = div(W - kW, sW) + 1

    T = float(eltype(x))
    out = Array{T,4}(undef, H_out, W_out, C, N)
    max_r = Array{Int,4}(undef, H_out, W_out, C, N)
    max_c = Array{Int,4}(undef, H_out, W_out, C, N)

    @inbounds for n in 1:N, c in 1:C, q in 1:W_out
        c_start = (q - 1) * sW + 1
        c_end = c_start + kW - 1
        for p in 1:H_out
            r_start = (p - 1) * sH + 1
            r_end = r_start + kH - 1
            best_val = T(x[r_start, c_start, c, n])
            best_r = r_start
            best_c = c_start
            for col in c_start:c_end, row in r_start:r_end
                v = T(x[row, col, c, n])
                if v > best_val
                    best_val = v
                    best_r = row
                    best_c = col
                end
            end
            out[p, q, c, n] = best_val
            max_r[p, q, c, n] = best_r
            max_c[p, q, c, n] = best_c
        end
    end

    return out, max_r, max_c
end

function (l::MaxPool)(x::AbstractArray{<:Real,4})
    out, _, _ = _maxpool_forward(x, l.window, l.stride)
    return out
end

function forward_train(l::MaxPool, x::AbstractArray{<:Real,4}, ::AbstractRNG)
    out, max_r, max_c = _maxpool_forward(x, l.window, l.stride)
    return out, (input_size = size(x), max_r = max_r, max_c = max_c)
end

function backward(
    ::MaxPool,
    dy::AbstractArray{<:Real,4},
    cache;
    pre_activation_grad::Bool = false,
)
    T = float(eltype(dy))
    dx = zeros(T, cache.input_size)
    H_out, W_out, C, N = size(dy)
    max_r = cache.max_r
    max_c = cache.max_c
    @inbounds for n in 1:N, c in 1:C, q in 1:W_out, p in 1:H_out
        dx[max_r[p, q, c, n], max_c[p, q, c, n], c, n] += T(dy[p, q, c, n])
    end
    return dx, nothing
end

function Base.show(io::IO, l::MaxPool)
    print(io, "MaxPool(", l.window)
    if l.stride != l.window
        print(io, "; stride=", l.stride)
    end
    print(io, ")")
end
