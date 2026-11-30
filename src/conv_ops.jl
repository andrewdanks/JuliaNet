# Pure-Julia discrete convolution primitives and WHCN 4D kernels.

"""
    conv2_valid(A::AbstractMatrix, K::AbstractMatrix)

Compute the 2D valid discrete mathematical convolution of `A` with kernel `K`.
"""
function conv2_valid(A::AbstractMatrix{<:Real}, K::AbstractMatrix{<:Real})
    a1, a2 = size(A)
    k1, k2 = size(K)
    if a1 < k1 || a2 < k2
        throw(
            ArgumentError(
                "Input size $(size(A)) must be >= kernel size $(size(K)) for valid convolution",
            ),
        )
    end
    T = float(promote_type(eltype(A), eltype(K)))
    o1 = a1 - k1 + 1
    o2 = a2 - k2 + 1
    out = zeros(T, o1, o2)
    @inbounds for j in 1:o2
        for kj in 1:k2
            aj = j + k2 - kj
            for ki in 1:k1
                kval = T(K[ki, kj])
                offset = k1 - ki
                @simd for i in 1:o1
                    out[i, j] += T(A[i + offset, aj]) * kval
                end
            end
        end
    end
    return out
end

"""
    conv2_full(A::AbstractMatrix, K::AbstractMatrix)

Compute the 2D full discrete mathematical convolution of `A` with kernel `K`.
"""
function conv2_full(A::AbstractMatrix{<:Real}, K::AbstractMatrix{<:Real})
    a1, a2 = size(A)
    k1, k2 = size(K)
    T = float(promote_type(eltype(A), eltype(K)))
    out = zeros(T, a1 + k1 - 1, a2 + k2 - 1)
    @inbounds for kj in 1:k2
        for j in 1:a2
            oj = j + kj - 1
            for ki in 1:k1
                kval = T(K[ki, kj])
                offset = ki - 1
                @simd for i in 1:a1
                    out[i + offset, oj] += T(A[i, j]) * kval
                end
            end
        end
    end
    return out
end

# 4D WHCN forward convolution:
#   X: (H, W, C_in, N)
#   W: (kH, kW, C_in, C_out)
#   b: (C_out,)
#   Z: (H - kH + 1, W - kW + 1, C_out, N)
function conv_forward(
    X::AbstractArray{<:Real,4},
    W::AbstractArray{<:Real,4},
    b::AbstractVector{<:Real},
)
    H, W_in, C_in, N = size(X)
    kH, kW, W_cin, C_out = size(W)
    if C_in != W_cin
        throw(
            DimensionMismatch(
                "Input channels ($C_in) must match convolution input channels ($W_cin)",
            ),
        )
    end
    if length(b) != C_out
        throw(
            DimensionMismatch(
                "Bias length ($(length(b))) must match output channels ($C_out)",
            ),
        )
    end
    if H < kH || W_in < kW
        throw(
            ArgumentError(
                "Input spatial size ($H, $W_in) must be >= kernel size ($kH, $kW)",
            ),
        )
    end

    T = float(promote_type(eltype(X), eltype(W), eltype(b)))
    H_out = H - kH + 1
    W_out = W_in - kW + 1
    Z = Array{T,4}(undef, H_out, W_out, C_out, N)

    @inbounds for n in 1:N, c_out in 1:C_out
        bval = T(b[c_out])
        for j in 1:W_out, i in 1:H_out
            Z[i, j, c_out, n] = bval
        end
        for c_in in 1:C_in, kj in 1:kW
            offset_j = kW - kj
            for ki in 1:kH
                offset_i = kH - ki
                wval = T(W[ki, kj, c_in, c_out])
                for j in 1:W_out
                    xj = j + offset_j
                    @simd for i in 1:H_out
                        Z[i, j, c_out, n] += T(X[i + offset_i, xj, c_in, n]) * wval
                    end
                end
            end
        end
    end

    return Z
end

# 4D WHCN backward convolution (exact adjoint of conv_forward):
#   dZ: (H_out, W_out, C_out, N)
#   X:  (H, W, C_in, N)
#   W:  (kH, kW, C_in, C_out)
# Returns (dX, dW, db).
function conv_backward(
    dZ::AbstractArray{<:Real,4},
    X::AbstractArray{<:Real,4},
    W::AbstractArray{<:Real,4},
)
    H, W_in, C_in, N = size(X)
    kH, kW, _, C_out = size(W)
    H_out, W_out, _, _ = size(dZ)

    T = float(promote_type(eltype(dZ), eltype(X), eltype(W)))
    dX = zeros(T, H, W_in, C_in, N)
    dW = zeros(T, kH, kW, C_in, C_out)
    db = zeros(T, C_out)

    @inbounds for n in 1:N, c_out in 1:C_out
        bsum = zero(T)
        for j in 1:W_out
            @simd for i in 1:H_out
                bsum += T(dZ[i, j, c_out, n])
            end
        end
        db[c_out] += bsum

        for c_in in 1:C_in, kj in 1:kW
            offset_j = kW - kj
            for ki in 1:kH
                offset_i = kH - ki
                wval = T(W[ki, kj, c_in, c_out])
                dw_acc = zero(T)
                for j in 1:W_out
                    xj = j + offset_j
                    @simd for i in 1:H_out
                        dz = T(dZ[i, j, c_out, n])
                        dw_acc += dz * T(X[i + offset_i, xj, c_in, n])
                        dX[i + offset_i, xj, c_in, n] += dz * wval
                    end
                end
                dW[ki, kj, c_in, c_out] += dw_acc
            end
        end
    end

    return dX, dW, db
end
