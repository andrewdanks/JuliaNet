# Pure-Julia 2D and 3D discrete convolution (valid and full modes),
# matching scipy.signal.convolve semantics (true mathematical convolution).

function conv2_valid(A::AbstractMatrix{T_FLOAT}, K::AbstractMatrix{T_FLOAT})
    a1, a2 = size(A)
    k1, k2 = size(K)
    @assert a1 >= k1 && a2 >= k2 "Input size $(size(A)) must be >= kernel size $(size(K)) for valid convolution"
    o1 = a1 - k1 + 1
    o2 = a2 - k2 + 1
    out = zeros(T_FLOAT, o1, o2)
    @inbounds for j in 1:o2
        for kj in 1:k2
            aj = j + k2 - kj
            for ki in 1:k1
                kval = K[ki, kj]
                offset = k1 - ki
                @simd for i in 1:o1
                    out[i, j] += A[i + offset, aj] * kval
                end
            end
        end
    end
    out
end


function conv2_full(A::AbstractMatrix{T_FLOAT}, K::AbstractMatrix{T_FLOAT})
    a1, a2 = size(A)
    k1, k2 = size(K)
    out = zeros(T_FLOAT, a1 + k1 - 1, a2 + k2 - 1)
    @inbounds for kj in 1:k2
        for j in 1:a2
            oj = j + kj - 1
            for ki in 1:k1
                kval = K[ki, kj]
                offset = ki - 1
                @simd for i in 1:a1
                    out[i + offset, oj] += A[i, j] * kval
                end
            end
        end
    end
    out
end


function convn_valid(A::AbstractArray{T_FLOAT, 3}, K::AbstractArray{T_FLOAT, 3})
    a1, a2, a3 = size(A)
    k1, k2, k3 = size(K)
    @assert a1 >= k1 && a2 >= k2 && a3 >= k3 "Input size $(size(A)) must be >= kernel size $(size(K)) for valid convolution"
    o1 = a1 - k1 + 1
    o2 = a2 - k2 + 1
    o3 = a3 - k3 + 1
    out = zeros(T_FLOAT, o1, o2, o3)
    @inbounds for j3 in 1:o3
        for j2 in 1:o2
            for l3 in 1:k3
                i3 = j3 + k3 - l3
                for l2 in 1:k2
                    i2 = j2 + k2 - l2
                    for l1 in 1:k1
                        kval = K[l1, l2, l3]
                        offset1 = k1 - l1
                        @simd for j1 in 1:o1
                            out[j1, j2, j3] += A[j1 + offset1, i2, i3] * kval
                        end
                    end
                end
            end
        end
    end
    out
end


function convn_full(A::AbstractArray{T_FLOAT, 3}, K::AbstractArray{T_FLOAT, 3})
    a1, a2, a3 = size(A)
    k1, k2, k3 = size(K)
    out = zeros(T_FLOAT, a1 + k1 - 1, a2 + k2 - 1, a3 + k3 - 1)
    @inbounds for l3 in 1:k3
        for i3 in 1:a3
            o3 = i3 + l3 - 1
            for l2 in 1:k2
                for i2 in 1:a2
                    o2 = i2 + l2 - 1
                    for l1 in 1:k1
                        kval = K[l1, l2, l3]
                        offset1 = l1 - 1
                        @simd for i1 in 1:a1
                            out[i1 + offset1, o2, o3] += A[i1, i2, i3] * kval
                        end
                    end
                end
            end
        end
    end
    out
end

convn_valid(A::AbstractMatrix{T_FLOAT}, K::AbstractMatrix{T_FLOAT}) = conv2_valid(A, K)
convn_full(A::AbstractMatrix{T_FLOAT}, K::AbstractMatrix{T_FLOAT}) = conv2_full(A, K)
