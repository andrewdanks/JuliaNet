#!/usr/bin/env julia
#
# JuliaNet.jl Interactive Playground Server
# Zero external dependencies — uses only Julia stdlib + JuliaNet.
#
# Supports three interactive modes:
#   1. classify2d : 2D classification datasets + custom point drawing (MLP)
#   2. vision     : 12x12 Handwritten Digits (0-9) & Shapes (CNN with Conv+MaxPool or MLP) + live draw pad
#   3. regress1d  : 1D nonlinear function regression (MLP with mse_loss + identity output)
#
# Usage:
#   julia --project=. playground/server.jl [port]
#

using Sockets
using Random
using Statistics
using LinearAlgebra
using JuliaNet

# =============================================================================
# Minimal, self-contained JSON parser & serializer (zero external dependencies)
# =============================================================================

module MiniJSON

serialize(io::IO, ::Nothing) = print(io, "null")
serialize(io::IO, x::Bool) = print(io, x ? "true" : "false")
serialize(io::IO, x::Integer) = print(io, x)

function serialize(io::IO, x::AbstractFloat)
    if isnan(x) || isinf(x)
        print(io, "null")
    else
        print(io, round(Float64(x); sigdigits = 5))
    end
end

function serialize(io::IO, s::AbstractString)
    print(io, '"')
    for c in s
        if c == '"'
            print(io, "\\\"")
        elseif c == '\\'
            print(io, "\\\\")
        elseif c == '\n'
            print(io, "\\n")
        elseif c == '\r'
            print(io, "\\r")
        elseif c == '\t'
            print(io, "\\t")
        else
            print(io, c)
        end
    end
    print(io, '"')
end

function serialize(io::IO, arr::AbstractVector)
    print(io, '[')
    for (i, v) in enumerate(arr)
        i > 1 && print(io, ',')
        serialize(io, v)
    end
    print(io, ']')
end

function serialize(io::IO, mat::AbstractMatrix)
    print(io, '[')
    nrows = size(mat, 1)
    for r in 1:nrows
        r > 1 && print(io, ',')
        serialize(io, @view mat[r, :])
    end
    print(io, ']')
end

function serialize(io::IO, d::AbstractDict)
    print(io, '{')
    first_item = true
    for (k, v) in d
        first_item || print(io, ',')
        first_item = false
        serialize(io, string(k))
        print(io, ':')
        serialize(io, v)
    end
    print(io, '}')
end

function serialize(io::IO, nt::NamedTuple)
    print(io, '{')
    for (i, k) in enumerate(keys(nt))
        i > 1 && print(io, ',')
        serialize(io, string(k))
        print(io, ':')
        serialize(io, nt[k])
    end
    print(io, '}')
end

function to_json(x)
    buf = IOBuffer()
    serialize(buf, x)
    return String(take!(buf))
end

mutable struct Parser
    bytes::Vector{UInt8}
    pos::Int
end

function skip_ws!(p::Parser)
    n = length(p.bytes)
    while p.pos <= n
        b = p.bytes[p.pos]
        if b == UInt8(' ') || b == UInt8('\t') || b == UInt8('\n') || b == UInt8('\r')
            p.pos += 1
        else
            break
        end
    end
end

function parse_value!(p::Parser)
    skip_ws!(p)
    p.pos > length(p.bytes) && error("Unexpected end of JSON")
    b = p.bytes[p.pos]
    if b == UInt8('{')
        return parse_object!(p)
    elseif b == UInt8('[')
        return parse_array!(p)
    elseif b == UInt8('"')
        return parse_string!(p)
    elseif b == UInt8('t')
        p.pos += 4
        return true
    elseif b == UInt8('f')
        p.pos += 5
        return false
    elseif b == UInt8('n')
        p.pos += 4
        return nothing
    else
        return parse_number!(p)
    end
end

function parse_object!(p::Parser)
    p.pos += 1
    d = Dict{String,Any}()
    skip_ws!(p)
    if p.pos <= length(p.bytes) && p.bytes[p.pos] == UInt8('}')
        p.pos += 1
        return d
    end
    while true
        skip_ws!(p)
        k = parse_string!(p)
        skip_ws!(p)
        p.bytes[p.pos] == UInt8(':') || error("Expected ':' in JSON object")
        p.pos += 1
        v = parse_value!(p)
        d[k] = v
        skip_ws!(p)
        b = p.bytes[p.pos]
        if b == UInt8('}')
            p.pos += 1
            return d
        elseif b == UInt8(',')
            p.pos += 1
        else
            error("Expected ',' or '}' in JSON object")
        end
    end
end

function parse_array!(p::Parser)
    p.pos += 1
    arr = Any[]
    skip_ws!(p)
    if p.pos <= length(p.bytes) && p.bytes[p.pos] == UInt8(']')
        p.pos += 1
        return arr
    end
    while true
        push!(arr, parse_value!(p))
        skip_ws!(p)
        b = p.bytes[p.pos]
        if b == UInt8(']')
            p.pos += 1
            return arr
        elseif b == UInt8(',')
            p.pos += 1
        else
            error("Expected ',' or ']' in JSON array")
        end
    end
end

function parse_string!(p::Parser)
    p.pos += 1
    buf = IOBuffer()
    n = length(p.bytes)
    while p.pos <= n
        b = p.bytes[p.pos]
        p.pos += 1
        if b == UInt8('"')
            return String(take!(buf))
        elseif b == UInt8('\\')
            esc = p.bytes[p.pos]
            p.pos += 1
            if esc == UInt8('"')
                write(buf, '"')
            elseif esc == UInt8('\\')
                write(buf, '\\')
            elseif esc == UInt8('/')
                write(buf, '/')
            elseif esc == UInt8('n')
                write(buf, '\n')
            elseif esc == UInt8('r')
                write(buf, '\r')
            elseif esc == UInt8('t')
                write(buf, '\t')
            else
                write(buf, esc)
            end
        else
            write(buf, b)
        end
    end
    error("Unterminated JSON string")
end

function parse_number!(p::Parser)
    start = p.pos
    n = length(p.bytes)
    is_float = false
    while p.pos <= n
        b = p.bytes[p.pos]
        if (b >= UInt8('0') && b <= UInt8('9')) || b == UInt8('-') || b == UInt8('+')
            p.pos += 1
        elseif b == UInt8('.') || b == UInt8('e') || b == UInt8('E')
            is_float = true
            p.pos += 1
        else
            break
        end
    end
    s = String(p.bytes[start:(p.pos - 1)])
    return is_float ? parse(Float64, s) : parse(Int, s)
end

function parse_json(str::AbstractString)
    p = Parser(Vector{UInt8}(codeunits(str)), 1)
    return parse_value!(p)
end

end # module MiniJSON

# =============================================================================
# 1. 2D Classification Datasets & Feature Engineering
# =============================================================================

const GRID_RES = 44
const DOMAIN_MIN = -3.0
const DOMAIN_MAX = 3.0

function generate_2d_dataset(name::String, n::Int, noise::Float64, seed::Int)
    rng = Xoshiro(seed)
    xs = Float64[]
    ys = Float64[]
    labels = Int[]
    num_classes = 2

    if name == "spiral"
        half = div(n, 2)
        for cls in 0:1
            for i in 0:(half - 1)
                r = 2.6 * (i / max(half - 1, 1))
                t = 1.75 * (i / max(half - 1, 1)) * 2π + (cls == 1 ? π : 0.0)
                x = r * sin(t) + randn(rng) * noise * 0.6
                y = r * cos(t) + randn(rng) * noise * 0.6
                push!(xs, clamp(x, DOMAIN_MIN, DOMAIN_MAX))
                push!(ys, clamp(y, DOMAIN_MIN, DOMAIN_MAX))
                push!(labels, cls)
            end
        end
    elseif name == "circle"
        half = div(n, 2)
        for _ in 1:half
            r = rand(rng) * 1.15
            θ = rand(rng) * 2π
            push!(xs, clamp(r * cos(θ) + randn(rng) * noise * 0.6, DOMAIN_MIN, DOMAIN_MAX))
            push!(ys, clamp(r * sin(θ) + randn(rng) * noise * 0.6, DOMAIN_MIN, DOMAIN_MAX))
            push!(labels, 0)
        end
        for _ in 1:half
            r = 1.65 + rand(rng) * 0.95
            θ = rand(rng) * 2π
            push!(xs, clamp(r * cos(θ) + randn(rng) * noise * 0.6, DOMAIN_MIN, DOMAIN_MAX))
            push!(ys, clamp(r * sin(θ) + randn(rng) * noise * 0.6, DOMAIN_MIN, DOMAIN_MAX))
            push!(labels, 1)
        end
    elseif name == "xor"
        for _ in 1:n
            x = (rand(rng) * 2 - 1) * 2.5
            y = (rand(rng) * 2 - 1) * 2.5
            x += x >= 0 ? 0.15 : -0.15
            y += y >= 0 ? 0.15 : -0.15
            cls = (x * y >= 0) ? 0 : 1
            push!(xs, clamp(x + randn(rng) * noise * 0.8, DOMAIN_MIN, DOMAIN_MAX))
            push!(ys, clamp(y + randn(rng) * noise * 0.8, DOMAIN_MIN, DOMAIN_MAX))
            push!(labels, cls)
        end
    elseif name == "moons"
        half = div(n, 2)
        for i in 1:half
            θ = π * (i - 1) / max(half - 1, 1)
            x = 1.4 * cos(θ) - 0.55 + randn(rng) * (0.12 + noise * 0.6)
            y = 1.4 * sin(θ) - 0.35 + randn(rng) * (0.12 + noise * 0.6)
            push!(xs, clamp(x, DOMAIN_MIN, DOMAIN_MAX))
            push!(ys, clamp(y, DOMAIN_MIN, DOMAIN_MAX))
            push!(labels, 0)
        end
        for i in 1:half
            θ = π * (i - 1) / max(half - 1, 1)
            x = 1.4 * (1 - cos(θ)) - 0.85 + randn(rng) * (0.12 + noise * 0.6)
            y = 1.4 * (0.5 - sin(θ)) - 0.35 + randn(rng) * (0.12 + noise * 0.6)
            push!(xs, clamp(x, DOMAIN_MIN, DOMAIN_MAX))
            push!(ys, clamp(y, DOMAIN_MIN, DOMAIN_MAX))
            push!(labels, 1)
        end
    elseif name == "checkerboard"
        for _ in 1:n
            x = (rand(rng) * 2 - 1) * 2.7
            y = (rand(rng) * 2 - 1) * 2.7
            gx = floor(Int, (x + 2.7) / 1.8)
            gy = floor(Int, (y + 2.7) / 1.8)
            cls = mod(gx + gy, 2)
            push!(xs, clamp(x + randn(rng) * noise * 0.45, DOMAIN_MIN, DOMAIN_MAX))
            push!(ys, clamp(y + randn(rng) * noise * 0.45, DOMAIN_MIN, DOMAIN_MAX))
            push!(labels, cls)
        end
    elseif name == "rings3"
        num_classes = 3
        per_cls = div(n, 3)
        bands = [(0.0, 0.78), (1.15, 1.72), (2.1, 2.7)]
        for (idx, (rmin, rmax)) in enumerate(bands)
            for _ in 1:per_cls
                r = rmin + rand(rng) * (rmax - rmin)
                θ = rand(rng) * 2π
                push!(xs, clamp(r * cos(θ) + randn(rng) * noise * 0.45, DOMAIN_MIN, DOMAIN_MAX))
                push!(ys, clamp(r * sin(θ) + randn(rng) * noise * 0.45, DOMAIN_MIN, DOMAIN_MAX))
                push!(labels, idx - 1)
            end
        end
    elseif name == "pinwheel"
        num_classes = 3
        per_cls = div(n, 3)
        for cls in 0:2
            base_angle = cls * (2π / 3)
            for i in 1:per_cls
                r = 0.25 + 2.35 * rand(rng)
                θ = base_angle + 0.85 * r + randn(rng) * (0.18 + noise * 0.45)
                push!(xs, clamp(r * cos(θ), DOMAIN_MIN, DOMAIN_MAX))
                push!(ys, clamp(r * sin(θ), DOMAIN_MIN, DOMAIN_MAX))
                push!(labels, cls)
            end
        end
    elseif name == "gaussians3"
        num_classes = 3
        centers = [(-1.35, -1.1), (1.35, -1.1), (0.0, 1.4)]
        per_cls = div(n, 3)
        for (idx, (cx, cy)) in enumerate(centers)
            for _ in 1:per_cls
                σ = 0.55 + noise * 0.9
                push!(xs, clamp(cx + randn(rng) * σ, DOMAIN_MIN, DOMAIN_MAX))
                push!(ys, clamp(cy + randn(rng) * σ, DOMAIN_MIN, DOMAIN_MAX))
                push!(labels, idx - 1)
            end
        end
    else # "gaussians"
        half = div(n, 2)
        σ = 0.65 + noise * 0.9
        for _ in 1:half
            push!(xs, clamp(-1.15 + randn(rng) * σ, DOMAIN_MIN, DOMAIN_MAX))
            push!(ys, clamp(-1.15 + randn(rng) * σ, DOMAIN_MIN, DOMAIN_MAX))
            push!(labels, 0)
        end
        for _ in 1:half
            push!(xs, clamp(1.15 + randn(rng) * σ, DOMAIN_MIN, DOMAIN_MAX))
            push!(ys, clamp(1.15 + randn(rng) * σ, DOMAIN_MIN, DOMAIN_MAX))
            push!(labels, 1)
        end
    end

    perm = randperm(rng, length(labels))
    return xs[perm], ys[perm], labels[perm], num_classes
end

function featurize_points(
    xs::Vector{Float64},
    ys::Vector{Float64},
    features::Vector{String},
    ::Type{T},
) where {T<:AbstractFloat}
    n = length(xs)
    nf = length(features)
    X = Matrix{T}(undef, nf, n)
    @inbounds for j in 1:n
        x1 = xs[j] / 3.0
        x2 = ys[j] / 3.0
        for (i, f) in enumerate(features)
            val = if f == "x1"
                x1
            elseif f == "x2"
                x2
            elseif f == "x1sq"
                x1 * x1
            elseif f == "x2sq"
                x2 * x2
            elseif f == "x1x2"
                x1 * x2
            elseif f == "sinx1"
                sin(xs[j])
            elseif f == "sinx2"
                sin(ys[j])
            else
                x1
            end
            X[i, j] = T(val)
        end
    end
    return X
end

function make_grid_coords()
    xs = Vector{Float64}(undef, GRID_RES * GRID_RES)
    ys = Vector{Float64}(undef, GRID_RES * GRID_RES)
    k = 1
    for row in 0:(GRID_RES - 1)
        y = DOMAIN_MAX - (row / (GRID_RES - 1)) * (DOMAIN_MAX - DOMAIN_MIN)
        for col in 0:(GRID_RES - 1)
            x = DOMAIN_MIN + (col / (GRID_RES - 1)) * (DOMAIN_MAX - DOMAIN_MIN)
            xs[k] = x
            ys[k] = y
            k += 1
        end
    end
    return xs, ys
end

const GRID_XS, GRID_YS = make_grid_coords()

# =============================================================================
# 2. Vision Datasets: 12x12 Handwritten Digits (0-9) & Shapes (zero-dep!)
# =============================================================================

const IMG_SIZE = 12

# Clean antialiased stroke rasterizer onto an IMG_SIZE x IMG_SIZE matrix (rows=y, cols=x)
function draw_segment!(
    img::Matrix{Float64},
    x0::Float64,
    y0::Float64,
    x1::Float64,
    y1::Float64,
    thickness::Float64,
)
    dx = x1 - x0
    dy = y1 - y0
    len2 = dx * dx + dy * dy
    @inbounds for r in 1:IMG_SIZE, c in 1:IMG_SIZE
        # Pixel center in normalized [-1, 1] space
        px = (c - 0.5) / IMG_SIZE * 2.0 - 1.0
        py = (r - 0.5) / IMG_SIZE * 2.0 - 1.0
        t = len2 > 1e-9 ? clamp(((px - x0) * dx + (py - y0) * dy) / len2, 0.0, 1.0) : 0.0
        cx = x0 + t * dx
        cy = y0 + t * dy
        dist = hypot(px - cx, py - cy)
        val = exp(-(dist / thickness)^2 * 2.2)
        if val > img[r, c]
            img[r, c] = val
        end
    end
    return img
end

function draw_polyline!(
    img::Matrix{Float64},
    pts::Vector{Tuple{Float64,Float64}},
    thickness::Float64,
    angle::Float64,
    sx::Float64,
    sy::Float64,
    tx::Float64,
    ty::Float64,
)
    ca, sa = cos(angle), sin(angle)
    tpts = Vector{Tuple{Float64,Float64}}(undef, length(pts))
    for (i, (x, y)) in enumerate(pts)
        rx = (x * ca - y * sa) * sx + tx
        ry = (x * sa + y * ca) * sy + ty
        tpts[i] = (rx, ry)
    end
    for i in 1:(length(tpts) - 1)
        draw_segment!(img, tpts[i][1], tpts[i][2], tpts[i + 1][1], tpts[i + 1][2], thickness)
    end
    return img
end

function arc_points(cx, cy, rx, ry, a0, a1; steps = 10)
    return [(cx + rx * cos(a), cy + ry * sin(a)) for a in range(a0, a1; length = steps)]
end

function digit_strokes(d::Int)::Vector{Vector{Tuple{Float64,Float64}}}
    if d == 0
        return [arc_points(0.0, 0.0, 0.44, 0.62, 0.0, 2π; steps = 16)]
    elseif d == 1
        return [[(-0.18, -0.45), (0.04, -0.64), (0.04, 0.64)], [(-0.26, 0.64), (0.30, 0.64)]]
    elseif d == 2
        top = arc_points(0.0, -0.32, 0.42, 0.32, -0.95π, 0.18π; steps = 10)
        push!(top, (-0.42, 0.62))
        push!(top, (0.45, 0.62))
        return [top]
    elseif d == 3
        top = arc_points(-0.02, -0.32, 0.38, 0.30, -0.82π, 0.52π; steps = 10)
        bot = arc_points(-0.02, 0.30, 0.42, 0.34, -0.52π, 0.88π; steps = 10)
        return [top, bot]
    elseif d == 4
        return [[(0.18, -0.64), (-0.42, 0.16), (0.44, 0.16)], [(0.18, -0.64), (0.18, 0.64)]]
    elseif d == 5
        top = [(0.38, -0.62), (-0.34, -0.62), (-0.36, -0.06)]
        bot = arc_points(-0.02, 0.28, 0.42, 0.36, -0.68π, 0.85π; steps = 10)
        return [top, bot]
    elseif d == 6
        stem = arc_points(0.06, -0.05, 0.46, 0.58, -0.35π, -1.15π; steps = 10)
        loop = arc_points(0.02, 0.28, 0.40, 0.34, 0.0, 2π; steps = 14)
        return [stem, loop]
    elseif d == 7
        return [[(-0.42, -0.62), (0.42, -0.62), (-0.12, 0.64)]]
    elseif d == 8
        top = arc_points(0.0, -0.32, 0.34, 0.28, 0.0, 2π; steps = 12)
        bot = arc_points(0.0, 0.30, 0.40, 0.34, 0.0, 2π; steps = 12)
        return [top, bot]
    else # 9
        loop = arc_points(0.0, -0.28, 0.38, 0.32, 0.0, 2π; steps = 14)
        stem = [(0.38, -0.28), (0.16, 0.64)]
        return [loop, stem]
    end
end

function shape_strokes(cls::Int)::Vector{Vector{Tuple{Float64,Float64}}}
    if cls == 0 # Circle
        return [arc_points(0.0, 0.0, 0.56, 0.56, 0.0, 2π; steps = 16)]
    elseif cls == 1 # Square
        return [[(-0.52, -0.52), (0.52, -0.52), (0.52, 0.52), (-0.52, 0.52), (-0.52, -0.52)]]
    elseif cls == 2 # Triangle
        return [[(0.0, -0.60), (0.58, 0.52), (-0.58, 0.52), (0.0, -0.60)]]
    elseif cls == 3 # Cross / X
        return [[(-0.52, -0.52), (0.52, 0.52)], [(0.52, -0.52), (-0.52, 0.52)]]
    else # Star / Plus-Diamond
        pts = Tuple{Float64,Float64}[]
        for i in 0:10
            a = -π / 2 + i * (π / 5)
            r = iseven(i) ? 0.62 : 0.25
            push!(pts, (r * cos(a), r * sin(a)))
        end
        return [pts]
    end
end

function generate_vision_dataset(name::String, n_total::Int, noise::Float64, seed::Int)
    rng = Xoshiro(seed)
    is_digits = (name == "digits")
    num_classes = is_digits ? 10 : 5
    class_names = is_digits ? [string(d) for d in 0:9] : ["Circle", "Square", "Triangle", "Cross", "Star"]

    per_cls = max(8, div(n_total, num_classes))
    actual_n = per_cls * num_classes
    imgs = Array{Float64,4}(undef, IMG_SIZE, IMG_SIZE, 1, actual_n)
    labels = Vector{Int}(undef, actual_n)

    k = 1
    for cls in 0:(num_classes - 1)
        strokes = is_digits ? digit_strokes(cls) : shape_strokes(cls)
        for _ in 1:per_cls
            img = zeros(Float64, IMG_SIZE, IMG_SIZE)
            angle = randn(rng) * (0.14 + noise * 0.25)
            sx = 0.88 + rand(rng) * 0.24
            sy = 0.88 + rand(rng) * 0.24
            tx = randn(rng) * (0.09 + noise * 0.14)
            ty = randn(rng) * (0.09 + noise * 0.14)
            thick = 0.17 + rand(rng) * 0.08

            for st in strokes
                draw_polyline!(img, st, thick, angle, sx, sy, tx, ty)
            end

            if noise > 0
                @inbounds for r in 1:IMG_SIZE, c in 1:IMG_SIZE
                    img[r, c] = clamp(img[r, c] + randn(rng) * noise * 0.45, 0.0, 1.0)
                end
            end

            imgs[:, :, 1, k] .= img
            labels[k] = cls
            k += 1
        end
    end

    perm = randperm(rng, actual_n)
    return imgs[:, :, :, perm], labels[perm], num_classes, class_names
end

# =============================================================================
# 3. 1D Function Regression Datasets
# =============================================================================

const CURVE_N = 100
const CURVE_XS = collect(range(DOMAIN_MIN, DOMAIN_MAX; length = CURVE_N))

function eval_true_1d(name::String, x::Float64)
    if name == "sin"
        return sin(1.8 * x)
    elseif name == "wave"
        return exp(-0.22 * x * x) * cos(3.2 * x) * 1.4
    elseif name == "step"
        return x < -0.8 ? -0.9 : (x < 0.9 ? 0.1 : 1.0)
    elseif name == "poly"
        return 0.14 * x^3 - 0.65 * x
    else # "sawtooth"
        return 0.9 * (mod(x + 1.5, 2.0) - 1.0)
    end
end

function generate_1d_dataset(name::String, n::Int, noise::Float64, seed::Int)
    rng = Xoshiro(seed)
    xs = [DOMAIN_MIN + rand(rng) * (DOMAIN_MAX - DOMAIN_MIN) for _ in 1:n]
    ys = [eval_true_1d(name, x) + randn(rng) * (0.05 + noise * 0.45) for x in xs]
    return xs, ys
end

# =============================================================================
# Playground Session State
# =============================================================================

mutable struct PlaygroundState
    config::Dict{String,Any}
    mode::String
    # 2D / 1D raw points
    train_x::Vector{Float64}
    train_y::Vector{Float64}
    train_labels::Vector{Int}
    val_x::Vector{Float64}
    val_y::Vector{Float64}
    val_labels::Vector{Int}
    # Vision raw images (12, 12, 1, N)
    train_imgs::Array{Float64,4}
    val_imgs::Array{Float64,4}
    num_classes::Int
    class_names::Vector{String}
    # JuliaNet objects
    nn::Any
    opt::Any
    opt_state::Any
    loss_fn::Any
    train_batches::Any
    val_batch::Any
    train_full_batch::Any
    grid_X::Any
    rng::Xoshiro
    # Metrics history
    epoch::Int
    train_loss_hist::Vector{Float64}
    val_loss_hist::Vector{Float64}
    train_acc_hist::Vector{Float64}
    val_acc_hist::Vector{Float64}
end

const STATE = Ref{Union{PlaygroundState,Nothing}}(nothing)
const STATE_LOCK = ReentrantLock()

function resolve_activation(name::String)
    name == "relu" && return relu
    name == "leaky_relu" && return leaky_relu
    name == "tanh" && return tanh
    name == "lecun_tanh" && return lecun_tanh
    name == "sigmoid" && return sigmoid
    return relu
end

function resolve_initializer(name::String)
    name == "glorot_uniform" && return glorot_uniform
    name == "glorot_normal" && return glorot_normal
    name == "he_normal" && return he_normal
    return glorot_uniform
end

function resolve_loss(name::String)
    name == "mse_loss" && return mse_loss
    return cross_entropy
end

function resolve_precision(name::String)
    name == "Float64" && return Float64
    return Float32
end

function default_config()
    return Dict{String,Any}(
        "mode" => "classify2d",
        "dataset" => "spiral",
        "noise" => 0.15,
        "n_samples" => 240,
        "val_ratio" => 0.25,
        "seed" => 42,
        "features" => Any["x1", "x2"],
        "hidden_layers" => Any[8, 8],
        "model_type" => "cnn",
        "conv_filters" => 6,
        "activation" => "tanh",
        "initializer" => "glorot_uniform",
        "precision" => "Float32",
        "dropout" => 0.0,
        "optimizer" => "adam",
        "lr" => 0.03,
        "momentum" => 0.9,
        "nesterov" => true,
        "weight_decay" => 0.0,
        "loss" => "cross_entropy",
        "batch_size" => 32,
    )
end

function rebuild_batches!(st::PlaygroundState)
    cfg = st.config
    T = resolve_precision(String(cfg["precision"]))
    bs = Int(cfg["batch_size"])

    if st.mode == "classify2d"
        features = String[String(f) for f in cfg["features"]]
        isempty(features) && (features = ["x1", "x2"])
        classes = collect(0:(st.num_classes - 1))

        if !isempty(st.train_labels)
            X_train = featurize_points(st.train_x, st.train_y, features, T)
            eff_bs = bs <= 0 ? length(st.train_labels) : min(bs, length(st.train_labels))
            st.train_batches = make_batches(
                X_train,
                st.train_labels;
                batch_size = eff_bs,
                classes = classes,
                shuffle = true,
                rng = st.rng,
                T = T,
            )
            st.train_full_batch = make_batch(X_train, st.train_labels; classes = classes, T = T)
        else
            st.train_batches = Batch[]
            st.train_full_batch = nothing
        end

        if !isempty(st.val_labels)
            X_val = featurize_points(st.val_x, st.val_y, features, T)
            st.val_batch = make_batch(X_val, st.val_labels; classes = classes, T = T)
        else
            st.val_batch = nothing
        end

        st.grid_X = featurize_points(GRID_XS, GRID_YS, features, T)

    elseif st.mode == "vision"
        classes = collect(0:(st.num_classes - 1))
        is_cnn = String(cfg["model_type"]) == "cnn"
        X_tr = is_cnn ? T.(st.train_imgs) : T.(reshape(st.train_imgs, IMG_SIZE * IMG_SIZE, :))
        X_va = is_cnn ? T.(st.val_imgs) : T.(reshape(st.val_imgs, IMG_SIZE * IMG_SIZE, :))
        eff_bs = bs <= 0 ? length(st.train_labels) : min(bs, length(st.train_labels))
        st.train_batches = make_batches(
            X_tr,
            st.train_labels;
            batch_size = eff_bs,
            classes = classes,
            shuffle = true,
            rng = st.rng,
            T = T,
        )
        st.train_full_batch = make_batch(X_tr, st.train_labels; classes = classes, T = T)
        st.val_batch = make_batch(X_va, st.val_labels; classes = classes, T = T)
        st.grid_X = nothing

    else # regress1d
        X_tr = reshape(T.(st.train_x ./ 3.0), 1, :)
        Y_tr = reshape(T.(st.train_y), 1, :)
        X_va = reshape(T.(st.val_x ./ 3.0), 1, :)
        Y_va = reshape(T.(st.val_y), 1, :)
        eff_bs = bs <= 0 ? length(st.train_x) : min(bs, length(st.train_x))
        st.train_batches = make_batches(X_tr, Y_tr; batch_size = eff_bs, shuffle = true, rng = st.rng)
        st.train_full_batch = make_batch(X_tr, Y_tr)
        st.val_batch = make_batch(X_va, Y_va)
        st.grid_X = reshape(T.(CURVE_XS ./ 3.0), 1, :)
    end
    return st
end

function build_model(cfg::Dict{String,Any}, mode::String, num_classes::Int, rng::AbstractRNG)
    T = resolve_precision(String(cfg["precision"]))
    act = resolve_activation(String(cfg["activation"]))
    init_fn = resolve_initializer(String(cfg["initializer"]))
    dropout = clamp(Float64(cfg["dropout"]), 0.0, 0.5)
    hidden = Int[clamp(Int(h), 1, 64) for h in cfg["hidden_layers"]]

    if mode == "classify2d"
        features = String[String(f) for f in cfg["features"]]
        isempty(features) && (features = ["x1", "x2"])
        dims = vcat([length(features)], hidden, [num_classes])
        return dense_network(
            dims,
            act;
            output_activation = softmax,
            classes = collect(0:(num_classes - 1)),
            dropout = dropout,
            T = T,
            init = init_fn,
            rng = rng,
        )
    elseif mode == "vision"
        classes = collect(0:(num_classes - 1))
        if String(cfg["model_type"]) == "cnn"
            n_filters = clamp(Int(cfg["conv_filters"]), 2, 16)
            # 12x12 -> Conv(3x3) -> 10x10xF -> MaxPool(2x2) -> 5x5xF -> Flatten -> 25*F
            layers = AbstractLayer[
                Conv((3, 3), 1 => n_filters, act; T = T, init = init_fn, rng = rng),
                MaxPool((2, 2)),
                Flatten(),
            ]
            in_dim = 5 * 5 * n_filters
            for h in hidden
                push!(layers, Dense(in_dim => h, act; T = T, init = init_fn, dropout = dropout, rng = rng))
                in_dim = h
            end
            push!(layers, Dense(in_dim => num_classes, softmax; T = T, init = init_fn, rng = rng))
            return NeuralNetwork(Tuple(layers); classes = classes)
        else
            dims = vcat([IMG_SIZE * IMG_SIZE], hidden, [num_classes])
            return dense_network(
                dims,
                act;
                output_activation = softmax,
                classes = classes,
                dropout = dropout,
                T = T,
                init = init_fn,
                rng = rng,
            )
        end
    else # regress1d
        dims = vcat([1], hidden, [1])
        return dense_network(
            dims,
            act;
            output_activation = identity,
            classes = nothing,
            dropout = dropout,
            T = T,
            init = init_fn,
            rng = rng,
        )
    end
end

function init_state!(raw_cfg::Dict{String,Any})
    cfg = merge(default_config(), raw_cfg)
    keep_data = Bool(get(cfg, "keep_data", false))
    mode = String(cfg["mode"])
    dataset = String(cfg["dataset"])
    noise = Float64(cfg["noise"])
    n_samples = clamp(Int(cfg["n_samples"]), 40, 800)
    val_ratio = clamp(Float64(cfg["val_ratio"]), 0.1, 0.5)
    seed = Int(cfg["seed"])

    train_x = Float64[]
    train_y = Float64[]
    train_labels = Int[]
    val_x = Float64[]
    val_y = Float64[]
    val_labels = Int[]
    train_imgs = zeros(Float64, IMG_SIZE, IMG_SIZE, 1, 0)
    val_imgs = zeros(Float64, IMG_SIZE, IMG_SIZE, 1, 0)
    num_classes = 2
    class_names = ["0", "1"]

    if keep_data && STATE[] !== nothing && STATE[].mode == mode
        prev = STATE[]
        train_x, train_y, train_labels = copy(prev.train_x), copy(prev.train_y), copy(prev.train_labels)
        val_x, val_y, val_labels = copy(prev.val_x), copy(prev.val_y), copy(prev.val_labels)
        train_imgs, val_imgs = copy(prev.train_imgs), copy(prev.val_imgs)
        num_classes = prev.num_classes
        class_names = copy(prev.class_names)
    elseif mode == "classify2d"
        xs, ys, labels, num_classes = generate_2d_dataset(dataset, n_samples, noise, seed)
        n_total = length(labels)
        n_val = n_total > 0 ? max(1, round(Int, n_total * val_ratio)) : 0
        n_train = n_total - n_val
        train_x, train_y, train_labels = xs[1:n_train], ys[1:n_train], labels[1:n_train]
        val_x, val_y, val_labels = xs[(n_train + 1):n_total], ys[(n_train + 1):n_total], labels[(n_train + 1):n_total]
        class_names = [string(c) for c in 0:(num_classes - 1)]
    elseif mode == "vision"
        imgs, labels, num_classes, class_names = generate_vision_dataset(dataset, n_samples, noise, seed)
        n_total = length(labels)
        n_val = max(num_classes, round(Int, n_total * val_ratio))
        n_train = n_total - n_val
        train_imgs = imgs[:, :, :, 1:n_train]
        train_labels = labels[1:n_train]
        val_imgs = imgs[:, :, :, (n_train + 1):n_total]
        val_labels = labels[(n_train + 1):n_total]
    else # regress1d
        xs, ys = generate_1d_dataset(dataset, n_samples, noise, seed)
        n_total = length(xs)
        n_val = max(1, round(Int, n_total * val_ratio))
        n_train = n_total - n_val
        train_x, train_y = xs[1:n_train], ys[1:n_train]
        val_x, val_y = xs[(n_train + 1):n_total], ys[(n_train + 1):n_total]
        num_classes = 1
        class_names = ["y"]
        cfg["loss"] = "mse_loss"
    end

    if mode == "classify2d"
        all_lbls = vcat(train_labels, val_labels)
        if !isempty(all_lbls)
            num_classes = max(num_classes, maximum(all_lbls) + 1)
            class_names = [string(c) for c in 0:(num_classes - 1)]
        end
    end

    rng = Xoshiro(seed + 1009)
    nn = build_model(cfg, mode, num_classes, rng)
    loss_fn = mode == "regress1d" ? mse_loss : resolve_loss(String(cfg["loss"]))

    opt_name = String(cfg["optimizer"])
    lr = max(1e-5, Float64(cfg["lr"]))
    wd = max(0.0, Float64(cfg["weight_decay"]))
    opt = if opt_name == "sgd"
        SGD(;
            lr = lr,
            momentum = clamp(Float64(cfg["momentum"]), 0.0, 0.99),
            nesterov = Bool(cfg["nesterov"]),
            weight_decay = wd,
        )
    else
        Adam(; lr = lr, weight_decay = wd)
    end
    opt_state = JuliaNet.init_state(opt, nn)

    st = PlaygroundState(
        cfg,
        mode,
        train_x,
        train_y,
        train_labels,
        val_x,
        val_y,
        val_labels,
        train_imgs,
        val_imgs,
        num_classes,
        class_names,
        nn,
        opt,
        opt_state,
        loss_fn,
        Batch[],
        nothing,
        nothing,
        nothing,
        rng,
        0,
        Float64[],
        Float64[],
        Float64[],
        Float64[],
    )
    rebuild_batches!(st)
    evaluate_and_record!(st)
    STATE[] = st
    return st
end

function r2_score(y_hat::AbstractArray, y::AbstractArray)
    yh = vec(Float64.(y_hat))
    yt = vec(Float64.(y))
    ss_res = sum(abs2, yh .- yt)
    μ = mean(yt)
    ss_tot = sum(abs2, yt .- μ)
    return ss_tot < 1e-12 ? 0.0 : 1.0 - ss_res / ss_tot
end

function evaluate_metrics(st::PlaygroundState)
    t_loss = NaN
    t_acc = NaN
    v_loss = NaN
    v_acc = NaN

    if st.train_full_batch !== nothing
        out = st.nn(st.train_full_batch.input)
        t_loss = Float64(st.loss_fn(out, st.train_full_batch.target))
        if st.mode == "regress1d"
            t_acc = r2_score(out, st.train_full_batch.target)
        else
            preds = predict(st.nn, st.train_full_batch.input)
            t_acc = accuracy(preds, st.train_full_batch.labels)
        end
    end

    if st.val_batch !== nothing
        out = st.nn(st.val_batch.input)
        v_loss = Float64(st.loss_fn(out, st.val_batch.target))
        if st.mode == "regress1d"
            v_acc = r2_score(out, st.val_batch.target)
        else
            preds = predict(st.nn, st.val_batch.input)
            v_acc = accuracy(preds, st.val_batch.labels)
        end
    end

    return t_loss, v_loss, t_acc, v_acc
end

function evaluate_and_record!(st::PlaygroundState)
    t_loss, v_loss, t_acc, v_acc = evaluate_metrics(st)
    push!(st.train_loss_hist, t_loss)
    push!(st.val_loss_hist, v_loss)
    push!(st.train_acc_hist, t_acc)
    push!(st.val_acc_hist, v_acc)
    return t_loss, v_loss, t_acc, v_acc
end

function step_training!(st::PlaygroundState, n_epochs::Int)
    isempty(st.train_batches) && return
    for _ in 1:n_epochs
        JuliaNet._fit_epoch!(
            st.nn,
            st.opt,
            st.opt_state,
            st.train_batches,
            st.loss_fn,
            st.rng,
        )
        st.epoch += 1
        evaluate_and_record!(st)
    end
end

function extract_network_weights(nn::NeuralNetwork)
    layers_info = Any[]
    for (i, l) in enumerate(nn.layers)
        if l isa Dense
            push!(
                layers_info,
                Dict(
                    "type" => "Dense",
                    "index" => i,
                    "in" => size(l.weights, 2),
                    "out" => size(l.weights, 1),
                    "activation" => string(l.activation),
                    "dropout" => Float64(l.dropout),
                    "weights" => size(l.weights, 2) <= 32 && size(l.weights, 1) <= 32 ? Float64.(l.weights) : Any[],
                    "biases" => length(l.biases) <= 32 ? Float64.(l.biases) : Any[],
                ),
            )
        elseif l isa Conv
            kH, kW, c_in, c_out = size(l.weights)
            kernels = [Float64.(l.weights[:, :, 1, f]) for f in 1:c_out]
            push!(
                layers_info,
                Dict(
                    "type" => "Conv",
                    "index" => i,
                    "kernel" => [kH, kW],
                    "in_channels" => c_in,
                    "out_channels" => c_out,
                    "activation" => string(l.activation),
                    "kernels" => kernels,
                    "biases" => Float64.(l.biases),
                ),
            )
        elseif l isa MaxPool
            push!(layers_info, Dict("type" => "MaxPool", "index" => i, "window" => [l.window[1], l.window[2]]))
        elseif l isa Flatten
            push!(layers_info, Dict("type" => "Flatten", "index" => i))
        end
    end
    return layers_info
end

function compute_val_gallery(st::PlaygroundState)
    n_val = length(st.val_labels)
    n_show = min(16, n_val)
    n_show == 0 && return Any[]
    out = st.nn(st.val_batch.input)
    preds = predict(st.nn, st.val_batch.input)
    gallery = Any[]
    for i in 1:n_show
        # Flatten row-major for JS canvas rendering
        img = st.val_imgs[:, :, 1, i]
        pixels = Float64[round(img[r, c]; digits = 2) for r in 1:IMG_SIZE for c in 1:IMG_SIZE]
        probs = round.(Float64.(vec(out[:, i])); digits = 3)
        push!(
            gallery,
            Dict(
                "pixels" => pixels,
                "label" => st.val_labels[i],
                "pred" => preds[i],
                "conf" => maximum(probs),
            ),
        )
    end
    return gallery
end

function build_payload(st::PlaygroundState; include_data::Bool = true)
    d = Dict{String,Any}(
        "mode" => st.mode,
        "epoch" => st.epoch,
        "num_classes" => st.num_classes,
        "class_names" => st.class_names,
        "num_parameters" => num_parameters(st.nn),
        "model_summary" => sprint(show, MIME("text/plain"), st.nn),
        "optimizer_summary" => sprint(show, st.opt),
        "layers" => extract_network_weights(st.nn),
        "history" => Dict(
            "train_loss" => st.train_loss_hist,
            "val_loss" => st.val_loss_hist,
            "train_acc" => st.train_acc_hist,
            "val_acc" => st.val_acc_hist,
        ),
        "config" => st.config,
    )

    if st.mode == "classify2d"
        probs = st.nn(st.grid_X)
        d["grid_res"] = GRID_RES
        d["grid_probs"] = [round.(Float64.(vec(probs[c, :])); digits = 3) for c in 1:st.num_classes]
        if include_data
            d["data"] = Dict(
                "train_x" => st.train_x,
                "train_y" => st.train_y,
                "train_labels" => st.train_labels,
                "val_x" => st.val_x,
                "val_y" => st.val_y,
                "val_labels" => st.val_labels,
            )
        end
    elseif st.mode == "vision"
        d["img_size"] = IMG_SIZE
        d["val_gallery"] = compute_val_gallery(st)
    else # regress1d
        pred = vec(Float64.(st.nn(st.grid_X)))
        d["curve"] = Dict(
            "x" => CURVE_XS,
            "y_true" => [eval_true_1d(String(st.config["dataset"]), x) for x in CURVE_XS],
            "y_pred" => pred,
        )
        if include_data
            d["data"] = Dict(
                "train_x" => st.train_x,
                "train_y" => st.train_y,
                "val_x" => st.val_x,
                "val_y" => st.val_y,
            )
        end
    end
    return d
end

# =============================================================================
# Minimal Pure-Julia HTTP/1.1 Server
# =============================================================================

const HTML_PATH = joinpath(@__DIR__, "index.html")

function send_response(sock::TCPSocket, status::Int, status_text::String, content_type::String, body::Union{String,Vector{UInt8}})
    bytes = body isa String ? Vector{UInt8}(codeunits(body)) : body
    header =
        "HTTP/1.1 $status $status_text\r\n" *
        "Content-Type: $content_type\r\n" *
        "Content-Length: $(length(bytes))\r\n" *
        "Access-Control-Allow-Origin: *\r\n" *
        "Access-Control-Allow-Headers: Content-Type\r\n" *
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" *
        "Cache-Control: no-store\r\n" *
        "Connection: close\r\n\r\n"
    write(sock, header)
    write(sock, bytes)
    flush(sock)
end

function read_http_request(sock::TCPSocket)
    req_line = readline(sock)
    isempty(req_line) && return nothing
    parts = split(strip(req_line), ' ')
    length(parts) < 2 && return nothing
    method = String(parts[1])
    path = String(split(parts[2], '?')[1])

    content_length = 0
    while true
        line = readline(sock)
        stripped = strip(line)
        isempty(stripped) && break
        idx = findfirst(':', stripped)
        if idx !== nothing
            k = lowercase(strip(stripped[1:(idx - 1)]))
            v = strip(stripped[(idx + 1):end])
            if k == "content-length"
                content_length = parse(Int, v)
            end
        end
    end

    body = ""
    if content_length > 0
        raw = read(sock, content_length)
        body = String(raw)
    end
    return method, path, body
end

function handle_request(method::String, path::String, body::String)
    if method == "OPTIONS"
        return 204, "No Content", "text/plain", ""
    end

    if method == "GET" && (path == "/" || path == "/index.html")
        html = read(HTML_PATH, String)
        return 200, "OK", "text/html; charset=utf-8", html
    end

    if method == "GET" && path == "/api/state"
        payload = lock(STATE_LOCK) do
            st = STATE[] === nothing ? init_state!(Dict{String,Any}()) : STATE[]
            build_payload(st; include_data = true)
        end
        return 200, "OK", "application/json; charset=utf-8", MiniJSON.to_json(payload)
    end

    if method == "POST" && path == "/api/init"
        cfg = isempty(strip(body)) ? Dict{String,Any}() : MiniJSON.parse_json(body)
        payload = lock(STATE_LOCK) do
            st = init_state!(cfg)
            build_payload(st; include_data = true)
        end
        return 200, "OK", "application/json; charset=utf-8", MiniJSON.to_json(payload)
    end

    if method == "POST" && path == "/api/step"
        req = isempty(strip(body)) ? Dict{String,Any}() : MiniJSON.parse_json(body)
        n_epochs = clamp(Int(get(req, "epochs", 1)), 1, 200)
        payload = lock(STATE_LOCK) do
            st = STATE[] === nothing ? init_state!(Dict{String,Any}()) : STATE[]
            step_training!(st, n_epochs)
            build_payload(st; include_data = false)
        end
        return 200, "OK", "application/json; charset=utf-8", MiniJSON.to_json(payload)
    end

    if method == "POST" && path == "/api/add_point"
        req = MiniJSON.parse_json(body)
        x1 = clamp(Float64(req["x1"]), DOMAIN_MIN, DOMAIN_MAX)
        x2 = clamp(Float64(req["x2"]), DOMAIN_MIN, DOMAIN_MAX)
        lbl = clamp(Int(req["label"]), 0, 2)
        payload = lock(STATE_LOCK) do
            st = STATE[] === nothing ? init_state!(Dict{String,Any}()) : STATE[]
            if st.mode == "classify2d"
                if length(st.train_labels) >= 6 && rand(st.rng) < 0.2
                    push!(st.val_x, x1); push!(st.val_y, x2); push!(st.val_labels, lbl)
                else
                    push!(st.train_x, x1); push!(st.train_y, x2); push!(st.train_labels, lbl)
                end
                if lbl + 1 > st.num_classes
                    cfg = copy(st.config)
                    cfg["keep_data"] = true
                    st.num_classes = lbl + 1
                    st = init_state!(cfg)
                else
                    rebuild_batches!(st)
                end
            end
            build_payload(st; include_data = true)
        end
        return 200, "OK", "application/json; charset=utf-8", MiniJSON.to_json(payload)
    end

    if method == "POST" && path == "/api/clear_points"
        payload = lock(STATE_LOCK) do
            st = STATE[] === nothing ? init_state!(Dict{String,Any}()) : STATE[]
            empty!(st.train_x); empty!(st.train_y); empty!(st.train_labels)
            empty!(st.val_x); empty!(st.val_y); empty!(st.val_labels)
            st.epoch = 0
            empty!(st.train_loss_hist); empty!(st.val_loss_hist)
            empty!(st.train_acc_hist); empty!(st.val_acc_hist)
            rebuild_batches!(st)
            build_payload(st; include_data = true)
        end
        return 200, "OK", "application/json; charset=utf-8", MiniJSON.to_json(payload)
    end

    if method == "POST" && path == "/api/predict_image"
        req = MiniJSON.parse_json(body)
        raw_px = Float64[Float64(v) for v in req["pixels"]]
        res = lock(STATE_LOCK) do
            st = STATE[] === nothing ? init_state!(Dict{String,Any}()) : STATE[]
            if st.mode != "vision" || length(raw_px) != IMG_SIZE * IMG_SIZE
                return Dict("probs" => Float64[], "pred" => -1)
            end
            T = resolve_precision(String(st.config["precision"]))
            # Input pixels arrive row-major from JS
            img = Matrix{T}(undef, IMG_SIZE, IMG_SIZE)
            k = 1
            for r in 1:IMG_SIZE, c in 1:IMG_SIZE
                img[r, c] = T(raw_px[k])
                k += 1
            end
            X = String(st.config["model_type"]) == "cnn" ?
                reshape(img, IMG_SIZE, IMG_SIZE, 1, 1) :
                reshape(img, IMG_SIZE * IMG_SIZE, 1)
            probs = Float64.(vec(st.nn(X)))
            pred = predict(st.nn, X)[1]
            Dict("probs" => round.(probs; digits = 4), "pred" => pred, "class_names" => st.class_names)
        end
        return 200, "OK", "application/json; charset=utf-8", MiniJSON.to_json(res)
    end

    return 404, "Not Found", "application/json; charset=utf-8", MiniJSON.to_json(Dict("error" => "Not found: $path"))
end

function start_server(port::Int = 8787)
    println("Warming up JuliaNet.jl (2D MLP + Vision CNN + 1D Regression)...")
    init_state!(Dict{String,Any}("mode" => "vision", "dataset" => "digits", "model_type" => "cnn", "n_samples" => 120))
    step_training!(STATE[], 1)
    init_state!(Dict{String,Any}("mode" => "classify2d", "dataset" => "spiral"))
    step_training!(STATE[], 1)
    init_state!(Dict{String,Any}("mode" => "classify2d", "dataset" => "spiral"))

    server = listen(IPv4(127, 0, 0, 1), port)
    println("JuliaNet Playground running at http://127.0.0.1:$port")
    println("Press Ctrl+C to stop.")
    flush(stdout)

    while true
        sock = accept(server)
        @async begin
            try
                req = read_http_request(sock)
                if req !== nothing
                    method, path, body = req
                    status, text, ctype, resp_body = handle_request(method, path, body)
                    send_response(sock, status, text, ctype, resp_body)
                end
            catch e
                try
                    err_json = MiniJSON.to_json(Dict("error" => sprint(showerror, e)))
                    send_response(sock, 500, "Internal Server Error", "application/json; charset=utf-8", err_json)
                catch
                end
            finally
                try
                    close(sock)
                catch
                end
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    port = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : parse(Int, get(ENV, "PORT", "8787"))
    start_server(port)
end
