const JULIANET_VERSION = v"0.2.0"

const T_FLOAT = Float64
const T_INT = Int64
const T_UINT = Int64
const T_NONE = nothing

const T_2D = Tuple{T_INT, T_INT}
const T_4D = Tuple{T_INT, T_INT, T_INT, T_INT}

const T_TENSOR = Array{T_FLOAT}
const T_1D_TENSOR = Vector{T_FLOAT}
const T_2D_TENSOR = Matrix{T_FLOAT}
const T_3D_TENSOR = Array{T_FLOAT, 3}
const T_4D_TENSOR = Array{T_FLOAT, 4}
