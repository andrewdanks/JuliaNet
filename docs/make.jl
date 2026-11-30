using Documenter
using JLD2
using JuliaNet

DocMeta.setdocmeta!(JuliaNet, :DocTestSetup, :(using JuliaNet); recursive = true)

makedocs(;
    modules = [JuliaNet],
    authors = "Andrew Danks",
    sitename = "JuliaNet.jl",
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        edit_link = "master",
    ),
    pages = [
        "Home" => "index.md",
        "API Reference" => "api.md",
    ],
)

deploydocs(;
    repo = "github.com/adanks/JuliaNet.git",
    devbranch = "master",
)
