const _CE_EPS = floatmin(T_FLOAT)


function mean_squared_error(
    actual_output::T_TENSOR,
    target_output::T_TENSOR
)
    0.5 * mean(sum((actual_output .- target_output) .^ 2; dims=1))
end


function cross_entropy_error(
    actual_output::T_TENSOR,
    target_output::T_TENSOR
)
    num_cases = size(target_output, 2)
    safe_output = clamp.(actual_output, _CE_EPS, 1.0)
    -sum(target_output .* log.(safe_output)) / num_cases
end


function get_output_error_signal(
    loss_fn::Function,
    activator::Symbol,
    output::T_2D_TENSOR,
    pre_activation::T_2D_TENSOR,
    target_output::T_2D_TENSOR
)
    if loss_fn === cross_entropy_error
        if activator == :softmax
            # Exact gradient of categorical cross-entropy w.r.t. softmax logits
            return output .* sum(target_output; dims=1) .- target_output
        else
            safe_output = clamp.(output, _CE_EPS, 1.0)
            ∇activate = get_∇activator(activator)
            return (-target_output ./ safe_output) .* ∇activate(pre_activation)
        end
    elseif loss_fn === mean_squared_error
        g = grad_squared_error(output, target_output)
        if activator == :softmax
            # Full softmax Jacobian-vector product
            return output .* (g .- sum(output .* g; dims=1))
        else
            ∇activate = get_∇activator(activator)
            return g .* ∇activate(pre_activation)
        end
    else
        ∇activate = get_∇activator(activator)
        return grad_squared_error(output, target_output) .* ∇activate(pre_activation)
    end
end
