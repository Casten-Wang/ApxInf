use apxinf_core::{DType, Result, Tensor};

use super::cuda_contracts::{
    edge_bf16_decode_workspace_size as bf16_workspace_size,
    edge_nvfp4_workspace_size as workspace_size, normalize_add_shared, normalize_combine,
    normalize_edge_bf16_decode, normalize_edge_nvfp4, normalize_nvfp4_experts, normalize_route,
    normalize_route_topk, EdgeBf16DecodeMoeArgs, EdgeNvfp4MoeArgs, RoutedMoeAddSharedArgs,
    RoutedMoeCombineArgs, RoutedMoeNvfp4ExpertsArgs, RoutedMoeRouteArgs, RoutedMoeRouteTopkArgs,
};
use super::launch;
use super::RoutedMoeConfig;
use crate::CudaContext;

/// Execute deterministic softmax/top-k routing and build expert-major
/// assignments on the context stream.
pub fn routed_moe_route(ctx: &CudaContext, args: RoutedMoeRouteArgs<'_>) -> Result<()> {
    launch::route(ctx, normalize_route(ctx, args)?)
}

/// Execute only token-major softmax/top-k routing without expert-major dispatch.
pub fn routed_moe_route_topk(ctx: &CudaContext, args: RoutedMoeRouteTopkArgs<'_>) -> Result<()> {
    launch::route_topk(ctx, normalize_route_topk(ctx, args)?)
}

/// Combine expert-major outputs and add the sigmoid-gated shared expert.
pub fn routed_moe_combine(ctx: &CudaContext, args: RoutedMoeCombineArgs<'_>) -> Result<()> {
    launch::combine(ctx, normalize_combine(ctx, args)?)
}

/// Add the sigmoid-gated shared expert to a token-major routed contribution.
pub fn routed_moe_add_shared(ctx: &CudaContext, args: RoutedMoeAddSharedArgs<'_>) -> Result<()> {
    launch::add_shared(ctx, normalize_add_shared(ctx, args)?)
}

/// Project a single FP16 shared-expert gate (FP32 accumulation, FP16 logit),
/// apply sigmoid, and combine the experts. Optionally accumulate the rounded
/// result into the residual already in `output`.
pub fn routed_moe_add_shared_gate_f16(
    ctx: &CudaContext,
    input: &Tensor,
    gate_weight: &Tensor,
    routed: &Tensor,
    shared: &Tensor,
    output: &mut Tensor,
    add_residual: bool,
) -> Result<()> {
    use super::cuda_contracts::validate_aliases;
    use crate::ffi::abi::{moe as abi, status};
    use crate::ops::gemm::contracts::tensor_storage;

    validate_aliases(ctx, &[input, gate_weight, routed, shared], &[output])?;
    let row = &[1, 2048];
    let [input, gate_weight, routed, shared, output] = [
        tensor_storage(ctx, input, DType::F16, row)?,
        tensor_storage(ctx, gate_weight, DType::F16, &[2048, 1])?,
        tensor_storage(ctx, routed, DType::F16, row)?,
        tensor_storage(ctx, shared, DType::F16, row)?,
        tensor_storage(ctx, output, DType::F16, row)?,
    ];
    let stream = ctx.stream().handle();
    crate::workspace::validate_capture_target(ctx.device_id(), stream as usize)?;
    for buffer in [&input, &gate_weight, &routed, &shared, &output] {
        crate::workspace::retain_buffer(buffer);
    }
    unsafe {
        status::check(abi::apxinf_moe_add_shared_gate_f16(
            ctx.runtime(),
            input.ptr(),
            gate_weight.ptr(),
            routed.ptr(),
            shared.ptr(),
            output.ptr(),
            u32::from(add_residual),
            stream,
        ))
    }
}

/// Round the combined routed/shared output, then add it into the residual output.
pub fn routed_moe_add_shared_residual(ctx: &CudaContext, args: RoutedMoeAddSharedArgs<'_>) -> Result<()> {
    launch::add_shared_residual(ctx, normalize_add_shared(ctx, args)?)
}

/// Run routed and shared NVFP4 SwiGLU experts without a host route round trip.
///
/// This fixed correctness candidate reads checkpoint-native row-major block
/// scales and writes BF16 outputs for [`routed_moe_combine`](super::routed_moe_combine).
pub fn routed_moe_quantized_experts(
    ctx: &CudaContext,
    args: RoutedMoeNvfp4ExpertsArgs<'_>,
) -> Result<()> {
    launch::nvfp4_experts(ctx, normalize_nvfp4_experts(ctx, args)?)
}

pub const fn fused_routed_moe_available() -> bool {
    cfg!(apxinf_edge_nvfp4_moe)
}

pub fn fused_routed_moe_workspace_size(
    config: RoutedMoeConfig,
    tokens: usize,
    hidden: usize,
    intermediate: usize,
) -> Result<usize> {
    workspace_size(config, tokens, hidden, intermediate)
}

/// Execute the SM110 TensorRT-Edge-LLM CuTeDSL routed NVFP4 MoE kernel.
///
/// The result already includes top-k routing weights and is token-major. The
/// caller remains responsible for adding the gated shared expert.
pub fn fused_routed_moe(ctx: &CudaContext, args: EdgeNvfp4MoeArgs<'_>) -> Result<()> {
    launch::edge_nvfp4(ctx, normalize_edge_nvfp4(ctx, args)?)
}

/// Execute routed MoE alongside independently captured peer work.
///
/// This creates no stream or peer operation. On qualified CUDA13.2+ SM110
/// hardware, the M4 Qwen geometry leaves two SMs for that peer. Other shapes
/// use the ordinary grid. Numerics, bindings and workspace are unchanged.
pub fn fused_routed_moe_concurrent(ctx: &CudaContext, args: EdgeNvfp4MoeArgs<'_>) -> Result<()> {
    launch::edge_nvfp4_concurrent(ctx, normalize_edge_nvfp4(ctx, args)?)
}

pub const fn small_routed_moe_available() -> bool {
    cfg!(apxinf_edge_bf16_moe)
}

pub fn small_routed_moe_workspace_size(
    config: RoutedMoeConfig,
    hidden: usize,
    intermediate: usize,
) -> Result<usize> {
    bf16_workspace_size(config, hidden, intermediate)
}

/// Execute one BF16 decode row through TensorRT-Edge-LLM's grouped Tensor
/// Core FC1/SwiGLU/FC2 path. The output contains only the weighted routed
/// contribution; the caller adds the gated shared expert.
pub fn small_routed_moe(ctx: &CudaContext, args: EdgeBf16DecodeMoeArgs<'_>) -> Result<()> {
    launch::edge_bf16_decode(ctx, normalize_edge_bf16_decode(ctx, args)?)
}

/// Byte offsets of the row-major FP4 payload and block scales in FP16 Edge workspace.
pub fn edge_nvfp4_moe_input_offsets(
    config: RoutedMoeConfig,
    tokens: usize,
    hidden: usize,
    intermediate: usize,
) -> Result<(usize, usize)> {
    let mut spec = super::cuda_contracts::edge_spec(config, tokens, hidden, intermediate)?;
    spec.dtype = crate::ops::gemm::contracts::dtype(DType::F16)?;
    launch::edge_nvfp4_input_offsets(&spec)
}

/// Produce the eight rounded FP16 route contributions without summing them.
pub fn fused_routed_moe_expanded(ctx: &CudaContext, args: EdgeNvfp4MoeArgs<'_>) -> Result<()> {
    launch::edge_nvfp4_expanded(ctx, super::cuda_contracts::normalize_edge_nvfp4_expanded(ctx, args)?, false)
}

/// As [`fused_routed_moe_expanded`], but reuse slot zero of the workspace
/// input buffers when the native runner selects its compact gather layout.
/// The caller must have filled both row-major buffers on this stream for the
/// current FP16 input, using the bitwise-uniform scale of all routed experts.
pub fn fused_routed_moe_expanded_prequantized(
    ctx: &CudaContext,
    args: EdgeNvfp4MoeArgs<'_>,
) -> Result<()> {
    launch::edge_nvfp4_expanded(ctx, super::cuda_contracts::normalize_edge_nvfp4_expanded(ctx, args)?, true)
}

pub fn routed_moe_reduce_shared_residual(ctx: &CudaContext, args: RoutedMoeAddSharedArgs<'_>) -> Result<()> {
    launch::reduce_shared_residual(ctx, super::cuda_contracts::normalize_reduce_shared_residual(ctx, args)?)
}

/// Single-row router, deterministic expert layout, and routed projection producer.
pub fn fused_routed_moe_concurrent_routed(
    ctx: &CudaContext,
    args: EdgeNvfp4MoeArgs<'_>,
    logits: &Tensor,
) -> Result<()> {
    fused_routed_moe_concurrent_routed_impl(ctx, args, logits, false)
}

/// Reuse the current uniform-scale FP16 row already packed into all eight
/// routed input slots of `args.workspace`. Non-renormalized routing falls back
/// to the original fused setup, including quantization.
pub fn fused_routed_moe_concurrent_routed_prequantized(
    ctx: &CudaContext,
    args: EdgeNvfp4MoeArgs<'_>,
    logits: &Tensor,
) -> Result<()> {
    fused_routed_moe_concurrent_routed_impl(ctx, args, logits, true)
}

fn fused_routed_moe_concurrent_routed_impl(
    ctx: &CudaContext,
    args: EdgeNvfp4MoeArgs<'_>,
    logits: &Tensor,
    prequantized_input: bool,
) -> Result<()> {
 use apxinf_core::DType;
 use crate::ops::gemm::contracts::{invalid,tensor_storage};
 if ctx.caps().sm!=110 || args.input.dtype()!=DType::F16 || args.input.shape().dims()!=[1,2048] || args.config.experts!=256 || args.config.top_k!=8 || args.intermediate!=512 {return Err(invalid("unsupported fused router geometry"));}
 super::cuda_contracts::validate_aliases(ctx,&[logits,args.input,args.weights.fc1_weight,args.weights.fc1_scales,args.weights.fc1_alpha,args.weights.input_global_scale,args.weights.fc2_weight,args.weights.fc2_scales,args.weights.fc2_alpha,args.weights.down_input_scale],&[args.expert_ids,args.expert_weights,args.output])?;
 let router=tensor_storage(ctx,logits,DType::F16,&[1,256])?;
 let renormalize=args.config.renormalize;
 let mut normalized=normalize_edge_nvfp4(ctx,args)?;
 normalized.storage.push(router.clone());
 launch::edge_nvfp4_routed(ctx, normalized, router, renormalize, prequantized_input)
}

/// Update the FP16 residual and normalize its rounded value for the next mixer.
/// Returns `(fp8_prepared, ab_prepared)`. For a GDN A/B target, the FP16
/// norm remains available to the caller unless both fused outputs are ready.
pub fn routed_moe_finish_norm(
    ctx: &CudaContext,
    args: RoutedMoeAddSharedArgs<'_>,
    weight: &apxinf_core::Tensor,
    normalized: &Tensor,
    epsilon: f32,
    fp8_target: Option<(&Tensor, f32, bool)>,
    gdn_ab_target: Option<(&Tensor, &Tensor, &Tensor, &Tensor)>,
) -> Result<(bool, bool)> {
    use crate::ffi::abi::{moe as abi, status};
    use crate::ops::gemm::contracts::tensor_storage;
    let hidden = args.output.clone();
    let inputs = [args.routed_output, args.shared_output, args.shared_gate_logits, weight];
    let outputs = [
        &hidden,
        normalized,
        fp8_target.map_or(normalized, |(fp8, _, _)| fp8),
    ];
    super::cuda_contracts::validate_aliases(
        ctx,
        &inputs,
        &outputs[..2 + usize::from(fp8_target.is_some())],
    )?;
    let args = super::cuda_contracts::normalize_reduce_shared_residual(ctx, args)?;
    let rows = args.spec.tokens as usize;
    let w = tensor_storage(ctx, weight, DType::F16, &[2048])?;
    let y = tensor_storage(ctx, normalized, DType::F16, &[rows, 2048])?;
    let b = &args.bindings;
    let addresses = b.routed_output as usize | b.shared_output as usize
        | b.output as usize | w.ptr() as usize | y.ptr() as usize;
    let fp8 = fp8_target
        .map(|(out, scale, write_half)| {
            let out = tensor_storage(ctx, out, DType::F8E4M3, &[rows, 2048])?;
            let inv = 1.0 / scale;
            Ok::<_, apxinf_core::Error>((out, scale, inv, write_half))
        })
        .transpose()?;
    let use_finish_norm = ctx.caps().sm == 110
        && (4096..=i32::MAX as usize / 8192).contains(&rows)
        && epsilon == 1.0e-6
        && addresses & 15 == 0;
    let use_fp8 = fp8.as_ref().is_some_and(|(out, scale, inv, _)| {
        *scale > 0.0 && scale.is_finite() && *inv > 0.0 && inv.is_finite()
            && (out.ptr() as usize | b.shared_gate_logits as usize) & 15 == 0
    });
    if !use_finish_norm || (fp8.is_some() && !use_fp8) {
        launch::reduce_shared_residual(ctx, args)?;
        crate::ops::mlp::rms_norm(ctx, &hidden, weight, normalized, epsilon)?;
        return Ok((false, false));
    }
    crate::workspace::validate_capture_target(ctx.device_id(), b.stream as usize)?;
    for buffer in args.storage.iter().chain([&w, &y]) {
        crate::workspace::retain_buffer(buffer);
    }
    if let Some((out, _, inv, write_half)) = fp8 {
        crate::workspace::retain_buffer(&out);
        if let (false, Some((aw, bw, a, b_out)), Some((fp8_tensor, _, _))) =
            (write_half, gdn_ab_target, fp8_target)
        {
            let ab_buffers = || {
                super::cuda_contracts::validate_aliases(
                    ctx,
                    &[inputs[0], inputs[1], inputs[2], weight, aw, bw],
                    &[&hidden, normalized, fp8_tensor, a, b_out],
                ).ok()?;
                // The fused MMA reads checkpoint-order [N,K], unlike GEMM.
                let aw = tensor_storage(ctx, aw, DType::F16, &[32, 2048]).ok()?;
                let bw = tensor_storage(ctx, bw, DType::F16, &[32, 2048]).ok()?;
                let a = tensor_storage(ctx, a, DType::F16, &[rows, 32]).ok()?;
                let b_out = tensor_storage(ctx, b_out, DType::F16, &[rows, 32]).ok()?;
                let addresses = aw.ptr() as usize | bw.ptr() as usize
                    | a.ptr() as usize | b_out.ptr() as usize;
                (addresses & 15 == 0).then_some([aw, bw, a, b_out])
            };
            if let Some([aw, bw, a, b_out]) = ab_buffers() {
                for buffer in [&aw, &bw, &a, &b_out] {
                    crate::workspace::retain_buffer(buffer);
                }
                let code = unsafe {
                    abi::apxinf_moe_finish_norm_fp8_ab_f16(
                        ctx.runtime(), &args.spec, b, w.ptr(), out.ptr(),
                        aw.ptr(), bw.ptr(), a.ptr(), b_out.ptr(), epsilon, inv,
                    )
                };
                // APXINF_STATUS_UNSUPPORTED is returned before any launch.
                const UNSUPPORTED: i32 = 2;
                if code != UNSUPPORTED {
                    status::check(code)?;
                    return Ok((true, true));
                }
            }
        }
        // A GDN with no prepared A/B still needs the FP16 norm.
        let half_out = if write_half || gdn_ab_target.is_some() {
            y.ptr()
        } else {
            std::ptr::null_mut()
        };
        unsafe {
            status::check(abi::apxinf_moe_finish_norm_fp8_f16(
                ctx.runtime(), &args.spec, b, w.ptr(), half_out, out.ptr(), epsilon, inv,
            ))?;
        }
        return Ok((true, false));
    }
    unsafe {
        status::check(abi::apxinf_moe_finish_norm_f16(
            ctx.runtime(), &args.spec, b, w.ptr(), y.ptr(), epsilon,
        ))?;
    }
    Ok((false, false))
}
