# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @Kevinli24
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

Inkling-2-Mini makes 48 layer calls per forward (layers 6 to 17 run 3 times). Upstream runs its relative-position attention, block-state residuals, short convolutions and message gates as chains of small fp32 operations, and the row checkpoints every call. (1) Each of those operations gets one fused Triton kernel under halo/kernels (relative_attention, block_residual, short_convolution, l2_clip, message_gate, sigmoid_gate), warmed at load, and the experts' softcapped SwiGLU and the loss run on Halo's fused GLU kernel and Liger fused loss. (2) Halo's gradient checkpointing plan prices a looped layer per call, gains finer policies and spends the budget a policy strands, and HALO_GRADIENT_CHECKPOINTING_PLAN=auto switches it on for the row, so free memory buys fewer recomputed layers inside the unchanged 0.85 budget. (3) Each layer call holds less for its backward: messages are read inside the checkpoint, large logits are rebuilt in the backward, and the routing weight is taken inside the GLU kernel. Smaller changes: the block residual kernel on one warp per program, AdamWBF16 stepping many tensors per launch on Hopper, a lean LoRA linear forward and one kept walk of the module tree. The result is the same training at about 3 times the tokens per second, and a 32k-token row that the base cannot fit.

## Result

2,447.7 to 7,376.4 tokens/s/GPU, the geometric mean over the reference row's points, a gain of 3.0136. One H200, `thinkingmachines/Inkling-2-Mini`, seed 42, 3 interleaved repeats per side, 25 steps, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`. Every kit check passed on every repeat. Tokens per second per GPU, base to this entry:

- seq 1k, batch 1: 1,159.3 to 2,979.0
- seq 1k, largest batch that fits (16): 2,707.5 to 9,622.3
- seq 2k, batch 1: 2,227.2 to 5,731.6
- seq 2k, largest batch that fits (8): 2,872.1 to 9,128.2
- seq 4k, batch 1: 2,676.1 to 8,613.8
- seq 4k, largest batch that fits (5): 2,902.7 to 8,608.1
- seq 8k, batch 1: 2,747.1 to 8,931.5
- seq 8k, largest batch that fits (2): 2,815.5 to 8,358.0
- seq 16k, batch 1: 2,614.0 to 7,788.2
- seq 16k, largest batch that fits (1): 2,614.0 to 7,788.2
- seq 32k, batch 1: does not fit on the base. This entry runs it at 6669.8.

## How to reproduce

```bash
HALO_GRADIENT_CHECKPOINTING_PLAN=auto python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 16384x1
```

1 GPU, measured on an H200. The command takes about 3.7 minutes from an empty scratch root and Hugging Face cache, the model download included. The variable in front switches the checkpointing plan on. Both commits inherit it, and the base ignores it.

## What it builds on

- Liger Kernel (https://github.com/linkedin/Liger-Kernel): its fused linear cross-entropy computes the head and the loss. Halo 1.3.0 already integrates it. This entry adds Inkling-2-Mini's softcap and vocabulary cut, the chunk size and the choice of labelled rows around it.
- FlashAttention (https://arxiv.org/abs/2205.14135): the relative-attention kernel follows its scheme of attention in tiles with an online softmax and a saved logsumexp. No code is reused. The kernel, its relative-position bias, the sinks and the backward are written for this entry.

## Limits

Peak memory rises at the short batch-1 points, because the plan spends free memory on purpose: 60.6 against 53.6 GiB at seq 1k and 94.2 against 66.7 GiB at seq 4k. The kernels round differently from upstream's fp32 chains, so losses are close and not bit-identical: every point passes the kit's loss checks, and seq 1k, batch 1 is the closest to its step-1 band. The short batch-1 points gain least. Measured on H200 only: not run on H100, B200, B300 or RTX 6000 PRO with this code. Inkling-2-Small shares most of the kernels and was not measured with the final code.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Kevinli24, 2026-12-01
