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

Inkling-2-Mini makes 48 layer calls per forward (layers 6 to 17 run 3 times). Upstream runs its small operations as chains of fp32 steps, and the row checkpoints every call. This entry changes five things. The manifest's `description` states each in full.

1. **Fused kernels.** Relative-position attention, block-state residuals, short convolutions and message gates each get one fused Triton kernel under `halo/kernels`. The experts' softcapped SwiGLU and the loss run on Halo's fused GLU kernel and Liger fused loss.
2. **A checkpointing plan that spends free memory.** Halo's gradient checkpointing plan prices a looped layer per call and gains finer policies, so free memory buys fewer recomputed layers.
3. **Less held per layer call.** Messages are read inside the checkpoint, large logits are rebuilt in the backward, and the routing weight is taken inside the GLU kernel.
4. **Steps replayed from CUDA graphs.** Where the plan leaves no layer checkpointed, the backbone forward and backward are recorded as two CUDA graphs and replayed while the batch shape repeats (`halo/models/training_step_graph.py`). The loss stays eager between the two, and a replayed step's losses and gradients are bit for bit the eager step's.
5. **Direct kernel launch.** A compiled Triton kernel is launched without Triton's per-call bookkeeping (`halo/kernels/fast_launch.py`).

The result is the same training at about 3.46 times the tokens per second, and a 32k-token row that the base cannot fit.

## Result

2,435.2 to 8,438.7 tokens/s/GPU, the geometric mean over the reference row's points, a gain of 3.4653. One H200, `thinkingmachines/Inkling-2-Mini`, seed 42, 3 interleaved repeats per side, 25 steps, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`. Every kit check passed on every repeat. Tokens per second per GPU, base to this entry:

- seq 1k, batch 1: 1,152.6 to 6,022.5
- seq 1k, largest batch that fits (16): 2,696.8 to 9,865.3
- seq 2k, batch 1: 2,213.2 to 7,623.9
- seq 2k, largest batch that fits (8): 2,855.6 to 9,322.7
- seq 4k, batch 1: 2,664.4 to 9,123.7
- seq 4k, largest batch that fits (5): 2,888.7 to 8,767.6
- seq 8k, batch 1: 2,730.5 to 9,261.8
- seq 8k, largest batch that fits (2): 2,803.3 to 8,593.8
- seq 16k, batch 1: 2,602.6 to 8,071.4
- seq 16k, largest batch that fits (1): 2,602.6 to 8,071.4
- seq 32k, batch 1: does not fit on the base. This entry runs it at 6747.2.

## How to reproduce

```bash
HALO_GRADIENT_CHECKPOINTING_PLAN=auto HALO_GRADIENT_CHECKPOINTING_PLAN_BUDGET=0.93 HALO_TRAINING_STEP_GRAPH=auto python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x1
```

1 GPU, measured on an H200. The command takes about 2.8 minutes from an empty scratch root and Hugging Face cache, the model download included. The three variables in front switch the checkpointing plan on, set the share of device memory it may fill and switch the training step graph on. Both commits inherit them, and the base ignores them.

## What it builds on

- Liger Kernel (https://github.com/linkedin/Liger-Kernel): its fused linear cross-entropy computes the head and the loss. Halo 1.3.0 already integrates it. This entry adds Inkling-2-Mini's softcap and vocabulary cut, the chunk size and the choice of labelled rows around it.
- FlashAttention (https://arxiv.org/abs/2205.14135): the relative-attention kernel follows its scheme of attention in tiles with an online softmax and a saved logsumexp. No code is reused. The kernel, its relative-position bias, the sinks and the backward are written for this entry.
- CUDA Graphs through PyTorch's torch.cuda.graph (https://docs.pytorch.org/docs/stable/notes/cuda.html): the training step graph records the backbone forward and backward with it and replays them. Capturing a backward pass, keeping the loss eager between the two graphs and the bit-for-bit replay are written for this entry.
- An earlier opt-inkling entry (https://huggingface.co/spaces/abhinandanbuilds/halo-opt-inkling-writeup): the idea of replaying training steps from CUDA graphs. No code is reused.

## Limits

- Peak memory rises at the batch-1 points up to seq 8k, because the plan spends free memory on purpose: 60.6 against 53.6 GiB at seq 1k, 94.2 against 66.7 GiB at seq 4k and 121.2 against 84.2 GiB at seq 8k. The peak reaches 121.2 GiB of the card's 140.
- The 0.93 memory share is for a run whose every step has one shape, as the row's do.
- The step graph applies only to a run on one GPU with no layer checkpointed, no active dropout, no hook inside the backbone or on its trained weights and no gradient accumulation: here the batch-1 points at seq 1k, seq 2k, seq 4k. Any other batch shape runs eagerly.
- Near a memory threshold the plan can differ between launches of one point, as one repeat of three did at seq 8k, batch 1 and at seq 32k, batch 1. The mean loss the kit records then differed by at most 0.0002 between repeats.
- The kernels round differently from upstream's fp32 chains, so losses are close to the base's and not bit-identical. Every point passes the kit's loss checks, and seq 1k, batch 1 is the closest to its step-1 band.
- Measured on H200 only: not run on H100, B200, B300 or RTX 6000 PRO with this code. Inkling-2-Small shares most of the kernels and was not measured with the final code.

The manifest's `limitations` field states each of these in full.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Kevinli24, 2026-12-01
