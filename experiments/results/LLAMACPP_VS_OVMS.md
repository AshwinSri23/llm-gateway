# Gemma 4 26B-A4B on llama.cpp vs OpenVINO Model Server (same machine, same gateway)

Intel Core Ultra 7 258V (Arc 140V iGPU, 32 GB LPDDR5X, 136.5 GB/s theoretical), 2026-10-05. The same mixture-of-experts
model in each runtime's 4-bit format: OpenVINO INT4 (Intel's build) and GGUF q4_0 (Google's quantization-aware build).
llama.cpp build c34b92235, served with `llama-server -ngl 99 -c 65536 -np 1 --jinja -fa auto`. Server-level numbers
come from the same scripts and the same gateway as `STACK_METRICS.md`; only the gateway's backend URL changed.

## Raw speed (llama-bench, 3 repetitions)
| | decode (tok/s) | prompt 512 tokens (tok/s) | prompt 4096 tokens (tok/s) |
|---|---|---|---|
| llama.cpp SYCL | 17.7 | 145 | 128 |
| llama.cpp Vulkan | 14.1 | 252 | 82 |

SYCL is the better llama.cpp backend here for agent-sized prompts and for decode, so it was used for serving.

## Served through the gateway
| | OVMS (OpenVINO) | llama.cpp (SYCL) | OVMS advantage |
|---|---|---|---|
| Decode | 30.3 tok/s | 17.5 tok/s | 1.7x |
| DRAM read per token | 2.51 GB | 2.50 GB | same work |
| DRAM bandwidth while decoding | 76 GB/s (56% of peak) | 43.5 GB/s (32% of peak) | 1.75x |
| Real agent prompt read cold (13-14k tokens) | 27.9 s | 130.8 s | 4.7x |
| Same prompt again (cached) | 0.43 s | **0.19 s** | llama.cpp 2.3x faster |
| Recorded 21-request agent session | 36.3 s | 129.1 s | 3.6x |
| Session: first turn / median agent turn start | 9.8 s / 0.56 s | 53.8 s / 1.42 s | |

## What the numbers say
- **Both runtimes read the same 2.5 GB per token**; OpenVINO's kernels stream it through the memory bus 1.75x faster.
  Decode is memory-bound, so that ratio is almost exactly the decode ratio (1.73x).
- **Prompt reading is the bigger gap (4-6x)** and dominates agent workloads; llama.cpp's Vulkan backend also slows
  sharply at longer prompts (252 -> 82 tok/s from 512 to 4096 tokens).
- **llama.cpp's cache reuse is excellent** (0.19 s for a repeated 13k-token prompt), but with one slot, requests with
  different prompts (agent turns vs side calls) partly evict each other, which shows in the 1-3.5 s turn starts.
- On this Intel iGPU, OpenVINO is the right default; llama.cpp is the portable path for other hardware. The gateway
  ran both without code changes (one config line).

## Why llama.cpp decodes slower here: controlled tests (llama-bench tg128, SYCL, 3 reps)
| run | decode (tok/s) |
|---|---|
| Gemma MoE q4_0, default (dense weights reordered, SYCL graphs off) | 17.72 |
| Gemma MoE, reorder disabled (`GGML_SYCL_DISABLE_OPT=1`) | 8.09 (2.2x slower) |
| Gemma MoE, SYCL graphs enabled (`GGML_SYCL_DISABLE_GRAPH=0`) | 17.66 (no change) |
| Dense control: Qwen3-8B Q4_K_M, default | 19.30 |
| Dense control: Qwen3-8B Q4_K_M, reorder disabled | 11.52 |

- **Weight layout matters a lot:** without the SYCL backend's weight "reorder", decode is 2.2x slower.
- **Launch overhead is not the bottleneck:** SYCL graphs (which cut per-kernel launch cost) change nothing.
- **The MoE path is the problem:** the dense 8B model reaches roughly 90 GB/s (~65-70% of peak, estimated from its
  ~4.7 GB of weights read per token) on the same backend, versus 43.5 GB/s (32%) measured for the MoE.
- **Source (verified):** in the build used (c34b92235), `should_reorder_tensor()` only reorders `GGML_OP_MUL_MAT`, and
  the fused MoE decode kernel (`ggml_sycl_mul_mat_id_mmvq_fused`) refuses reordered weights, so expert weights stay
  in the plain q4_0 layout. Upstream has since added expert reordering (`opt_for_reorder_id`, PR #24452), but only
  for Q4_K/Q5_K/Q6_K; Q4_0 experts are still not reordered as of upstream 7049ff0cb.
- **Estimate (not measured per kernel):** if Gemma's dense weights (~62% of bytes per token) run as efficiently as the
  dense control, the expert kernel accounts for ~70% of decode time at roughly 24 GB/s. If expert weights reached the
  dense path's efficiency, decode could approach ~35 tok/s. A per-kernel profile would confirm this.
