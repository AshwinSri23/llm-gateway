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
