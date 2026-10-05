# What each technique contributes (measured)

Live stack, 2026-10-05: Gemma 4 26B-A4B (INT4) on OpenVINO Model Server, Intel Core Ultra 7 258V (Arc 140V iGPU,
32 GB LPDDR5X), behind this gateway. Agent prompts are real Hermes Agent requests captured by the gateway (system
prompt + 18 or 19 tool schemas, 11-14k tokens). Each row switches one technique off and on; everything else stays
the same. Raw data: `stack/*.json`, `cache_layout.json`, `restart_check*.json`; scripts in `experiments/`.

| technique | without | with | effect |
|---|---|---|---|
| **Prefix caching** (server) - agent turn whose prompt was seen before | 27.9 s to first token | 0.43 s | **66x** |
| **Cache-aware prompt layout** (gateway) - turn after a memory note changed | 17.1 s | 1.19 s | **14x** |
| **Cache-aware prompt layout** (gateway) - turn after the date changed | 16.6 s | 0.58 s | **29x** |
| **Warm-up** (server) - first turn of a new session | 20.7 s | 0.47 s | **44x** |
| **Thinking off by default** - short question, time to answer | 2.88 s | 0.28 s | **10x** |
| **Thinking off by default** - multi-step question, total time | 18.8 s (557 tokens) | 4.8 s (144 tokens) | **3.9x** |
| **Interactive-first queue** (gateway) - short user request behind two long background ones | 19.1 s | 9.2 s | **2.1x** |
| **Waiting out restarts** (gateway) - requests every 2 s across a model-server restart | 13 of 42 failed | 0 of 37 failed | **no failures** |
| **Gateway cost** - time to first token, same tiny warm request, direct vs through the gateway | 103.5 ms | 105.0 ms | **+1.5 ms** |

End to end, the recorded 21-request agent session replays in **36.3 s** with no errors; after the first turn
(9.8 s, cold), agent turns start in **0.56 s** (median). The same session took 275 s on the original llama.cpp setup
(Gemma 12B, 2026-10-01; different model and runtime, so this is context rather than a controlled comparison).

## Decode and memory bandwidth (measured with the memory controller's counters)
| | value |
|---|---|
| Decode speed | 30.3 tok/s |
| DRAM read per generated token | 2.51 GB (the MoE reads ~3.8B of its 26B parameters per token) |
| DRAM read bandwidth while decoding | 76 GB/s = 56% of the 136.5 GB/s theoretical peak |

For comparison, the dense Qwen3-8B reached about 75% of peak (estimated from its weight size, not measured with
counters), so the MoE trades kernel efficiency for reading fewer bytes per token.

## How each number was taken
- **Prefix caching:** the real 14,081-token Discord-session prompt with a unique tag at the start (nothing cached),
  then the identical request twice; median of 3 rounds (`stack_metrics prefix-cache`).
- **Prompt layout:** the real CLI prompt (10.7k tokens) with one memory note added or the date changed, sent with
  and without the gateway's rewrite; median of 2 rounds (`cache_layout.py`). Tool-selection accuracy was 13/14 both
  ways.
- **Warm-up:** a new-session turn (same stable prompt, new date line) right after the warm-up loaded the prompt,
  versus the same turn with the stable prompt made uncached (`stack_metrics first-turn [--cold]`).
- **Thinking:** logical models `default` (off) and `think` (on); median of 3 rounds (`stack_metrics thinking`).
- **Queue:** one 300-token background request running, a second queued, then a 16-token user request; background
  sent as low priority vs as normal priority (plain arrival order). The user request still waits for the request
  already running: nothing is cancelled (`stack_metrics queue`).
- **Restarts:** a request every 2 s for 90-100 s, the model server restarted 10 s in; once sent directly to OVMS,
  once through the gateway (`restart_check.py`).
- **Gateway cost:** 30 alternating tiny requests on a warm prompt; the gateway's own processing was 0.10 ms at p50
  and 0.11 ms at p99 (`stack_metrics overhead`).
- **Bandwidth:** `perf` sampling `uncore_imc_free_running/data_read` every 100 ms during three 400-token
  generations, decode window only, idle traffic subtracted (`stack_metrics bandwidth`).

## Caveats found while measuring
- **The warm-up goes stale** when the agent's stable prompt changes. Renaming the model in Hermes made it add a
  tool-use guidance block, and the saved prefix no longer matched (no gain) until it was re-captured. Fixed since:
  the gateway now keeps the warm-up set current from live traffic (`gateway/warmup.py`); after a restart a new
  session's first turn took 1.7 s.
- **The 4 GB prefix cache holds roughly 75k tokens** of Gemma's cache data. Heavy traffic evicts older prefixes,
  including a warmed one, so a long gap filled with other sessions can make a turn cold again.
- **Thinking turns never reuse the cache:** Gemma's template puts the thinking switch at the top of the prompt.
