# Drama 3 streaming speech on one RTX 4070 SUPER

40 requests on an RTX 4070 SUPER (12 GiB), Ryzen 5 7500F (6 cores, 12 threads), 31 GiB usable system memory, Debian 13, NVIDIA 615.71.09. Both services used CPU reference encoding, the Omni audio decoder and overlap vocoder, 44.1 kHz mono PCM, a 768-row context, at most 192 generated frames and one running request. Requests were made over loopback.

Paged used the [SGLang paged-expert branch](https://github.com/pachi-33/sglang/tree/omni/feat/moe-offload), plus a local backport for exact-sized CUDA host allocations (deployed revision cb4f13d6). Eight expert slots per layer, mixed W4A16 safetensors and CUDA Graph disabled. Strata used the Q4_K_M GGUF, eight GPU slots per layer, CPU expert computation on misses in single-step decode, and an eager binary pipe into the Omni audio tower. The integrations have different weight layouts, host memory strategies and tower execution paths. The measured ratios compare these complete configurations.

## Warm streaming requests

Five trials per case, interleaved short → long → reference. Each metric is a separate per-case median. First audible time is the arrival time of the first received chunk with any PCM sample above 128 in absolute signed 16-bit units. RTF is total response time divided by generated audio duration, calculated for each trial before taking the median. At RTF 1, generation wall time equals playback duration.

| Engine | Case | First audible, s (min–max) | Full response, s | Audio, s | RTF | Frame cap reached |
|---|---|---:|---:|---:|---:|---:|
| paged | short | 4.075 (4.061–4.118) | 21.32 | 3.20 | 6.65 | 0/5 |
| paged | long | 4.358 (4.339–4.434) | 47.44 | 8.92 | 5.81 | 3/5 |
| paged | ref | 8.640 (8.618–8.686) | 27.16 | 3.34 | 8.12 | 0/5 |
| strata | short | 0.415 (0.394–0.419) | 2.43 | 3.30 | 0.74 | 0/5 |
| strata | long | 0.510 (0.490–0.785) | 6.10 | 8.92 | 0.68 | 4/5 |
| strata | ref | 2.617 (2.602–2.649) | 4.65 | 3.25 | 1.42 | 0/5 |

Short and reference text: “你好，今天我们来测试语音合成。” Long text: “清晨的风吹过站台，我把车票放进口袋，又看了一眼远处的钟。” Reference cases included the same 8.9 s WAV bytes in each request. First-reference and warm reference are measured separately. Reaching 192 frames may truncate a line. The streaming endpoint does not send a finish reason in PCM mode. Sampling is stochastic, so generations differ in length.

## Startup, reference encoding, two arrivals and memory

| Metric | Paged Experts | Strata |
|---|---:|---:|
| Start command to model-list readiness, s | 99.65 | 67.15 |
| First short request after readiness, first audible, s | 7.53 | 2.14 |
| First use of reference, first audible, s | 13.81 | 7.14 |
| Non-streaming short WAV, full response, s | 21.75 | 2.36 |
| Two simultaneous arrivals, first audio of later-served request, s | 24.11 | 2.79 |
| Two simultaneous arrivals, both complete, s | 41.41 | 4.73 |
| Observed peak whole-GPU usage, GiB | 7.14 | 10.67 |
| Observed peak service cgroup memory.current, GiB | 28.00 | 28.80 |
| Observed peak service cgroup swap, GiB | 3.61 | 4.00 |

Startup, first use, WAV and burst were measured once per configuration. Service restart does not clear the OS file cache. GPU and cgroup counters were sampled during requests at roughly 0.2 s intervals plus sampler overhead; the GPU counter covers the entire card and cgroup memory includes file cache. Neither is an allocation high-water mark. The baseline was tested first. Voice quality, larger concurrency and other GPUs were outside this run.

[Raw per-request readings](result.jsonl) · [Setup and model files](README.md)
