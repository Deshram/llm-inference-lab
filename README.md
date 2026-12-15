# Local LLM Inference Benchmark Lab

A hands-on inference engineering experiment using vLLM, Qwen2.5-0.5B-Instruct, and an NVIDIA RTX 4060 Laptop GPU.

The goal is to serve a local LLM through an OpenAI-compatible HTTP endpoint, build an asynchronous load tester, and measure the trade-off between latency and throughput at different concurrency levels.

## 1. Hardware and software

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| GPU memory | 8 GB |
| OS | Ubuntu 22.04 on WSL2 |
| Python | 3.12 |
| vLLM | 0.8.5 |
| PyTorch | 2.6.0+cu124 |
| CUDA runtime | 12.4 |
| Model | Qwen/Qwen2.5-0.5B-Instruct |

## 2. Serving the model

The model was served locally using vLLM.

```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct \
    --dtype half \
    --max-model-len 2048 \
    --gpu-memory-utilization 0.75 \
    --host 0.0.0.0 \
    --port 8000
```

The server exposes an OpenAI-compatible endpoint:

```text
http://localhost:8000/v1/chat/completions
```

The endpoint was tested using both `curl` and a Python HTTP client. Streaming responses were used for latency measurements.

## 3. Load testing methodology

The load tester uses Python `asyncio` and `httpx`.

Each request:
- Sends a streaming chat completion request.
- Uses temperature 0.
- Requests a maximum of 128 output tokens.
- Captures the first nonempty text chunk.
- Records timestamps for subsequent nonempty text chunks.
- Reads completion token usage from the final usage chunk.

The benchmark was executed with 64 total requests at each concurrency level:

```bash
python load_test.py --concurrency 1 --requests 64
python load_test.py --concurrency 4 --requests 64
python load_test.py --concurrency 16 --requests 64
python load_test.py --concurrency 64 --requests 64
```

### Metrics collected

| Metric | Meaning |
|---|---|
| TTFT | Time from request start to first nonempty streamed text chunk |
| Inter-chunk latency | Time between successive nonempty SSE text chunks |
| Total latency | Time from request start until response stream completion |
| Per-request output TPS | Completion tokens divided by time from first text chunk to stream completion |
| Aggregate throughput | Total output tokens divided by total benchmark duration |

**Measurement caveat:** TTFT is an approximation of time to first token because it measures the first nonempty text chunk, not the precise arrival of the first generated token. Similarly, SSE chunks are not guaranteed to contain exactly one token, so inter-chunk latency is not true token-level ITL.

Aggregate throughput is the most useful throughput measure in this experiment. Per-request output TPS includes stream completion and client-side overhead.

## 4. Benchmark results: fixed prompt

The initial experiment used the same prompt for every request.

All 64 requests completed successfully at every concurrency level.

| Concurrency | Successful | Failed | TTFT p50 (ms) | TTFT p95 (ms) | Latency p50 (ms) | Latency p95 (ms) | Aggregate throughput (tok/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 0 | 20.25 | 30.91 | 1218.09 | 1538.46 | 96.52 |
| 4 | 64 | 0 | 37.02 | 224.56 | 1615.33 | 2014.87 | 312.78 |
| 16 | 64 | 0 | 145.61 | 398.87 | 1889.14 | 2042.43 | 1091.37 |
| 64 | 64 | 0 | 586.81 | 591.14 | 3338.53 | 3343.91 | 2424.77 |

Every request generated exactly 128 output tokens, resulting in 8,192 output tokens per benchmark.

### Observations

As concurrency increased:
- Aggregate throughput increased substantially.
- TTFT increased from approximately 20 ms to 587 ms.
- Median total latency increased from approximately 1.22 seconds to 3.34 seconds.
- No requests failed.

At concurrency 64, aggregate throughput was approximately 25 times the concurrency-1 throughput.

This demonstrates the latency-throughput trade-off: more concurrent requests improved overall GPU serving throughput, while individual requests experienced longer waits.

## 5. Varied-prompt experiment

A second experiment used eight different prompts, selected cyclically using the request ID.

This reduced the reliance on a single identical prompt, although prompts were still repeated across requests.

Latest concurrency-64 result:

| Metric | Result |
|---|---:|
| Requests | 64 |
| Successful | 64 |
| Failed | 0 |
| TTFT p50 | 745.90 ms |
| TTFT p95 | 746.38 ms |
| Latency p50 | 2744.73 ms |
| Latency p95 | 2747.79 ms |
| Total output tokens | 8192 |
| Aggregate throughput | 2935.97 tok/s |

This run achieved approximately 2,936 output tokens/sec.

The varied-prompt run also showed a 99.0% prefix cache hit rate in the vLLM logs. The eight prompts were still repeated, and therefore this was not a fully unique-prompt workload.

The result should not be interpreted as proof that prompt diversity improves throughput. Different prompt lengths, cache behavior, and run-to-run variation can all influence the result.

## 6. GPU telemetry

GPU telemetry was collected using:

```bash
nvidia-smi dmon -s pucm -d 1
```

During the varied-prompt concurrency-64 run, the observed GPU metrics included:

| Metric | Observed value |
|---|---:|
| GPU utilization (SM) | 83–84% |
| Memory-controller utilization | 79–81% |
| Power consumption | Up to 63 W |
| GPU temperature | Up to 66°C |
| GPU clock | Approximately 2505 MHz |

The GPU became substantially more active during the benchmark compared with idle periods.

These measurements do not establish that the GPU reached its maximum capacity. The memory-controller utilization is not the same as VRAM capacity utilization.

## 7. What the vLLM logs showed

During the varied-prompt concurrency-64 run:

```text
Avg prompt throughput: 237.5 tokens/s
Avg generation throughput: 659.1 tokens/s
Running: 64 reqs
Waiting: 0 reqs
GPU KV cache usage: 3.3%
Prefix cache hit rate: 99.0%
```

Observations:

- vLLM reported 64 running requests at that snapshot.
- No requests were waiting at that instant.
- GPU KV cache usage was only 3.3%.
- Prefix cache hit rate remained high.

The subsequent log entries showed zero running requests after the workload completed.

The vLLM throughput values are interval-based server metrics. They should not be directly compared with the benchmark's aggregate throughput because their measurement windows differ.

## 8. Did the server fall over?

No failure point was reached in the tested experiments.

At concurrency 64:
- All 64 requests completed successfully.
- No request failures were recorded.
- No OOM error was observed in the supplied logs.
- No KV cache exhaustion was observed.
- No request preemption was reported in the supplied logs.

The experiments demonstrate increasing latency under higher concurrency, but they do not establish the server's maximum serving capacity.

A higher-concurrency stress test and more detailed server monitoring would be needed to identify the actual saturation or failure point.

## 9. Project structure

```text
llm-inference-lab/
├── README.md
├── client.py
├── load_test.py
├── results/
│   ├── summary.csv
│   ├── concurrency_1.csv
│   ├── concurrency_4.csv
│   ├── concurrency_16.csv
│   └── concurrency_64.csv
└── requirements.txt
```

## 10. Key learnings

This experiment provided practical exposure to:

- Serving an LLM through vLLM.
- OpenAI-compatible inference APIs.
- Streaming generation and latency measurement.
- Asynchronous concurrent HTTP requests.
- TTFT, inter-chunk latency, and aggregate throughput.
- GPU utilization and memory monitoring.
- vLLM scheduler and KV cache metrics.
- The trade-off between per-request latency and aggregate throughput.

**Next experiment:** Investigate why these performance curves look the way they do by studying continuous batching and KV cache behavior, then changing serving configuration flags and measuring their effects.