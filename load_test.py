
import asyncio
import argparse
import csv
import json
import time
import statistics
from pathlib import Path

import httpx

URL = "http://localhost:8000/v1/chat/completions"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

PROMPTS = [
    "Explain how a database index works.",
    "What is the difference between TCP and UDP?",
    "Explain the transformer attention mechanism.",
    "How does a load balancer distribute requests?",
    "What is the purpose of a Kubernetes pod?",
    "Explain how Redis caching works.",
    "What happens during an HTTP request?",
    "Describe the difference between CPU and GPU execution.",
]


def create_payload(request_id):
    return {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": PROMPTS[request_id % len(PROMPTS)],
            }
        ],
        "temperature": 0,
        "max_tokens": 128,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


async def run_request(client, request_id):
    start = time.perf_counter()
    first_chunk_time = None
    chunk_times = []
    output_text = []
    output_tokens = None
    error = None

    try:
        payload = create_payload(request_id)

        async with client.stream(
            "POST", URL, json=payload
        ) as response:
            response.raise_for_status()

            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue

                data = line[6:]

                if data == "[DONE]":
                    break

                chunk = json.loads(data)

                # Capture usage from the final usage chunk.
                usage = chunk.get("usage")
                if usage and usage.get("completion_tokens") is not None:
                    output_tokens = usage["completion_tokens"]

                choices = chunk.get("choices", [])
                if not choices:
                    continue

                content = choices[0].get("delta", {}).get("content")

                if content:
                    now = time.perf_counter()

                    if first_chunk_time is None:
                        first_chunk_time = now

                    chunk_times.append(now)
                    output_text.append(content)

    except Exception as exc:
        error = str(exc)

    end = time.perf_counter()

    ttft = (
        (first_chunk_time - start) * 1000
        if first_chunk_time else None
    )

    total_latency = (end - start) * 1000

    # Inter-chunk latency, not guaranteed token-level ITL.
    itls = [
        (chunk_times[i] - chunk_times[i - 1]) * 1000
        for i in range(1, len(chunk_times))
    ]

    generation_time = (
        end - first_chunk_time
        if first_chunk_time else None
    )

    output_tps = (
        output_tokens / generation_time
        if output_tokens is not None
        and generation_time and generation_time > 0
        else None
    )

    return {
        "request_id": request_id,
        "ttft_ms": ttft,
        "itl_mean_ms": statistics.mean(itls) if itls else None,
        "itl_p50_ms": statistics.median(itls) if itls else None,
        "total_latency_ms": total_latency,
        "output_tokens": output_tokens,
        "output_tps": output_tps,
        "stream_chunks": len(chunk_times),
        "error": error,
    }


async def benchmark(concurrency, total_requests):
    semaphore = asyncio.Semaphore(concurrency)

    limits = httpx.Limits(
        max_connections=concurrency,
        max_keepalive_connections=concurrency,
    )

    async with httpx.AsyncClient(
        timeout=180,
        limits=limits,
    ) as client:

        async def bounded_request(request_id):
            async with semaphore:
                return await run_request(client, request_id)

        benchmark_start = time.perf_counter()

        results = await asyncio.gather(
            *[
                bounded_request(i)
                for i in range(total_requests)
            ]
        )

        benchmark_end = time.perf_counter()

    duration = benchmark_end - benchmark_start

    successful = [
        r for r in results if r["error"] is None
    ]

    def percentile(values, p):
        if not values:
            return None
        return statistics.quantiles(
            values, n=100
        )[p - 1] if len(values) >= 2 else values[0]

    ttfts = [
        r["ttft_ms"] for r in successful
        if r["ttft_ms"] is not None
    ]

    latencies = [
        r["total_latency_ms"] for r in successful
    ]

    total_tokens = sum(
        r["output_tokens"] or 0 for r in successful
    )

    summary = {
        "concurrency": concurrency,
        "requests": total_requests,
        "successful": len(successful),
        "failed": total_requests - len(successful),
        "duration_s": duration,
        "ttft_p50_ms": statistics.median(ttfts) if ttfts else None,
        "ttft_p95_ms": percentile(ttfts, 95),
        "latency_p50_ms": statistics.median(latencies) if latencies else None,
        "latency_p95_ms": percentile(latencies, 95),
        "total_output_tokens": total_tokens,
        "aggregate_tokens_per_sec": total_tokens / duration,
    }

    Path("results").mkdir(exist_ok=True)

    filename = f"results/concurrency_{concurrency}.csv"

    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    return summary


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--requests", type=int, default=64)
    args = parser.parse_args()

    print(
        f"\nRunning {args.requests} requests "
        f"at concurrency {args.concurrency}\n"
    )

    summary = await benchmark(
        args.concurrency,
        args.requests,
    )

    for key, value in summary.items():
        print(f"{key}: {value}")

    Path("results").mkdir(exist_ok=True)

    summary_file = Path("results/summary.csv")
    write_header = not summary_file.exists()

    with open(summary_file, "a", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=summary.keys()
        )
        if write_header:
            writer.writeheader()
        writer.writerow(summary)


if __name__ == "__main__":
    asyncio.run(main())
