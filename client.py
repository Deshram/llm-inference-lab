
import httpx
import time

URL = "http://localhost:8000/v1/chat/completions"

payload = {
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "messages": [
        {
            "role": "user",
            "content": "Explain how an LLM inference server works."
        }
    ],
    "temperature": 0,
    "max_tokens": 100,
    "stream": True,
}

start = time.perf_counter()
first_token_time = None

with httpx.Client(timeout=120) as client:
    with client.stream("POST", URL, json=payload) as response:
        response.raise_for_status()

        for line in response.iter_lines():
            if not line.startswith("data: "):
                continue

            data = line[6:]

            if data == "[DONE]":
                break

            import json
            chunk = json.loads(data)

            content = chunk["choices"][0]["delta"].get("content")

            if content:
                now = time.perf_counter()

                if first_token_time is None:
                    first_token_time = now
                    print(
                        f"\nTTFT: {(now - start) * 1000:.2f} ms\n"
                    )

                print(content, end="", flush=True)

end = time.perf_counter()

print(f"\n\nTotal latency: {(end - start) * 1000:.2f} ms")
