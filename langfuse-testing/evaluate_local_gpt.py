
import os
import time
from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client
from langfuse.openai import OpenAI

langfuse = get_client()

print("Langfuse connected:", langfuse.auth_check(), flush=True)

ollama = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    timeout=120.0,
    max_retries=0
)

MODEL = "qwen3:8b"
DATASET = "abc"

print("Fetching dataset...", flush=True)
dataset = langfuse.get_dataset(DATASET)
print(f"Dataset fetched: {len(dataset.items)} items", flush=True)


def test_model(*, item, **kwargs):
    print(f"\nTesting: {str(item.input)[:100]}", flush=True)

    start = time.time()

    response = ollama.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": str(item.input)}
        ],
        temperature=0,
        max_tokens=256
    )

    answer = response.choices[0].message.content

    print(f"Completed in {time.time() - start:.2f}s", flush=True)
    print(f"Answer: {answer}", flush=True)

    return answer


print("\nStarting experiment...", flush=True)

result = dataset.run_experiment(
    name=f"first-test-{MODEL}",
    task=test_model,
    max_concurrency=1
)

print("\nExperiment complete!", flush=True)
print(result.format())

langfuse.flush()
