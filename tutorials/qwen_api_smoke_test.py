"""Smoke test for a self-hosted Qwen vLLM endpoint using Promptolution's APILLM."""

import argparse

from promptolution.llms import APILLM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--api-key", default="EMPTY")
    args = parser.parse_args()

    llm = APILLM(
        api_url=args.api_url,
        model_id=args.model_id,
        api_key=args.api_key,
        max_tokens=32,
        max_concurrent_calls=2,
        call_kwargs={"temperature": 0.0, "top_p": 1.0},
    )

    outputs = llm.get_response(
        ["Reply with only the word READY."],
        ["You are a helpful assistant."],
    )

    print(outputs[0])


if __name__ == "__main__":
    main()
