"""Call the Chat Completions REST API and report token usage and estimated USD cost.

Install dependencies with: python -m pip install requests python-dotenv
Set OPENAI_API_KEY in your environment or in a .env file next to this script.
"""

import argparse
import json
import os
import sys
from decimal import Decimal
from pathlib import Path

# Standard USD per million tokens (uncached input, cached input, output).
# Checked 2026-11-27 against https://developers.openai.com/api/docs/pricing
RATES = {
    "gpt-6-luna": ("0.10", "0.01", "0.50"),
    "gpt-5.4-nano": ("0.20", "0.02", "1.25"),
    "gpt-5.4-mini": ("0.75", "0.075", "4.50"),
}
CHAT_COMPLETIONS_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_MODEL = "gpt-6-luna"


def analyze_usage(completion, requested_model):
    """Calculate the cost from the API's usage counts, when available."""
    usage = completion.get("usage")
    if usage is None:
        return None

    input_tokens = usage["prompt_tokens"]
    output_tokens = usage["completion_tokens"]
    prompt_details = usage.get("prompt_tokens_details") or {}
    cached = prompt_details.get("cached_tokens") or 0
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    uncached = input_tokens - cached
    report = {
        "input_tokens": input_tokens,
        "cached_input_tokens": cached,
        "uncached_input_tokens": uncached,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning,
        "total_tokens": usage["total_tokens"],
        "estimated_cost_usd": None,
    }

    if completion.get("service_tier") not in (None, "default"):
        return report
    accepted_models = (requested_model,)
    if requested_model.startswith("gpt-5.4-"):
        accepted_models += (f"{requested_model}-2026-03-17",)
    if completion.get("model") not in accepted_models:
        return report

    input_rate, cached_rate, output_rate = map(Decimal, RATES[requested_model])
    cache_write_premium = Decimal("0")
    if requested_model == "gpt-6-luna":
        if input_tokens > 272_000:
            input_rate *= 2
            cached_rate *= 2
            output_rate *= Decimal("1.5")

        cache_writes = prompt_details.get("cache_write_tokens") or 0
        # Uncached input already includes tokens written to the 30-minute cache.
        cache_write_premium = cache_writes * input_rate * Decimal("0.25")

    # The output count already includes reasoning tokens.
    cost = (
        uncached * input_rate
        + cached * cached_rate
        + output_tokens * output_rate
        + cache_write_premium
    ) / 1_000_000
    report["estimated_cost_usd"] = f"{cost:.9f}"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", help="Text prompt to send to OpenAI")
    parser.add_argument("--model", choices=RATES, default=DEFAULT_MODEL)
    parser.add_argument("--max-output-tokens", type=int, default=512)
    parser.add_argument("--json", action="store_true", help="Print a JSON report")
    parser.add_argument("--save", metavar="FILE", help="Save the prompt and result as JSON")
    args = parser.parse_args()

    if not args.prompt.strip():
        parser.error("provide a non-empty prompt")
    if args.max_output_tokens < 1:
        parser.error("--max-output-tokens must be positive")
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    env_file = Path(__file__).resolve().with_name(".env")
    if not api_key and env_file.is_file():
        try:
            from dotenv import dotenv_values
        except ImportError:
            parser.exit(1, "Install .env support with python -m pip install python-dotenv\n")
        try:
            config = dotenv_values(env_file, encoding="utf-8-sig", interpolate=False)
        except (OSError, UnicodeError):
            parser.exit(1, "Could not read the .env file as UTF-8.\n")
        api_key = (config.get("OPENAI_API_KEY") or "").strip()
    if not api_key:
        parser.error("set OPENAI_API_KEY in your environment or in a .env file next to this script")

    try:
        import requests
    except ImportError:
        parser.exit(1, "Install the HTTP client with python -m pip install requests\n")

    try:
        response = requests.post(
            CHAT_COMPLETIONS_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": args.model,
                "messages": [{"role": "user", "content": args.prompt}],
                "max_completion_tokens": args.max_output_tokens,
                "service_tier": "default",
            },
            timeout=60,
            allow_redirects=False,
        )
    except requests.RequestException:
        parser.exit(1, "Could not send the request to OpenAI or the request timed out.\n")

    if not 200 <= response.status_code < 300:
        parser.exit(1, f"OpenAI request failed with HTTP {response.status_code}.\n")

    try:
        completion = response.json()
    except requests.exceptions.JSONDecodeError:
        parser.exit(1, "OpenAI returned a response that could not be parsed as JSON.\n")

    choices = completion.get("choices") or []
    choice = choices[0] if choices else {}
    message = choice.get("message") or {}
    reply = message.get("content") or message.get("refusal")
    finish_reason = choice.get("finish_reason")
    model = completion.get("model")
    usage = analyze_usage(completion, args.model)

    if args.json or args.save:
        report = {
            "model": model,
            "completion_id": completion.get("id"),
            "service_tier": completion.get("service_tier"),
            "finish_reason": finish_reason,
            "reply": reply,
            "usage": usage,
        }
        if args.save:
            saved_report = {"prompt": args.prompt, **report}
            try:
                with open(args.save, "x", encoding="utf-8") as file:
                    file.write(json.dumps(saved_report, ensure_ascii=False, indent=2) + "\n")
            except OSError as error:
                parser.exit(1, f"Could not save the result: {error}\n")

        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0

    if reply:
        print(reply)
    print(f"\nModel: {model} | Finish reason: {finish_reason}", file=sys.stderr)
    if usage is None:
        print("The response did not include token usage or a cost estimate.", file=sys.stderr)
        return 0

    print(
        f"Input: {usage['input_tokens']:,} "
        f"({usage['cached_input_tokens']:,} cached, {usage['uncached_input_tokens']:,} uncached)\n"
        f"Output: {usage['output_tokens']:,} | Total: {usage['total_tokens']:,}",
        file=sys.stderr,
    )
    if usage["reasoning_tokens"] is not None:
        print(f"Reasoning tokens included in output: {usage['reasoning_tokens']:,}", file=sys.stderr)
    cost = usage["estimated_cost_usd"]
    print(
        f"Estimated cost: ${cost} USD" if cost is not None else "Estimated cost: unavailable",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
