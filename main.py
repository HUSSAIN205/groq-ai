"""Local CLI script for running chat completions against the Groq API."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence

from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    Groq,
    GroqError,
    RateLimitError,
    Stream,
    omit,
)
from groq.types.chat import ChatCompletionChunk, ChatCompletionMessageParam

DEFAULT_MODEL = "openai/gpt-oss-20b"
DEFAULT_PROMPT = "Explain quantum computing in one sentence."


def load_api_key() -> str:
    """Load GROQ_API_KEY from .env or environment variables."""
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and add your key, "
            "or set the GROQ_API_KEY environment variable."
        )
    return api_key


def build_messages(
    prompt: str,
    system_prompt: str | None = None,
) -> list[ChatCompletionMessageParam]:
    """Construct the chat message payload for the completion request."""
    messages: list[ChatCompletionMessageParam] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return messages


def _consume_stream(response_stream: Stream[ChatCompletionChunk]) -> str:
    """Print streaming deltas to stdout and return the assembled response."""
    chunks: list[str] = []
    for chunk in response_stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content
        if delta:
            print(delta, end="", flush=True)
            chunks.append(delta)
    print()
    return "".join(chunks)


def generate_completion(
    client: Groq,
    messages: list[ChatCompletionMessageParam],
    model: str = DEFAULT_MODEL,
    temperature: float | None = None,
    max_tokens: int | None = None,
    stream: bool = False,
) -> str:
    """Execute a Groq chat completion and return the assistant text."""
    temp_arg = temperature if temperature is not None else omit
    max_tokens_arg = max_tokens if max_tokens is not None else omit

    if stream:
        response_stream = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temp_arg,
            max_completion_tokens=max_tokens_arg,
            stream=True,
        )
        return _consume_stream(response_stream)

    completion = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temp_arg,
        max_completion_tokens=max_tokens_arg,
    )
    return completion.choices[0].message.content or ""


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Groq chat script."""
    parser = argparse.ArgumentParser(
        description="Run a chat completion using the Groq Python SDK.",
    )
    parser.add_argument(
        "prompt_positional",
        nargs="?",
        default=None,
        metavar="prompt",
        help="User prompt to send to the model.",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        dest="prompt_flag",
        default=None,
        metavar="PROMPT",
        help="User prompt to send to the model (alternative to positional argument).",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL,
        help=f"Groq model ID to use (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "-s",
        "--system",
        default=None,
        help="Optional system instruction.",
    )
    parser.add_argument(
        "-t",
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum completion tokens to generate.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream response tokens as they arrive.",
    )

    args = parser.parse_args(argv)
    if args.prompt_positional is not None and args.prompt_flag is not None:
        parser.error("Provide the prompt either positionally or via --prompt, not both.")

    if args.prompt_flag is not None:
        prompt = args.prompt_flag
    elif args.prompt_positional is not None:
        prompt = args.prompt_positional
    else:
        prompt = DEFAULT_PROMPT

    if not prompt.strip():
        parser.error("Prompt cannot be empty.")
    if args.max_tokens is not None and args.max_tokens < 1:
        parser.error("--max-tokens must be a positive integer.")

    args.prompt = prompt
    return args


def _format_error(exc: Exception) -> str:
    """Return a concise user-facing error message for configuration or API errors."""
    error_labels = (
        (RuntimeError, "Configuration error"),
        (AuthenticationError, "Authentication failed"),
        (RateLimitError, "Rate limit exceeded"),
        (APIConnectionError, "Network connection error"),
    )
    for exc_type, label in error_labels:
        if isinstance(exc, exc_type):
            return f"{label}: {exc}"
    if isinstance(exc, APIStatusError):
        return f"Groq API error ({exc.status_code}): {exc.message}"
    return f"Groq client error: {exc}"


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)

    try:
        api_key = load_api_key()
        client = Groq(api_key=api_key)
        messages = build_messages(args.prompt, system_prompt=args.system)
        output = generate_completion(
            client=client,
            messages=messages,
            model=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            stream=args.stream,
        )
        if not args.stream:
            print(output)
        return 0
    except (RuntimeError, GroqError) as exc:
        print(_format_error(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
