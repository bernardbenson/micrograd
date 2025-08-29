import os
from typing import Dict, Iterator, Optional

import openai
from dotenv import load_dotenv

try:
    # Prefer explicit import when available (OpenAI Python SDK >= 1.0)
    from openai import OpenAI
except Exception:  # pragma: no cover - fallback for older SDKs
    OpenAI = None  # type: ignore


load_dotenv()


# Conservative defaults: simple, widely available models and prices.
# Prices are per 1K tokens and should be treated as placeholders —
# override with your own values if you need precise accounting.
DEFAULT_PRICING_PER_1K: Dict[str, Dict[str, float]] = {
    # As of 2024, representative examples (update as needed):
    "gpt-4": {"input": 0.03, "output": 0.06},
    "gpt-4-turbo": {"input": 0.01, "output": 0.03},
    "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},
    # Popular 2024 models
    "gpt-4o": {"input": 0.005, "output": 0.015},
    "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
}


class OpenAIClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        organization: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: Optional[float] = None,
        pricing_per_1k: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> None:
        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError(
                "Missing OpenAI API key. Set OPENAI_API_KEY env var or pass api_key."
            )

        # Instantiate client using new-style SDK if available, otherwise fall back
        if OpenAI is not None:
            self.client = OpenAI(
                api_key=key,
                organization=organization,
                base_url=base_url,
                timeout=timeout,
            )  # type: ignore
        else:
            # Fallback for older SDKs which use the module-level configuration
            openai.api_key = key  # type: ignore[attr-defined]
            if organization:
                openai.organization = organization  # type: ignore[attr-defined]
            if base_url:
                openai.base_url = base_url  # type: ignore[attr-defined]
            self.client = openai

        # Reasonable default model; override via constructor or OPENAI_MODEL
        self.default_model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.pricing_per_1k = pricing_per_1k or DEFAULT_PRICING_PER_1K

    def chat_completion(
        self,
        system_prompt: str,
        user_request: str,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Create a non-streaming chat completion and return the text content.

        - model: Optional override; defaults to self.default_model
        - temperature: Sampling temperature (0.0 for more deterministic output)
        - max_tokens: Optional cap on the response size
        """
        selected_model = model or self.default_model
        try:
            response = self.client.chat.completions.create(  # type: ignore[attr-defined]
                model=selected_model,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_request},
                ],
            )
        except Exception as e:  # Broad catch to keep dependency surface simple
            raise RuntimeError(f"OpenAI chat.completions request failed: {e}") from e

        choices = getattr(response, "choices", None)
        if not choices:
            raise RuntimeError("OpenAI returned no choices in the response.")

        message = choices[0].message
        content = getattr(message, "content", None)
        if content is None:
            raise RuntimeError("OpenAI response choice has no message content.")
        return content

    def chat_completion_stream(
        self,
        system_prompt: str,
        user_request: str,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
    ) -> Iterator[str]:
        """
        Streaming chat completion. Yields content chunks as they arrive.
        """
        selected_model = model or self.default_model
        try:
            stream = self.client.chat.completions.create(  # type: ignore[attr-defined]
                model=selected_model,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_request},
                ],
            )
        except Exception as e:
            raise RuntimeError(f"OpenAI streaming request failed: {e}") from e

        for chunk in stream:
            try:
                delta = chunk.choices[0].delta
                piece = getattr(delta, "content", None)
                if piece:
                    yield piece
            except Exception:
                # Be tolerant to occasional malformed chunks
                continue

    def estimate_tokens_and_cost(
        self,
        text: str,
        model: Optional[str] = None,
        expected_output_tokens: Optional[int] = None,
    ) -> Dict[str, Optional[float]]:
        """
        Estimate token usage and cost for a text payload.

        - model: Optional override; defaults to self.default_model
        - expected_output_tokens: If provided, include likely output size; otherwise,
          we conservatively assume output ~= input (heuristic only).

        Returns dict: { input_tokens, output_tokens, total_tokens, estimated_cost }
        If pricing for the model is unknown, estimated_cost will be None.
        """
        selected_model = model or self.default_model
        input_tokens = self._count_tokens(text, selected_model)
        output_tokens = (
            expected_output_tokens
            if expected_output_tokens is not None
            else input_tokens
        )
        total_tokens = input_tokens + output_tokens

        model_prices = self.pricing_per_1k.get(selected_model)
        if not model_prices:
            # Fall back by trying family name (e.g., "gpt-4o" for "gpt-4o-..."), else None
            family = selected_model.split(":")[0].split("-")[0:2]
            family_key = "-".join(family) if family else selected_model
            model_prices = self.pricing_per_1k.get(family_key)

        if not model_prices:
            estimated_cost: Optional[float] = None
        else:
            input_cost = (input_tokens / 1000.0) * model_prices["input"]
            output_cost = (output_tokens / 1000.0) * model_prices["output"]
            estimated_cost = round(input_cost + output_cost, 6)

        return {
            "input_tokens": float(input_tokens),
            "output_tokens": float(output_tokens),
            "total_tokens": float(total_tokens),
            "estimated_cost": estimated_cost,
        }

    @staticmethod
    def _count_tokens(text: str, model: str) -> int:
        """
        Best-effort token estimation:
        - Use tiktoken if available (with appropriate encoding heuristics)
        - Otherwise fall back to a rough 4-chars-per-token heuristic
        """
        try:
            import tiktoken  # type: ignore

            # Try known encodings; prefer o200k_base for newer Omni models
            encoding_name = "cl100k_base"
            lower = model.lower()
            if "4o" in lower or "omni" in lower:
                encoding_name = "o200k_base"

            try:
                enc = tiktoken.get_encoding(encoding_name)
            except Exception:
                enc = tiktoken.get_encoding("cl100k_base")

            return len(enc.encode(text))
        except Exception:
            # Rough heuristic fallback: ~4 chars per token
            return max(1, len(text) // 4)


if __name__ == "__main__":
    # Minimal example usage; set OPENAI_API_KEY in env before running.
    client = OpenAIClient()
    system_prompt = (
        system_prompt
    ) = """You are a scientific data discovery expert specializing in earth science datasets. Your task is to analyze scientific research questions and generate
                multiple scientific angles for finding relevant satellite, spacecraft, and ground based observation data. Restrict yourself to data that can be found in NASA CMR.

                `Generate at least 2 angles and no more than 6 angles. Each angle should:
                Focus on a specific measurable parameter or data type that can be found in science datasets
                Have clear scientific justification explaining why this parameter is relevant to the research question
                Consider both direct and indirect relationships (e.g., for wildfire questions, consider soil moisture because dry areas are more fire-prone)
                Carefully reference any provided different temporal and spatial scales

                For each angle, provide:

                A concise, descriptive title
                A detailed scientific justification explaining the physical/scientific relationship to the research question

                Remember: Think carefully about what data would be useful, not just the literal question asked. Do not propose angles which have no bearing on the research question."""
    user_request = "I want to find data to help me with this research question: What meteorological factors, pre-existing drought conditions, and land cover factors contributed to the flash flooding event in Texas Hill Country in July of 2025?"

    print("\n=== Chat (non-streaming) ===")
    try:
        response = client.chat_completion(system_prompt, user_request)
        print(response)
    except Exception as e:
        print(f"Chat completion failed: {e}")

    print("\n=== Token/Cost Estimate ===")
    est = client.estimate_tokens_and_cost(system_prompt + "\n" + user_request)
    print(est)
