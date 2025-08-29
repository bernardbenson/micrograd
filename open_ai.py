import openai
import os
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


class OpenAIClient:
    def __init__(self, api_key: Optional[str] = None):
        self.client = openai.OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))

    def chat_completion(
        self, system_prompt: str, user_request: str, model: str = "gpt-5-nano"
    ) -> str:
        """
        Make a chat completion request with system prompt and user request.
        Returns the parsed response content.
        """
        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_request},
            ],
        )

        return response.choices[0].message.content

    def estimate_tokens_and_cost(self, text: str, model: str = "gpt-5") -> dict:
        """
        Estimate token count and cost for a given text.
        Returns dict with input_tokens, output_tokens, and estimated_cost.
        """
        # Rough estimation: ~4 characters per token for English text
        estimated_tokens = len(text) // 4

        # Pricing per 1K tokens (as of 2025)
        pricing = {
            "gpt-4": {"input": 0.03, "output": 0.06},
            "gpt-4-turbo": {"input": 0.01, "output": 0.03},
            "gpt-3.5-turbo": {"input": 0.0015, "output": 0.002},
            "gpt-5": {"input": 0.00125, "output": 0.01},
            "gpt-5-mini": {"input": 0.00025, "output": 0.002},
            "gpt-5-nano": {"input": 0.00005, "output": 0.0004},
        }

        model_pricing = pricing.get(model, pricing["gpt-4"])
        input_cost = (estimated_tokens / 1000) * model_pricing["input"]
        output_cost = (estimated_tokens / 1000) * model_pricing["output"]

        return {
            "input_tokens": estimated_tokens,
            "output_tokens": estimated_tokens,
            "estimated_cost": round(input_cost + output_cost, 6),
        }


if __name__ == "__main__":
    # Example usage
    client = OpenAIClient()

    system_prompt = """You are a scientific data discovery expert specializing in earth science datasets. Your task is to analyze scientific research questions and generate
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

    response = client.chat_completion(system_prompt, user_request)
    print(response)
    
    # Test estimate_tokens_and_cost function
    print(f"\nToken estimation for system prompt:")
    system_result = client.estimate_tokens_and_cost(system_prompt)
    print(f"Estimated tokens: {system_result['input_tokens']}")
    print(f"Estimated cost: ${system_result['estimated_cost']}")
    
    print(f"\nToken estimation for user request:")
    user_result = client.estimate_tokens_and_cost(user_request)
    print(f"Estimated tokens: {user_result['input_tokens']}")
    print(f"Estimated cost: ${user_result['estimated_cost']}")
    
    print(f"\nToken estimation for response:")
    response_result = client.estimate_tokens_and_cost(response)
    print(f"Estimated tokens: {response_result['input_tokens']}")
    print(f"Estimated cost: ${response_result['estimated_cost']}")
