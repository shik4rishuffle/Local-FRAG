"""One adapter per LLM provider.

Every adapter takes the same two arguments - the assembled context+question, and the
system prompt - and returns plain answer text. Everything provider-specific (client
construction, where the system prompt goes, how the response is unwrapped) stays
behind that boundary, so the rest of the tool never knows which model answered.

SDKs are imported inside each function so a missing package or key for a provider you
aren't using can't stop the tool starting.
"""

import os


def call_anthropic(content, system_prompt):
    """Call the Anthropic API with a question and content, returning the response."""
    from anthropic import Anthropic

    client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    message = client.messages.create(
        max_tokens=2048,
        system=system_prompt,
        messages=[{"role": "user", "content": content}],
        model="claude-haiku-4-5-20251001",
    )
    return message.content[0].text


def call_openai(content, system_prompt):
    """Call the OpenAI API with a question and content, returning the response."""
    import openai

    openai.api_key = os.environ.get("OPENAI_API_KEY")

    response = openai.responses.create(
        model="gpt-4o-mini",
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
    )
    return response.output_text


def call_gemini(content, system_prompt):
    """Call the Gemini API with a question and content, returning the response."""
    from google import genai
    from google.genai import types

    client = genai.Client()

    response = client.models.generate_content(
        model="gemini-3.6-flash",
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
        ),
        contents=content,
    )
    return response.text


# The valid provider names and the functions behind them are one structure, so they
# can't drift apart - adding a provider is a single line here.
PROVIDERS = {
    "anthropic": call_anthropic,
    "openai": call_openai,
    "gemini": call_gemini,
}


def valid_provider(name):
    """True if `name` is a provider we can dispatch to."""
    return name in PROVIDERS


def provider_names():
    """The valid provider names, for error messages and help text."""
    return ", ".join(PROVIDERS)


def generate(provider, content, system_prompt):
    """Send the prompt to the chosen provider and return its answer as text."""
    if not valid_provider(provider):
        raise ValueError(f"CHOSEN_LLM must be one of: {provider_names()}")

    return PROVIDERS[provider](content, system_prompt)
