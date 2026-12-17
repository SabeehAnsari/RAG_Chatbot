"""Module 7: the only file that talks to the LLM."""

from openai import OpenAI

import config


def call_llm(system_prompt, user_prompt):
    """Send two messages to the LLM and return its reply as text.

    To use another LLM, change only this function. Keep the same inputs
    and output, and the rest of the project will still work.
    """
    if not config.LLM_API_KEY:
        raise RuntimeError("No API key found. Add LLM_API_KEY to your .env file.")

    client = OpenAI(
        api_key=config.LLM_API_KEY,
        base_url=config.LLM_BASE_URL or None,
        # Stop waiting after a minute, instead of hanging forever.
        timeout=60,
    )
    response = client.chat.completions.create(
        model=config.LLM_MODEL,
        temperature=config.LLM_TEMPERATURE,
        messages=[
            # The system message sets the rules. The user message is the task.
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return (response.choices[0].message.content or "").strip()
