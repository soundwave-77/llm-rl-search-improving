from retrieval.config.core import DEFAULT_SYSTEM_PROMPT, DEFAULT_USER_PROMPT_TEMPLATE


def build_chat_messages(user_query: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> list[dict[str, str]]:
    raw_query = user_query.strip()
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": DEFAULT_USER_PROMPT_TEMPLATE.format(query=raw_query)
        },
    ]
