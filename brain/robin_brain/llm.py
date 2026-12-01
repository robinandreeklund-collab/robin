"""Små hjälpare för de anrop till språkmodellen som inte är samtal: JSON-svar till träningen, minnet och skills."""
import json
import re

from . import config


def chat(client, system: str, user: str, temperature: float = 0.3, max_tokens: int = 1200, model: str | None = None) -> str:
    r = client.chat.completions.create(
        model=model or config.CHAT_MODEL, temperature=temperature, max_tokens=max_tokens,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        extra_body={"reasoning_effort": "none"})
    return (r.choices[0].message.content or "").strip()


def chat_json(client, system: str, user: str, temperature: float = 0.2, max_tokens: int = 1600, model: str | None = None):
    """Ber om JSON och tolkar svaret förlåtande (modellen lägger ibland till ```json eller text runt om)."""
    text = chat(client, system + "\nSvara ENDAST med giltig JSON, utan förklaringar och utan ```.", user,
                temperature, max_tokens, model)
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    for candidate in (text, _outer(text, "{", "}"), _outer(text, "[", "]")):
        if candidate:
            try:
                return json.loads(candidate)
            except Exception:
                pass
    return None


def _outer(text: str, a: str, b: str) -> str | None:
    i, j = text.find(a), text.rfind(b)
    return text[i:j + 1] if i >= 0 and j > i else None
