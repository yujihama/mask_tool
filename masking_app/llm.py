from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import requests

from .models import ProcessingConfig


OPENAI_CHAT_COMPLETIONS_URL = "https://api.openai.com/v1/chat/completions"


@dataclass
class LLMFinding:
    text: str
    category: str
    reason: str


class OpenAILLMDetector:
    def __init__(self, api_key: str, model: str, base_url: str = OPENAI_CHAT_COMPLETIONS_URL, timeout: int = 60) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.timeout = timeout

    @classmethod
    def from_config(cls, config: ProcessingConfig) -> "OpenAILLMDetector | None":
        if not config.enable_llm:
            return None
        api_key = config.llm_api_key or os.getenv("OPENAI_API_KEY")
        model = config.llm_model or os.getenv("OPENAI_MODEL")
        base_url = os.getenv("OPENAI_BASE_URL", OPENAI_CHAT_COMPLETIONS_URL)
        if not api_key or not model:
            return None
        return cls(api_key=api_key, model=model, base_url=base_url)

    def detect(self, text: str, custom_terms: list[str] | None = None) -> list[dict[str, str]]:
        custom_terms = custom_terms or []
        if not text.strip():
            return []

        schema = {
            "name": "sensitive_findings",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "findings": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "text": {"type": "string"},
                                "category": {"type": "string"},
                                "reason": {"type": "string"},
                            },
                            "required": ["text", "category", "reason"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["findings"],
                "additionalProperties": False,
            },
        }

        custom_terms_block = "\n".join(f"- {term}" for term in custom_terms[:200]) or "- なし"
        developer_prompt = (
            "You are a sensitive-information detector for enterprise documents. "
            "Return only exact substrings that literally appear in the provided text. "
            "Focus on personal data and client-specific confidential information. "
            "Allowed categories: EMAIL, PHONE, POSTAL_CODE, MY_NUMBER, CREDIT_CARD, NAME, ADDRESS, DOB, CLIENT, PROJECT, CONTRACT, EMPLOYEE_ID, CUSTOM_TERM. "
            "Do not infer text that is not present. Prefer precision over recall. "
            "If nothing is sensitive, return an empty findings array."
        )
        user_prompt = (
            "Custom sensitive terms / client-specific dictionary:\n"
            f"{custom_terms_block}\n\n"
            "Analyze the following text and extract only exact sensitive substrings:\n"
            f"<<<TEXT>>>\n{text}\n<<<END_TEXT>>>"
        )

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "developer", "content": developer_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": schema,
            },
            "temperature": 0,
        }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        response = requests.post(self.base_url, headers=headers, json=payload, timeout=self.timeout)
        response.raise_for_status()
        body = response.json()
        content = body["choices"][0]["message"]["content"]
        if isinstance(content, list):
            # Defensive fallback for alternate message structures.
            text_parts = [part.get("text", "") for part in content if isinstance(part, dict)]
            content = "".join(text_parts)
        parsed = json.loads(content)
        findings = parsed.get("findings", [])
        out: list[dict[str, str]] = []
        for item in findings:
            candidate = (item.get("text") or "").strip()
            if not candidate:
                continue
            out.append(
                {
                    "text": candidate,
                    "category": (item.get("category") or "LLM_CONTEXT").strip().upper(),
                    "reason": (item.get("reason") or "LLM context detection").strip(),
                }
            )
        return out
