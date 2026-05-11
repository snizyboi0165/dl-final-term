"""GitHub Models API client (OpenAI-compatible endpoint)."""
import os
import json
from openai import OpenAI

_BASE_URL = 'https://models.inference.ai.azure.com'
_MODEL    = 'gpt-4o-mini'


class GitHubModelsClient:
    def __init__(self, token: str | None = None, model: str = _MODEL):
        self.model = model
        tok = token or os.environ.get('GITHUB_TOKEN', '')
        if not tok:
            raise ValueError('GITHUB_TOKEN is not set')
        self._client = OpenAI(base_url=_BASE_URL, api_key=tok)

    def _call(self, prompt: str, system: str | None = None, json_mode: bool = False) -> str:
        messages = []
        if system:
            messages.append({'role': 'system', 'content': system})
        messages.append({'role': 'user', 'content': prompt})

        kwargs = dict(model=self.model, messages=messages, temperature=0.0, max_tokens=512)
        if json_mode:
            kwargs['response_format'] = {'type': 'json_object'}

        response = self._client.chat.completions.create(**kwargs)
        return response.choices[0].message.content

    def agent(self, prompt: str, system: str | None = None, json_mode: bool = False) -> str:
        return self._call(prompt, system=system, json_mode=json_mode)

    def judge(self, prompt: str, system: str | None = None, json_mode: bool = False) -> str:
        return self._call(prompt, system=system, json_mode=json_mode)
