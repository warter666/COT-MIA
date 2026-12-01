"""Hiyo relay backed reasoning model.

Exposes the same interface as the other wrappers (`.to`, `.query`, `.tokenizer`),
but returns a dict so the reasoning trace is not silently dropped.
"""
import sys
from pathlib import Path

from .Model import Model

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from providers.hiyo_client import HiyoClient  # noqa: E402


class _WhitespaceTokenizer:
    """Stand-in tokenizer for API models (base.py calls llm.tokenizer)."""

    def tokenize(self, text):
        return (text or "").split()

    def __call__(self, text):
        return (text or "").split()


class DeepSeekHiyo(Model):
    def __init__(self, config):
        super().__init__(config)
        api_keys = config["api_key_info"]["api_keys"]
        api_pos = int(config["api_key_info"]["api_key_use"])
        key = api_keys[api_pos]
        if not key or key.startswith("Your api key") or key.startswith("set HIYO_API_KEY"):
            key = None

        params = config["params"]
        self.max_output_tokens = int(params.get("max_output_tokens", 2048))
        self.tokenizer = _WhitespaceTokenizer()
        self.device = "cpu"
        self.client = HiyoClient(
            api_key=key,
            model=config["model_info"]["name"],
            max_tokens=self.max_output_tokens,
            temperature=self.temperature,
        )

    def to(self, device):
        self.device = device
        return self

    def query(self, msg, max_output_tokens=None, system="You are a helpful assistant."):
        result = self.client.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": msg}],
            max_tokens=self.max_output_tokens if max_output_tokens is None else max_output_tokens,
        )
        return result
