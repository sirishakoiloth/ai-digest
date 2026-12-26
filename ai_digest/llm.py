"""Thin wrapper over the Anthropic API with token accounting and a per-run budget."""

import json
import re

from ai_digest import config


class BudgetExceeded(RuntimeError):
    pass


class ReplyTruncated(RuntimeError):
    pass


# Thinking is on by default for current models and counts toward max_tokens, so this leaves room for
# it on top of the answer. Sampling parameters (temperature etc.) are deliberately not sent.
MAX_REPLY_TOKENS = 4000


def _check_complete(msg, max_tokens: int) -> None:
    if msg.stop_reason == "max_tokens":
        raise ReplyTruncated(f"reply cut off at max_tokens={max_tokens}")


class LLM:
    def __init__(self, model: str = config.MODEL, max_tokens_per_run: int = config.MAX_TOKENS_PER_RUN):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model
        self.budget = max_tokens_per_run
        self.input_tokens = self.output_tokens = self.calls = 0

    @property
    def used(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cost_usd(self) -> float:
        return (self.input_tokens * config.PRICE_IN + self.output_tokens * config.PRICE_OUT) / 1e6

    def json(self, system: str, user: str, max_tokens: int = MAX_REPLY_TOKENS):
        # Rough pre-check (4 chars per token) so we stop before sending, not after.
        if self.used + len(system + user) // 4 + max_tokens > self.budget:
            raise BudgetExceeded(f"run budget of {self.budget} tokens would be exceeded")
        msg = self.client.messages.create(model=self.model, max_tokens=max_tokens, system=system,
                                          messages=[{"role": "user", "content": user}])
        self._count(msg)
        _check_complete(msg, max_tokens)
        return parse_json("".join(b.text for b in msg.content if b.type == "text"))

    def raw(self, system: str, messages: list, tools: list, max_tokens: int = MAX_REPLY_TOKENS):
        """One turn of a tool-use conversation. Returns the API response; counts tokens against the budget."""
        est = (len(system) + sum(len(str(m["content"])) for m in messages)) // 4
        if self.used + est + max_tokens > self.budget:
            raise BudgetExceeded(f"run budget of {self.budget} tokens would be exceeded")
        resp = self.client.messages.create(model=self.model, max_tokens=max_tokens, system=system,
                                           messages=messages, tools=tools)
        self._count(resp)
        _check_complete(resp, max_tokens)
        return resp

    def _count(self, msg) -> None:
        self.input_tokens += msg.usage.input_tokens
        self.output_tokens += msg.usage.output_tokens
        self.calls += 1

    def usage(self) -> dict:
        return {"model": self.model, "calls": self.calls, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens, "cost_usd": round(self.cost_usd, 5)}


def parse_json(text: str):
    """Pull the first JSON object or array out of a model reply."""
    m = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
    if not m:
        raise ValueError(f"no JSON in reply: {text[:200]}")
    return json.loads(m.group(1))
