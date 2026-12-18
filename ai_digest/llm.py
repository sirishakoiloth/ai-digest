"""Thin wrapper over the Anthropic API with token accounting and a per-run budget."""

import json
import re

from ai_digest import config


class BudgetExceeded(RuntimeError):
    pass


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

    def _send(self, system: str, user: str, max_tokens: int) -> tuple[str, int, int]:
        msg = self.client.messages.create(model=self.model, max_tokens=max_tokens, temperature=0,
                                          system=system, messages=[{"role": "user", "content": user}])
        text = "".join(b.text for b in msg.content if b.type == "text")
        return text, msg.usage.input_tokens, msg.usage.output_tokens

    def json(self, system: str, user: str, max_tokens: int = 1500):
        # Rough pre-check (4 chars per token) so we stop before sending, not after.
        if self.used + len(system + user) // 4 + max_tokens > self.budget:
            raise BudgetExceeded(f"run budget of {self.budget} tokens would be exceeded")
        text, tin, tout = self._send(system, user, max_tokens)
        self.input_tokens += tin
        self.output_tokens += tout
        self.calls += 1
        return parse_json(text)

    def raw(self, system: str, messages: list, tools: list, max_tokens: int = 1200):
        """One turn of a tool-use conversation. Returns the API response; counts tokens against the budget."""
        est = (len(system) + sum(len(str(m["content"])) for m in messages)) // 4
        if self.used + est + max_tokens > self.budget:
            raise BudgetExceeded(f"run budget of {self.budget} tokens would be exceeded")
        resp = self.client.messages.create(model=self.model, max_tokens=max_tokens, temperature=0,
                                           system=system, messages=messages, tools=tools)
        self.input_tokens += resp.usage.input_tokens
        self.output_tokens += resp.usage.output_tokens
        self.calls += 1
        return resp

    def usage(self) -> dict:
        return {"model": self.model, "calls": self.calls, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens, "cost_usd": round(self.cost_usd, 5)}


def parse_json(text: str):
    """Pull the first JSON object or array out of a model reply."""
    m = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
    if not m:
        raise ValueError(f"no JSON in reply: {text[:200]}")
    return json.loads(m.group(1))
