"""Opt-in request and reported-token limits for one agent turn."""

from dataclasses import dataclass, field

from agent.usage_pricing import normalize_usage


@dataclass
class TurnRequestBudget:
    max_turns: int | None = None
    max_tokens: int | None = None
    requests: int = 0
    tokens: int = 0
    _token_error: str | None = field(default=None, init=False)

    def request_limit_error(self) -> str | None:
        if self.max_turns is not None and self.requests >= self.max_turns:
            return f"Cron max_turns reached ({self.requests}/{self.max_turns} model requests)."
        return None

    def begin_request(self, api_mode: str) -> str | None:
        if api_mode == "codex_app_server":
            return "Cron limits require a metered model runtime."
        if error := self._token_error or self.request_limit_error():
            return error
        self.requests += 1
        return None

    def observe_usage(self, usage, *, provider: str, api_mode: str) -> str | None:
        if self.max_tokens is None:
            return None
        tokens = normalize_usage(usage, provider=provider, api_mode=api_mode).total_tokens
        if tokens <= 0:
            self._token_error = "Cron max_tokens enforcement stopped the run because model usage was unavailable."
        else:
            self.tokens += tokens
            if self.tokens >= self.max_tokens:
                self._token_error = f"Cron max_tokens reached ({self.tokens}/{self.max_tokens} reported tokens)."
        return self._token_error
