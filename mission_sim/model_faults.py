"""Bounded no-new-command behavior for transient model failures.

This is executor availability handling, not a rule planner. Existing guarded
skills may continue; no action or task success is invented when inference fails.
"""
from dataclasses import dataclass, field


@dataclass
class ModelFailureBudget:
    limit: int = 3
    consecutive: int = 0
    events: list = field(default_factory=list)

    def __post_init__(self):
        if isinstance(self.limit, bool) or not isinstance(self.limit, int) or self.limit < 1:
            raise ValueError("Model failure limit must be a positive integer")

    def failed(self, reason, now, *, budget_exhausted=False):
        self.consecutive += 1
        event = {"time": now, "reason": str(reason), "consecutive": self.consecutive,
                 "limit": self.limit, "commands": [], "rule_takeover": False,
                 "continues_only_existing_guarded_skills": True,
                 "stop": bool(budget_exhausted or self.consecutive >= self.limit)}
        self.events.append(event)
        return event

    def succeeded(self):
        self.consecutive = 0
