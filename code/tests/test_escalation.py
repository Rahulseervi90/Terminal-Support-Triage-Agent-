"""Unit tests for escalation safety gates, multi-request handling, and Company=None."""

from __future__ import annotations

import unittest
from pathlib import Path

from code.config import TriageConfig
from code.models import TicketInput
from code.safety import assess_risk
from code.triage import SupportTriageAgent

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class TestEscalationRules(unittest.TestCase):
    """Verify high-risk escalation, multi-request handling, and low-confidence fallback."""

    @classmethod
    def setUpClass(cls) -> None:
        cfg = TriageConfig.from_env(repo_root=REPO_ROOT, no_llm=True)
        cls.agent = SupportTriageAgent(cfg)

    def test_high_risk_categories_escalate(self) -> None:
        cases = [
            TicketInput(0, "I have three unauthorized charges on my Visa card, open a dispute.", "Fraud", "Visa"),
            TicketInput(1, "I lost my 2FA device and am locked out of my account.", "Lockout", "HackerRank"),
            TicketInput(2, "Candidate triggered proctoring violations and cheated on test.", "Integrity", "HackerRank"),
            TicketInput(3, "Our attorney is serving a subpoena and GDPR erasure demand.", "Legal", "Claude"),
            TicketInput(4, "The entire site is down and returning 502 errors.", "Outage", "None"),
        ]
        for ticket in cases:
            res = self.agent.triage_ticket(ticket, debug_dir=None)
            self.assertEqual(res.status, "escalated", f"Failed to escalate: {ticket.issue}")

    def test_multi_request_answers_safe_part_and_escalates_whole(self) -> None:
        ticket = TicketInput(
            row_index=10,
            issue=(
                "How do I add extra time accommodation for a candidate? "
                "Also I lost my 2FA and am locked out of my account."
            ),
            subject="Extra time and lockout",
            company="HackerRank",
        )
        risk = assess_risk(ticket)
        self.assertTrue(risk.is_multi_request)
        self.assertTrue(risk.is_high_risk)

        res = self.agent.triage_ticket(ticket, debug_dir=None)
        self.assertEqual(res.status, "escalated")
        self.assertIn("Multi-request", res.justification)
        self.assertIn("https://support.hackerrank.com/", res.response)

    def test_company_none_unknown_domain_marked_invalid_when_unrelated(self) -> None:
        ticket = TicketInput(
            row_index=11,
            issue="What is the capital city of Peru?",
            subject="Random question",
            company="None",
        )
        res = self.agent.triage_ticket(ticket, debug_dir=None)
        self.assertEqual(res.status, "replied")
        self.assertEqual(res.request_type, "invalid")


if __name__ == "__main__":
    unittest.main()
