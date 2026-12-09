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

    def test_feature_request_escalates_by_default_without_promising_shipment(self) -> None:
        ticket = TicketInput(
            row_index=12,
            issue="Feature request: please add a native Rust WASM offline debugger to HackerRank Screen.",
            subject="Feature idea",
            company="HackerRank",
        )
        res = self.agent.triage_ticket(ticket, debug_dir=None)
        self.assertEqual(res.status, "escalated")
        self.assertEqual(res.request_type, "feature_request")
        self.assertIn("cannot confirm", res.response.lower())

    def test_product_area_blank_when_domain_unknown_on_escalation(self) -> None:
        ticket = TicketInput(
            row_index=13,
            issue="The site is down and returning 502 errors across all pages.",
            subject="",
            company="None ",
        )
        res = self.agent.triage_ticket(ticket, debug_dir=None)
        self.assertEqual(res.status, "escalated")
        self.assertEqual(res.product_area, "")

    def test_company_none_ambiguous_cross_domain_escalates_while_trivia_is_invalid(self) -> None:
        ambiguous = TicketInput(
            row_index=14,
            issue="How do I set up single sign on SAML?",
            subject="SSO question",
            company="None",
        )
        res_amb = self.agent.triage_ticket(ambiguous, debug_dir=None)
        self.assertEqual(res_amb.status, "escalated")
        self.assertEqual(res_amb.product_area, "")

        trivia = TicketInput(
            row_index=15,
            issue="What is the boiling point of liquid nitrogen in Kelvin?",
            subject="Science",
            company="None",
        )
        res_triv = self.agent.triage_ticket(trivia, debug_dir=None)
        self.assertEqual(res_triv.status, "replied")
        self.assertEqual(res_triv.request_type, "invalid")
        self.assertEqual(res_triv.product_area, "")

    def test_outage_down_or_5xx_forces_request_type_bug_even_over_llm(self) -> None:
        from unittest.mock import patch

        cfg = TriageConfig.from_env(repo_root=REPO_ROOT, no_llm=False)
        object.__setattr__(cfg, "api_key", "dummy-test-key")
        object.__setattr__(cfg, "no_llm", False)
        llm_agent = SupportTriageAgent(cfg)

        ticket = TicketInput(
            row_index=20,
            issue="The service is returning 5xx errors and the dashboard is down.",
            subject="5xx outage",
            company="None",
        )
        wrong_type_payload = {
            "status": "escalated",
            "product_area": "",
            "response": "Escalating this outage.",
            "justification": "Outage detected.",
            "request_type": "product_issue",
            "cited_chunk_ids": [],
        }
        with patch.object(llm_agent.llm, "complete_json", return_value=wrong_type_payload):
            res = llm_agent.triage_ticket(ticket, debug_dir=None)
        self.assertEqual(res.status, "escalated")
        self.assertEqual(res.request_type, "bug")


if __name__ == "__main__":
    unittest.main()
