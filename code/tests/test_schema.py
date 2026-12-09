"""Unit tests for output schema validation, URL grounding, and retry-once fallback."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from code.config import TriageConfig
from code.models import CorpusChunk, RetrievedChunk, TicketInput, TriageDecision, validate_decision
from code.triage import SupportTriageAgent

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class TestSchemaAndGrounding(unittest.TestCase):
    """Verify enum checks, URL provenance validation, and retry-once -> escalate behavior."""

    def setUp(self) -> None:
        self.chunk = RetrievedChunk(
            chunk=CorpusChunk(
                chunk_id="claude:doc#0",
                domain="claude",
                rel_path="claude/conversation-management/11117329.md",
                product_area="conversation_management",
                title="How can I delete or rename a conversation?",
                source_url="https://privacy.claude.com/en/articles/11117329-how-can-i-delete-or-rename-a-conversation",
                final_url="https://privacy.claude.com/en/articles/11117329-how-can-i-delete-or-rename-a-conversation",
                breadcrumbs=("Conversation management",),
                section_heading="Delete",
                text="Navigate to the conversation and select Delete.",
            ),
            score=8.5,
            bm25_score=8.5,
            token_overlap=4,
        )
        self.allowed_areas = {"conversation_management", "screen", "general_support"}

    def test_valid_decision_passes(self) -> None:
        decision = TriageDecision(
            status="replied",
            product_area="conversation_management",
            response=f"See {self.chunk.chunk.source_url}",
            justification="Matched corpus doc.",
            request_type="product_issue",
            cited_urls=[self.chunk.chunk.source_url],
        )
        self.assertEqual(validate_decision(decision, self.allowed_areas, [self.chunk]), [])

    def test_rejects_uppercase_or_invalid_enums(self) -> None:
        decision = TriageDecision(
            status="Replied",
            product_area="conversation_management",
            response="Answer",
            justification="Reason",
            request_type="unknown_type",
        )
        errs = validate_decision(decision, self.allowed_areas, [self.chunk])
        self.assertTrue(any("Invalid status" in e for e in errs))
        self.assertTrue(any("Invalid request_type" in e for e in errs))

    def test_rejects_unretrieved_or_hallucinated_urls(self) -> None:
        decision = TriageDecision(
            status="replied",
            product_area="conversation_management",
            response="Visit https://evil.example.com/fake-policy for details.",
            justification="Grounded.",
            request_type="product_issue",
        )
        errs = validate_decision(decision, self.allowed_areas, [self.chunk])
        self.assertTrue(any("Unverified URL" in e for e in errs))

    def test_llm_retries_once_then_falls_back_to_escalated(self) -> None:
        cfg = TriageConfig.from_env(repo_root=REPO_ROOT, no_llm=False)
        object.__setattr__(cfg, "api_key", "dummy-test-key")
        object.__setattr__(cfg, "no_llm", False)
        agent = SupportTriageAgent(cfg)

        bad_payload = {
            "status": "replied",
            "product_area": "conversation_management",
            "response": "See https://hallucinated.example.org/help",
            "justification": "Test bad URL",
            "request_type": "product_issue",
            "cited_urls": ["https://hallucinated.example.org/help"],
        }
        ticket = TicketInput(
            row_index=0,
            issue="How can I delete a conversation in Claude?",
            subject="Delete chat",
            company="Claude",
        )
        with patch.object(agent.llm, "complete_json", return_value=bad_payload) as mock_call:
            result = agent.triage_ticket(ticket, debug_dir=None)
            self.assertEqual(mock_call.call_count, 2)  # initial + 1 retry
            self.assertEqual(result.status, "escalated")


if __name__ == "__main__":
    unittest.main()
