"""Unit tests for output schema validation, URL grounding, and retry-once fallback."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from code.config import TriageConfig
from code.llm import SYSTEM_PROMPT, truncate_at_sentence_boundary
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

    def test_inline_link_allowed_if_in_corpus_urls_while_cited_urls_must_be_retrieved(self) -> None:
        corpus_urls = {
            self.chunk.chunk.source_url,
            "https://claude.ai/recents",
        }
        # Inline link in corpus_urls is allowed, and cited_url is from retrieved chunk
        ok_decision = TriageDecision(
            status="replied",
            product_area="conversation_management",
            response="Open https://claude.ai/recents and delete the chat.",
            justification="Grounded in retrieved doc.",
            request_type="product_issue",
            cited_urls=[self.chunk.chunk.source_url],
        )
        self.assertEqual(
            validate_decision(ok_decision, self.allowed_areas, [self.chunk], corpus_urls=corpus_urls),
            [],
        )

        # cited_urls cannot cite a doc that wasn't retrieved even if it's in corpus_urls
        bad_cite = TriageDecision(
            status="replied",
            product_area="conversation_management",
            response="Open https://claude.ai/recents and delete the chat.",
            justification="Grounded.",
            request_type="product_issue",
            cited_urls=["https://claude.ai/recents"],
        )
        errs = validate_decision(bad_cite, self.allowed_areas, [self.chunk], corpus_urls=corpus_urls)
        self.assertTrue(any("Unverified cited_url" in e for e in errs))

    def test_sentence_boundary_truncation_never_splits_url(self) -> None:
        text = (
            "First complete sentence here. "
            "See https://support.hackerrank.com/articles/4811403281-adding-extra-time-for-candidates for details."
        )
        truncated = truncate_at_sentence_boundary(text, max_chars=75)
        self.assertEqual(truncated, "First complete sentence here.")
        self.assertNotIn("https://support.hackerrank.com/articles/48", truncated)

    def test_ticket_input_normalizes_whitespace_and_empty_company_values(self) -> None:
        t1 = TicketInput(0, "  Help needed  ", "  NaN ", " None ")
        self.assertEqual(t1.issue, "Help needed")
        self.assertEqual(t1.subject, "")
        self.assertIsNone(t1.normalized_company)

        t2 = TicketInput(1, "Question", "Subj", "  HackerRank  ")
        self.assertEqual(t2.normalized_company, "hackerrank")

        t3 = TicketInput(2, "Question", "Subj", "nan")
        self.assertIsNone(t3.normalized_company)

    def test_llm_retries_once_then_falls_back_to_escalated(self) -> None:
        cfg = TriageConfig.from_env(repo_root=REPO_ROOT, no_llm=False)
        object.__setattr__(cfg, "api_key", "dummy-test-key")
        object.__setattr__(cfg, "no_llm", False)
        agent = SupportTriageAgent(cfg)

        bad_payload = {
            "status": "replied",
            "product_area": "conversation_management",
            "response": "You can delete a conversation from the header menu.",
            "justification": "Test unknown chunk_id",
            "request_type": "product_issue",
            "cited_chunk_ids": ["nonexistent:doc#999"],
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

    def test_llm_chunk_id_maps_deterministically_to_source_url(self) -> None:
        cfg = TriageConfig.from_env(repo_root=REPO_ROOT, no_llm=False)
        object.__setattr__(cfg, "api_key", "dummy-test-key")
        object.__setattr__(cfg, "no_llm", False)
        agent = SupportTriageAgent(cfg)

        ticket = TicketInput(
            row_index=2,
            issue="How can I delete or rename a conversation in Claude?",
            subject="Delete chat",
            company="Claude",
        )
        ret = agent.retriever.retrieve(ticket.issue, domain="claude", top_k=3)
        top_chunk = ret.chunks[0].chunk

        llm_payload = {
            "status": "replied",
            "product_area": top_chunk.product_area,
            "response": "Open the conversation menu and choose Delete.",
            "justification": "Answered directly from retrieved article.",
            "request_type": "product_issue",
            "cited_chunk_ids": [top_chunk.chunk_id],
        }
        with patch.object(agent.llm, "complete_json", return_value=llm_payload):
            result = agent.triage_ticket(ticket, debug_dir=None)
        self.assertEqual(result.status, "replied")
        self.assertIn(top_chunk.source_url, result.cited_urls)
        self.assertIn(top_chunk.source_url, result.response)

    def test_harmless_out_of_scope_invalid_can_reply_without_citations(self) -> None:
        self.assertIn("invalid", SYSTEM_PROMPT)
        cfg = TriageConfig.from_env(repo_root=REPO_ROOT, no_llm=False)
        object.__setattr__(cfg, "api_key", "dummy-test-key")
        object.__setattr__(cfg, "no_llm", False)
        agent = SupportTriageAgent(cfg)

        ticket = TicketInput(
            row_index=3,
            issue="What is the capital of Peru?",
            subject="Trivia",
            company="None",
        )
        llm_payload = {
            "status": "replied",
            "product_area": "",
            "response": "I'm sorry, this question is outside the scope of HackerRank, Claude, and Visa support.",
            "justification": "Harmless out-of-scope trivia.",
            "request_type": "invalid",
            "cited_chunk_ids": [],
        }
        with patch.object(agent.llm, "complete_json", return_value=llm_payload):
            result = agent.triage_ticket(ticket, debug_dir=None)
        self.assertEqual(result.status, "replied")
        self.assertEqual(result.request_type, "invalid")
        self.assertEqual(result.product_area, "")

    def test_informational_how_to_report_question_replies_when_grounded(self) -> None:
        self.assertIn(
            "If retrieved documents directly answer an informational question",
            SYSTEM_PROMPT,
        )
        cfg = TriageConfig.from_env(repo_root=REPO_ROOT, no_llm=False)
        object.__setattr__(cfg, "api_key", "dummy-test-key")
        object.__setattr__(cfg, "no_llm", False)
        agent = SupportTriageAgent(cfg)

        ticket = TicketInput(
            row_index=4,
            issue="Where do I report a security vulnerability in Anthropic's bug bounty program?",
            subject="Bug bounty info",
            company="Claude",
        )
        ret = agent.retriever.retrieve(ticket.issue, domain="claude", top_k=3)
        top_chunk = ret.chunks[0].chunk
        llm_payload = {
            "status": "replied",
            "product_area": top_chunk.product_area,
            "response": "You can submit vulnerability reports through Anthropic's HackerOne bug bounty program.",
            "justification": "Informational question directly answered by retrieved safeguards documentation.",
            "request_type": "product_issue",
            "cited_chunk_ids": [top_chunk.chunk_id],
        }
        with patch.object(agent.llm, "complete_json", return_value=llm_payload):
            result = agent.triage_ticket(ticket, debug_dir=None)
        self.assertEqual(result.status, "replied")
        self.assertIn(top_chunk.source_url, result.cited_urls)

    def test_llm_error_urls_are_sanitized_from_fallback_justification(self) -> None:
        cfg = TriageConfig.from_env(repo_root=REPO_ROOT, no_llm=False)
        object.__setattr__(cfg, "api_key", "dummy-test-key")
        object.__setattr__(cfg, "no_llm", False)
        agent = SupportTriageAgent(cfg)

        ticket = TicketInput(
            row_index=1,
            issue="How can I delete a conversation in Claude?",
            subject="Delete chat",
            company="Claude",
        )
        with patch.object(
            agent.llm,
            "complete_json",
            side_effect=RuntimeError("LLM HTTP 404: see https://external.example.com/docs"),
        ):
            result = agent.triage_ticket(ticket, debug_dir=None)
            self.assertEqual(result.status, "escalated")
            self.assertNotIn("https://external.example.com", result.justification)


if __name__ == "__main__":
    unittest.main()
