import io
import unittest
from contextlib import redirect_stderr
from unittest.mock import Mock, call, patch

from deep_research import Configuration, DeepResearcher, main


class LoopLimitTests(unittest.TestCase):
    def test_configuration_requires_at_least_one_search(self):
        for count in (0, -1):
            with self.subTest(count=count), self.assertRaises(ValueError):
                Configuration(max_web_research_loops=count)

    @patch("deep_research.DeepResearcher.run_research", return_value="")
    def test_cli_rejects_nonpositive_limits_before_research(self, run):
        for count in ("0", "-1"):
            stderr = io.StringIO()
            with self.subTest(count=count), redirect_stderr(stderr):
                argv = ["deep_research.py", "topic", "--max-loops", count]
                with patch("sys.argv", argv), self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)
                self.assertIn("--max-loops must be at least 1", stderr.getvalue())
        run.assert_not_called()


class ResearchLoopTests(unittest.TestCase):
    @patch("deep_research.console.print")
    def test_only_generate_follow_ups_for_remaining_searches(self, _print):
        researcher = DeepResearcher(Configuration(max_web_research_loops=2))
        researcher.generate_query = Mock(return_value="initial")
        researcher.web_research = Mock(return_value=("results", ["source"]))
        researcher.summarize_sources = Mock(side_effect=["first summary", "final summary"])
        researcher.reflect_on_summary = Mock(return_value="follow-up")

        report = researcher.run_research("topic")

        researcher.reflect_on_summary.assert_called_once_with("topic", "first summary")
        self.assertEqual(
            researcher.web_research.call_args_list,
            [call("initial", 0), call("follow-up", 1)],
        )
        self.assertIn("final summary", report)


class PerplexitySearchTests(unittest.TestCase):
    @patch("deep_research.requests.post")
    def test_uncited_answer_keeps_content_without_inventing_a_source(self, post):
        researcher = DeepResearcher(Configuration(search_api="perplexity"))
        for fields in ({}, {"citations": []}, {"citations": None}):
            with self.subTest(fields=fields):
                post.return_value.json.return_value = {
                    "choices": [{"message": {"content": "An answer"}}],
                    **fields,
                }

                summary, sources = researcher.web_research("topic", 0)

                self.assertIn("An answer", summary)
                self.assertNotIn("URL:", summary)
                self.assertEqual(sources, ["* **Perplexity Search 1 (no citations)**"])

    @patch("deep_research.requests.post")
    def test_cited_answer_lists_sources_in_order(self, post):
        researcher = DeepResearcher(Configuration(search_api="perplexity"))
        post.return_value.json.return_value = {
            "choices": [{"message": {"content": "An answer"}}],
            "citations": ["https://example.org/a", "https://example.org/b"],
        }

        summary, sources = researcher.web_research("topic", 1)

        self.assertEqual(summary.count("An answer"), 1)
        self.assertEqual(sources, [
            "* **Perplexity Search 2, Source 1**\n\n    <https://example.org/a>\n"
            "* **Perplexity Search 2, Source 2**\n\n    <https://example.org/b>"
        ])
