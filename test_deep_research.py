import unittest
from unittest.mock import Mock, call, patch

from deep_research import Configuration, DeepResearcher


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
