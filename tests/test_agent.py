import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage
from ddgs.exceptions import DDGSException

from agent import (
    build_graph,
    initial_state,
    research_competitors,
    route_after_analysis,
    route_after_research,
    search_web,
    validate_report_citations,
)


class ResearchRoutingTests(unittest.TestCase):
    def test_search_tries_automatic_backend_before_specific_backends(self):
        results = [{"title": "Walmart", "href": "https://walmart.com", "body": "Retail"}]

        with patch("agent.DDGS") as ddgs:
            ddgs.return_value.text.side_effect = [
                DDGSException("No results found."),
                results,
            ]

            self.assertEqual(search_web("Walmart retail"), results)

        self.assertEqual(
            [
                call.kwargs["backend"]
                for call in ddgs.return_value.text.call_args_list
            ],
            ["auto", "google"],
        )

    def test_search_returns_empty_when_all_backends_have_no_results(self):
        with patch("agent.DDGS") as ddgs:
            ddgs.return_value.text.side_effect = DDGSException("No results found.")

            self.assertEqual(search_web("unknown product query"), [])

        self.assertEqual(
            [
                call.kwargs["backend"]
                for call in ddgs.return_value.text.call_args_list
            ],
            ["auto", "google", "bing", "duckduckgo"],
        )

    def test_search_surfaces_backend_failures(self):
        with patch("agent.DDGS") as ddgs:
            ddgs.return_value.text.side_effect = DDGSException("Request timed out.")

            with self.assertRaisesRegex(RuntimeError, "auto: Request timed out"):
                search_web("Walmart retail")

    def test_report_citations_must_match_source_catalog(self):
        report = "Supported [S1], invented [Asana Analysis], missing [S2]."
        sources = [{"id": "S1"}]

        validated, invalid = validate_report_citations(report, sources)

        self.assertEqual(
            validated,
            "Supported [S1], invented [unverified citation], "
            "missing [unverified citation].",
        )
        self.assertEqual(invalid, ["[Asana Analysis]", "[S2]"])

    def test_analysis_repeats_until_each_competitor_is_processed(self):
        state = initial_state("Acme", "software")
        state["competitors"] = ["Alpha", "Beta"]

        self.assertEqual(route_after_analysis(state), "analyze")
        state["analysis_index"] = 2
        self.assertEqual(route_after_analysis(state), "report")

    def test_retries_when_competitor_has_no_sources(self):
        state = initial_state("Acme", "software")
        state["competitors"] = ["Alpha", "Beta"]
        state["research_attempts"] = 1
        state["sources"] = [
            {
                "id": "S1",
                "competitor": "Alpha",
                "title": "Alpha official site",
                "url": "https://alpha.example",
                "snippet": "Product details",
            }
        ]

        self.assertEqual(route_after_research(state), "research")

    def test_proceeds_after_one_retry_even_if_evidence_is_still_missing(self):
        state = initial_state("Acme", "software")
        state["competitors"] = ["Alpha"]
        state["research_attempts"] = 2

        self.assertEqual(route_after_research(state), "analyze")

    def test_retry_searches_only_competitors_without_sources(self):
        state = initial_state("Acme", "software")
        state["competitors"] = ["Alpha", "Beta"]
        state["research_attempts"] = 1
        state["sources"] = [
            {
                "id": "S1",
                "competitor": "Alpha",
                "title": "Alpha official site",
                "url": "https://alpha.example",
                "snippet": "Product details",
            }
        ]
        search_results = [
            {
                "title": "Beta official site",
                "href": "https://beta.example",
                "body": "Beta product details",
            }
        ]

        with patch(
            "agent.search_web",
            return_value=search_results,
        ) as search:
            update = research_competitors(state)

        search.assert_called_once_with(
            "Beta official website products features"
        )
        self.assertEqual(update["research_attempts"], 2)
        self.assertEqual(
            [source["competitor"] for source in update["sources"]],
            ["Alpha", "Beta"],
        )

    def test_graph_uses_search_evidence_before_reporting(self):
        competitors = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"]

        class FakeLLM:
            def invoke(self, messages):
                prompt = messages[-1].content
                if "List 5 main competitors:" in prompt:
                    return AIMessage(content=", ".join(competitors))
                if "Web evidence:" in prompt:
                    return AIMessage(content="Evidence-backed analysis [S1].")
                return AIMessage(
                    content="Final report [S1] with invalid label [Asana Analysis]."
                )

        def fake_search(query):
            name = query.split()[0]
            return [{
                "title": f"{name} official product page",
                "href": f"https://example.com/{name.lower()}",
                "body": f"{name} product and feature evidence.",
            }]

        with (
            patch("agent.get_llm", return_value=FakeLLM()),
            patch("agent.search_web", side_effect=fake_search),
        ):
            result = build_graph().invoke(initial_state("Acme", "software"))

        self.assertEqual(result["competitors"], competitors)
        self.assertEqual(len(result["sources"]), 5)
        self.assertEqual(len(result["competitor_analyses"]), 5)
        self.assertIn("[S1]", result["final_report"])
        self.assertIn("[unverified citation]", result["final_report"])
        self.assertEqual(result["invalid_citations"], ["[Asana Analysis]"])


if __name__ == "__main__":
    unittest.main()
