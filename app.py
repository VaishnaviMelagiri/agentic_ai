import os

import streamlit as st
from openai import APIConnectionError, APIStatusError

from agent import build_graph, initial_state


st.set_page_config(
    page_title="Competitive Intelligence Agent",
    page_icon="🔎",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {max-width: 1180px; padding-top: 2rem;}
    [data-testid="stMetric"] {
        background: #f4f7fb;
        border: 1px solid #e2e8f0;
        padding: 1rem;
        border-radius: 0.75rem;
    }
    [data-testid="stMetricLabel"] p,
    [data-testid="stMetricValue"] {
        color: #0f172a;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Competitive Intelligence Agent")
st.caption("A LangGraph research workflow that searches, checks evidence, and builds a sourced report.")

provider = os.getenv("LLM_PROVIDER", "").strip().lower()
if not provider:
    provider = "openai" if os.getenv("OPENAI_API_KEY") else "ollama"
model = {
    "gemini": os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"),
    "ollama": os.getenv("OLLAMA_MODEL", "llama3.2:1b"),
    "openai": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
}.get(provider, "configured by environment")

with st.sidebar:
    st.subheader("Agent configuration")
    st.write(f"**Model provider:** {provider}")
    st.write(f"**Model:** {model}")
    st.caption("Credentials are loaded from `.env` and are never shown in this UI.")
    st.divider()
    st.subheader("Why this is agentic")
    st.markdown(
        """
        - The LLM selects competitors for the requested market.
        - A web-search tool gathers evidence and source URLs.
        - LangGraph checks evidence coverage and retries missing research once.
        - The report is generated from the collected evidence.
        """
    )

st.subheader("Run a competitive analysis")
with st.form("analysis_form"):
    left, right = st.columns(2)
    company = left.text_input("Company", value="Notion")
    industry = right.text_input(
        "Industry",
        value="productivity and collaboration software",
    )
    submitted = st.form_submit_button(
        "Research competitors",
        type="primary",
        use_container_width=True,
    )

if submitted:
    for key in ("agent_result", "agent_trace", "agent_request"):
        st.session_state.pop(key, None)

    graph = build_graph()
    state = initial_state(company.strip(), industry.strip())
    latest_update = {}
    trace = []
    progress = st.progress(0, text="Starting the LangGraph workflow")

    with st.status("Agent is running the research workflow...", expanded=True) as status:
        try:
            stage_progress = {
                "identify": 15,
                "research": 40,
                "analyze": 75,
                "report": 95,
            }
            for update in graph.stream(
                state,
                stream_mode="updates",
                config={"recursion_limit": 30},
            ):
                node, changes = next(iter(update.items()))
                if "competitor_analyses" in changes:
                    previous = latest_update.get("competitor_analyses", {})
                    latest_update["competitor_analyses"] = {
                        **previous,
                        **changes["competitor_analyses"],
                    }
                latest_update.update({
                    key: value
                    for key, value in changes.items()
                    if key != "competitor_analyses"
                })

                if node == "identify":
                    detail = "Selected competitors: " + ", ".join(changes["competitors"])
                elif node == "research":
                    sources = changes["sources"]
                    attempts = changes["research_attempts"]
                    covered = {source["competitor"] for source in sources}
                    missing = [
                        name for name in latest_update.get("competitors", [])
                        if name not in covered
                    ]
                    detail = (
                        f"Web-search attempt {attempts}: gathered {len(sources)} sources."
                    )
                    if missing and attempts < 2:
                        detail += " Retrying missing evidence for: " + ", ".join(missing)
                    elif missing:
                        detail += " No results found for: " + ", ".join(missing)
                elif node == "analyze":
                    competitor = next(iter(changes["competitor_analyses"]))
                    completed = len(latest_update["competitor_analyses"])
                    total = len(latest_update["competitors"])
                    detail = f"Analyzed {competitor} ({completed}/{total}) using search evidence."
                    progress_value = 40 + int(40 * completed / total)
                else:
                    detail = "Generated the final report."

                trace.append({"node": node, "detail": detail})
                status.write(f"**{node.title()}** — {detail}")
                progress.progress(
                    progress_value if node == "analyze" else stage_progress.get(node, 95),
                    text=f"LangGraph node: {node}",
                )
        except APIStatusError as exc:
            status.update(label="Model request failed", state="error", expanded=False)
            st.error(
                f"The {provider} API returned HTTP {exc.status_code}: {exc}"
            )
        except APIConnectionError as exc:
            status.update(label="Model connection failed", state="error", expanded=False)
            st.error(f"Could not connect to the configured model provider: {exc}")
        except RuntimeError as exc:
            status.update(label="Research failed", state="error", expanded=False)
            st.error(str(exc))
        else:
            progress.progress(100, text="Research complete")
            status.update(label="Analysis complete", state="complete", expanded=False)
            st.session_state["agent_result"] = latest_update
            st.session_state["agent_trace"] = trace
            st.session_state["agent_request"] = {
                "company": company.strip(),
                "industry": industry.strip(),
            }

result = st.session_state.get("agent_result")
if result:
    request = st.session_state["agent_request"]
    st.divider()
    st.header(f"Competitive analysis: {request['company']}")
    metrics = st.columns(3)
    metrics[0].metric("Competitors", len(result.get("competitors", [])))
    metrics[1].metric("Web sources", len(result.get("sources", [])))
    metrics[2].metric("Evidence passes", result.get("research_attempts", 0))

    report_tab, sources_tab, trace_tab = st.tabs(
        ["Final report", "Research sources", "Agent execution trace"]
    )
    with report_tab:
        if result.get("invalid_citations"):
            st.warning(
                "The model produced citation labels not found in the source list. "
                "They are marked as unverified; check the linked sources before "
                "presenting those claims."
            )
        st.markdown(result.get("final_report", "No report was returned."))
    with sources_tab:
        for source in result.get("sources", []):
            with st.expander(f"[{source['id']}] {source['competitor']} — {source['title']}"):
                st.write(source["snippet"])
                st.link_button("Open source", source["url"])
    with trace_tab:
        st.graphviz_chart(
            """
            digraph Agent {
                rankdir=LR;
                node [shape=box, style="rounded,filled", fillcolor="#eef4ff"];
                identify [label="LLM selects competitors"];
                research [label="Web-search tool"];
                analyze [label="Analyze each competitor"];
                report [label="Report generation"];
                identify -> research;
                research -> analyze [label="evidence found"];
                research -> research [label="retry once if missing"];
                analyze -> analyze [label="next competitor"];
                analyze -> report [label="all analyzed"];
            }
            """,
            use_container_width=True,
        )
        for event in st.session_state.get("agent_trace", []):
            st.markdown(f"- **{event['node'].title()}** — {event['detail']}")
