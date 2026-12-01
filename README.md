# Agentic Competitive Intelligence

A small, evidence-guided competitive research project built with **LangGraph**.
Enter a company and industry to identify competitors, search the public web,
analyze available evidence, and generate a structured report with source links.
The Streamlit interface makes each workflow step visible.

> **Important:** This project is a research aid, not a source of verified business
> advice. Search results and model-generated analysis can be incomplete or
> inaccurate. Review the linked sources before relying on the report.

## What it does

- Uses the configured language model to select five competitors.
- Searches the web with DDGS; no separate search API key is required.
- Checks whether each competitor has search evidence and retries missing
  research once.
- Analyzes competitors one at a time and shows progress in the UI.
- Generates an executive summary, comparison table, market opportunities,
  recommendations, and threat assessment.
- Displays source links and a LangGraph execution trace.
- Checks citation labels against the source list and marks unknown labels as
  unverified.

## Workflow

```mermaid
flowchart TD
    A[Select competitors with LLM] --> B[Search the web]
    B -->|Evidence missing; first pass| B
    B -->|Research complete or retried| C[Analyze each competitor]
    C -->|More competitors| C
    C -->|All analyzed| D[Generate sourced report]
```

The workflow is a predefined graph with conditional loops; it is not an
unrestricted autonomous agent. The model selects competitors and analyzes
evidence, while the graph controls research retries and report generation.

## Requirements

- Python 3.10 or newer
- Internet access for web search and hosted model providers
- One model provider:
  - Ollama running locally, or
  - a Gemini API key, or
  - an OpenAI API key

## Quick start

Clone the repository and install dependencies:

```bash
git clone https://github.com/VaishnaviMelagiri/agentic_ai.git
cd agentic_ai
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp -n env.example .env
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

Edit `.env` to select and configure a model provider, then start the UI:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (usually <http://localhost:8501>). If
that port is already in use, Streamlit will select another available port.

## Configure a model provider

The included `env.example` selects Ollama. Change `LLM_PROVIDER` in `.env` to
the provider you want to use. The API key is read from the environment and is
never displayed in the UI.

### Gemini (Google AI Studio)

Create a key in [Google AI Studio](https://aistudio.google.com/apikey), then
configure:

```dotenv
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=gemini-3.1-flash-lite
```

The app calls Gemini through Google's OpenAI-compatible API endpoint using
LangChain's `ChatOpenAI` client. Model names, availability, quotas, and data
policies can change; check Google's current terms and avoid sending sensitive
information.

### Ollama (local)

Install and start [Ollama](https://ollama.com/download), then pull a model:

```bash
ollama pull llama3.2:1b
```

If Ollama is not already running as a service, start it in a separate terminal:

```bash
ollama serve
```

Configure `.env`:

```dotenv
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_MODEL=llama3.2:1b
```

Use a model name that is installed in Ollama (`ollama list`). Small local models
may produce less reliable structured reports.

### OpenAI

Set an OpenAI API key and model in `.env`:

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=your_api_key
OPENAI_MODEL=gpt-4o-mini
```

No OpenAI key is needed when using Gemini or Ollama.

## Run from the command line

The same LangGraph workflow can run without the Streamlit UI:

```bash
python agent.py --company "Notion" --industry "productivity software"
python agent.py --company "Stripe" --industry "payment processing"
```

## Project layout

```text
agent.py              Model configuration, web-search tool, LangGraph workflow, CLI
app.py                Streamlit interface and live execution trace
tests/test_agent.py   Unit tests for search, routing, and citation validation
env.example           Example provider configuration (copy to .env)
requirements.txt      Python dependencies
```

## Run tests

The unit tests mock the model and web-search calls, so they do not need API
keys or network access:

```bash
python -m unittest discover -s tests -v
```

## Troubleshooting

- **Missing API key:** Confirm `LLM_PROVIDER` matches the provider and its key
  variable is set in `.env`.
- **Ollama connection error:** Confirm Ollama is running and the configured
  model appears in `ollama list`.
- **Gemini 503 or rate limit:** The provider may be temporarily busy or the
  project may have reached its quota. Retry later or switch to Ollama.
- **Search returns no evidence:** Check internet access. The workflow retries
  missing competitor research once; if no sources are found, the report should
  identify the evidence gap rather than claim verified facts.
- **Port already in use:** Use the local URL printed in Streamlit's terminal.

## Privacy and source quality

The app sends prompts to the selected model provider and search queries to the
web-search service. Do not commit `.env` or send confidential information to
third-party providers. Search snippets and citations help trace claims, but
they do not guarantee that a claim is correct; verify important details at the
linked source.
