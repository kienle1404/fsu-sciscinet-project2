# Project 2 - LLM Agent

LangChain-powered chatbot for analyzing FSU CS research data with natural language queries.

## Overview

This project provides an AI-powered interface for data analysis:
1. **LangChain Agent**: Single-agent system with function calling
2. **Custom Tools**: 4 specialized tools for research data analysis
3. **Vega-Lite Visualization**: Automated chart generation from queries
4. **Web Interface**: FastAPI-based chat application

## Setup Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Anthropic API Key

```bash
# Windows (Command Prompt)
set ANTHROPIC_API_KEY=sk-ant-your-key-here

# Windows (PowerShell)
$env:ANTHROPIC_API_KEY="sk-ant-your-key-here"

# Mac/Linux
export ANTHROPIC_API_KEY=sk-ant-your-key-here
```

Get your API key from: https://console.anthropic.com/settings/keys

### 3. Test the Agent (Command Line)

```bash
python agent.py
```

Runs test queries to verify agent functionality.

### 4. Start the Web Interface

```bash
python app.py
```

Access at: `http://localhost:8000`

## Architecture

### agent.py (Core Logic)

```python
# Tool definition using @tool decorator
@tool
def count_papers_by_year() -> str:
    """Count papers by year"""
    # Data processing logic
    return json.dumps(result)

# Agent initialization with Claude
agent = initialize_agent(
    tools=[count_papers_by_year, count_papers_by_field, ...],
    llm=ChatAnthropic(model="claude-3-5-sonnet-20241022"),
    agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION
)

# Query processing
response = agent.run("Show me papers by year")
```

### app.py (Web Server)

```python
@app.post("/chat")
async def chat(request: ChatRequest):
    """Process user queries and return results with visualizations"""
    result = query_agent(agent, request.message)
    return ChatResponse(
        response=result["response"],
        vega_spec=result.get("vega_spec")
    )
```

## Available Tools

| Tool | Functionality |
|------|--------------|
| `count_papers_by_year` | Publication count aggregation by year |
| `count_papers_by_field` | Research field distribution analysis |
| `get_citation_stats` | Statistical analysis (mean, median, max) |
| `generate_vega_bar_chart` | Vega-Lite specification generation |

## Query Examples

- "Show me the number of papers by year"
- "Show me papers by research field"
- "What are the citation statistics?"
- "Create a bar chart of papers by year"

## File Structure

```
project2-llm/
├── agent.py             # LangChain agent implementation
├── app.py               # FastAPI web server
├── requirements.txt     # Python dependencies
└── README.md           # Documentation
```

## Technical Details

- **Agent Framework**: LangChain with structured chat
- **LLM**: Claude 3.5 Sonnet (Anthropic)
- **Web Framework**: FastAPI with CORS support
- **Visualization**: Vega-Lite grammar

## Troubleshooting

**Error: "No module named 'langchain'"**
- Solution: `pip install -r requirements.txt`

**Error: "Anthropic API key not found"**
- Solution: Set `ANTHROPIC_API_KEY` environment variable

**Error: "RateLimitError"**
- Solution: Rate limit reached - wait and retry

**Agent provides incorrect answers**
- Solution: LLM responses vary - rephrase query for better results

## API Endpoints

- `GET /` - Web interface
- `POST /chat` - Chat message processing
  - Request: `{"message": "your query"}`
  - Response: `{"response": "text", "vega_spec": {...}}`

## Integration Options

Can be extended to use:
- Other LLM providers (OpenAI, local models)
- Custom data sources
- Additional visualization types
- Multi-agent workflows (LangGraph)
