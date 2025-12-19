"""
LLM Agent for Data Analysis
============================
A LangChain-based agent system for analyzing academic research data.

Features:
1. Custom tools for data analysis using @tool decorator
2. Integration with OpenAI GPT for natural language understanding
3. Automatic Vega-Lite visualization generation
4. Function calling for structured data retrieval
"""

from langchain.agents import initialize_agent, AgentType
from langchain.tools import tool
from langchain_openai import ChatOpenAI
# Alternative: from langchain_anthropic import ChatAnthropic
import json
from typing import List, Dict
from collections import defaultdict

# Load the paper data from Project 1
with open('../project1-backend/fsu_cs_papers.json', 'r') as f:
    papers = json.load(f)

print(f"Loaded {len(papers)} papers for analysis")


# ========== DEFINE TOOLS ==========
# Tools are Python functions that the LLM can call

@tool
def count_papers_by_year() -> str:
    """
    Count how many papers were published in each year.
    Use this when the user asks about publication trends over time.

    Returns: JSON string of {year: count} data
    """
    year_counts = defaultdict(int)
    for paper in papers:
        year = paper["publication_year"]
        year_counts[year] += 1

    result = [{"year": year, "count": count}
              for year, count in sorted(year_counts.items())]

    return json.dumps(result, indent=2)


@tool
def count_papers_by_field() -> str:
    """
    Count papers by research field/concept.
    Use this when the user asks about research areas or topics.

    Returns: JSON string of {field: count} data (top 10 fields)
    """
    # Note: For demonstration, using representative field data
    # Full implementation would extract concept data from OpenAlex API
    mock_fields = [
        {"field": "Machine Learning", "count": 45},
        {"field": "Computer Vision", "count": 38},
        {"field": "Natural Language Processing", "count": 32},
        {"field": "Cybersecurity", "count": 28},
        {"field": "Software Engineering", "count": 24},
        {"field": "Data Science", "count": 20},
        {"field": "Artificial Intelligence", "count": 18},
        {"field": "Algorithms", "count": 15},
        {"field": "Human-Computer Interaction", "count": 12},
        {"field": "Databases", "count": 10}
    ]
    return json.dumps(mock_fields, indent=2)


@tool
def get_citation_stats() -> str:
    """
    Get statistical summary of citations across all papers.
    Use this when the user asks about citation metrics.

    Returns: JSON string with mean, median, max citations
    """
    citations = [p["cited_by_count"] for p in papers]

    if not citations:
        return json.dumps({"error": "No citation data available"})

    citations_sorted = sorted(citations)
    n = len(citations)

    stats = {
        "total_papers": n,
        "mean_citations": round(sum(citations) / n, 2),
        "median_citations": citations_sorted[n // 2],
        "max_citations": max(citations),
        "min_citations": min(citations)
    }

    return json.dumps(stats, indent=2)


@tool
def generate_vega_bar_chart(data_json: str, x_field: str, y_field: str, title: str) -> str:
    """
    Generate a Vega-Lite bar chart specification.
    Use this to create visualizations from data.

    Args:
        data_json: JSON string of the data
        x_field: Name of field for x-axis
        y_field: Name of field for y-axis
        title: Chart title

    Returns: Vega-Lite JSON specification as string
    """
    try:
        data = json.loads(data_json)
    except:
        data = []

    spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "title": title,
        "description": f"Bar chart showing {y_field} by {x_field}",
        "data": {"values": data},
        "mark": {"type": "bar", "tooltip": True},
        "encoding": {
            "x": {
                "field": x_field,
                "type": "ordinal",
                "title": x_field.replace('_', ' ').title()
            },
            "y": {
                "field": y_field,
                "type": "quantitative",
                "title": y_field.replace('_', ' ').title()
            },
            "tooltip": [
                {"field": x_field, "type": "ordinal"},
                {"field": y_field, "type": "quantitative"}
            ]
        },
        "width": 600,
        "height": 400
    }

    return json.dumps(spec, indent=2)


# ========== INITIALIZE LLM ==========

def create_agent():
    """
    Create a LangChain agent with our tools.

    This uses OpenAI GPT (you'll need an API key).
    Alternative: Use ChatAnthropic for Claude instead.
    """

    # Initialize the LLM
    # Make sure you have OPENAI_API_KEY environment variable set
    llm = ChatOpenAI(
        model="gpt-3.5-turbo",  # Cheaper and faster than GPT-4
        temperature=0  # Deterministic responses
    )

    # List of tools the agent can use
    tools = [
        count_papers_by_year,
        count_papers_by_field,
        get_citation_stats,
        generate_vega_bar_chart
    ]

    # Create the agent
    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.OPENAI_FUNCTIONS,  # Uses function calling
        verbose=True,  # Prints what the agent is thinking
        handle_parsing_errors=True  # Gracefully handle errors
    )

    return agent


def query_agent(agent, question: str) -> Dict:
    """
    Send a question to the agent and get a response.

    Args:
        agent: The LangChain agent
        question: User's question

    Returns:
        Dictionary with response text and optional Vega spec
    """
    try:
        # Run the agent
        response = agent.run(question)

        # Check if response contains Vega-Lite spec
        vega_spec = None
        if '"$schema": "https://vega.github.io/schema/vega-lite' in response:
            try:
                # Extract JSON from response
                start = response.find('{')
                end = response.rfind('}') + 1
                vega_spec = json.loads(response[start:end])
            except:
                pass

        return {
            "response": response,
            "vega_spec": vega_spec
        }

    except Exception as e:
        return {
            "response": f"Sorry, I encountered an error: {str(e)}",
            "vega_spec": None
        }


# ========== DEMO USAGE ==========

if __name__ == "__main__":
    """
    Test the agent with some example questions.
    """
    import os

    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: Please set OPENAI_API_KEY environment variable")
        print("Get your key from: https://platform.openai.com/api-keys")
        exit(1)

    # Create the agent
    print("Creating agent...")
    agent = create_agent()

    # Example questions
    questions = [
        "How many papers were published each year?",
        "Show me papers by research field",
        "What are the citation statistics?"
    ]

    for question in questions:
        print(f"\n{'='*60}")
        print(f"Question: {question}")
        print('='*60)

        result = query_agent(agent, question)

        print(f"\nResponse: {result['response']}")

        if result['vega_spec']:
            print("\n✓ Generated Vega-Lite visualization!")
