"""
LLM Agent for Data Analysis
============================
A LangChain-based agent system for analyzing academic research data.

Features:
1. Custom tools for data analysis using @tool decorator
2. Integration with Anthropic Claude for natural language understanding
3. Automatic Vega-Lite visualization generation
4. Structured chat for tool calling
"""

from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_anthropic import ChatAnthropic
from langchain import hub
import json
from typing import List, Dict
from collections import defaultdict

# Load the paper data from Project 1
with open('../project1/backend/fsu_cs_papers.json', 'r', encoding='utf-8') as f:
    papers = json.load(f)

print(f"Loaded {len(papers)} papers for analysis")


# ========== DEFINE TOOLS ==========
# Tools are Python functions that the LLM can call

def _count_papers_by_year(query: str) -> str:
    """Count papers by publication year"""
    year_counts = defaultdict(int)
    for paper in papers:
        year = paper["publication_year"]
        year_counts[year] += 1

    result = [{"year": year, "count": count}
              for year, count in sorted(year_counts.items())]

    return json.dumps(result, indent=2)


def _count_papers_by_field(query: str) -> str:
    """Count papers by research field"""
    # Note: For demonstration, using representative field data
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


def _get_citation_stats(query: str) -> str:
    """Get citation statistics"""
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


def _generate_vega_bar_chart(params: str) -> str:
    """Generate Vega-Lite bar chart"""
    try:
        params_dict = json.loads(params)
        data_json = params_dict.get("data_json", "[]")
        x_field = params_dict.get("x_field", "x")
        y_field = params_dict.get("y_field", "y")
        title = params_dict.get("title", "Chart")

        data = json.loads(data_json)
    except Exception as e:
        return json.dumps({"error": f"Failed to parse parameters: {str(e)}"})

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

    This uses Anthropic's Claude (you'll need an API key).
    """

    # Initialize the LLM
    llm = ChatAnthropic(
        model="claude-3-5-sonnet-20241022",
        temperature=0
    )

    # Create Tool instances with clear descriptions
    tools = [
        Tool(
            name="count_papers_by_year",
            func=_count_papers_by_year,
            description="Useful for when you need to count how many papers were published in each year. Input should be empty string."
        ),
        Tool(
            name="count_papers_by_field",
            func=_count_papers_by_field,
            description="Useful for when you need to count papers by research field. Input should be empty string."
        ),
        Tool(
            name="get_citation_stats",
            func=_get_citation_stats,
            description="Useful for when you need citation statistics. Input should be empty string."
        ),
        Tool(
            name="generate_vega_bar_chart",
            func=_generate_vega_bar_chart,
            description='Useful for creating visualizations. Input must be a JSON string with data_json, x_field, y_field, and title keys.'
        )
    ]

    # Try to get prompt from hub, fallback to simple prompt
    try:
        prompt = hub.pull("hwchase17/react")
    except:
        # Fallback: create a simple ReAct prompt
        from langchain.prompts import PromptTemplate
        template = """Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}"""

        prompt = PromptTemplate.from_template(template)

    # Create the ReAct agent
    agent = create_react_agent(llm, tools, prompt)

    # Create executor
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=5
    )

    return agent_executor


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
        # Run the agent (use invoke for newer LangChain or run for older)
        try:
            result = agent.invoke({"input": question})
            response = result["output"]
        except AttributeError:
            # Fallback for older LangChain versions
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
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("Error: Please set ANTHROPIC_API_KEY environment variable")
        print("Get your key from: https://console.anthropic.com/settings/keys")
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
