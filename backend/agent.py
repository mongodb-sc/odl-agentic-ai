"""
SampleStore AI Agent — basic LangGraph implementation.

Graph:
  [START] → chat → [END]

A single node that passes the conversation history to the LLM and returns
the response. No tools yet — just a working chat loop over LangGraph.
"""

from langchain_anthropic import ChatAnthropic
from langgraph.graph import StateGraph, MessagesState, START, END

from backend.config import LLM_GW_API_KEY, LLM_GW_BASE_URL, LLM_MODEL

# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------

llm = ChatAnthropic(
    model=LLM_GW_BASE_URL + "/v1",  # base_url handles routing
    api_key=LLM_GW_API_KEY,
    base_url=LLM_GW_BASE_URL,
    model_name=LLM_MODEL,
    default_headers={"api-key": LLM_GW_API_KEY},
    max_tokens=2048,
)

SYSTEM_PROMPT = """You are the SampleStore Incident & Readiness Agent — an AI assistant \
for operations teams managing a retail payment terminal network across Indonesia.

You help operators:
- Understand current store health and incidents
- Investigate terminal issues, payment failures, and degradations
- Find relevant runbooks and known issues
- Decide what actions to take next

Be concise, factual, and operational in tone. When you don't have live data, \
say so clearly and suggest what to look at."""

# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def chat_node(state: MessagesState) -> dict:
    """Single chat node: prepend system prompt and call the LLM."""
    from langchain_core.messages import SystemMessage

    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------


def build_agent():
    graph = StateGraph(MessagesState)
    graph.add_node("chat", chat_node)
    graph.add_edge(START, "chat")
    graph.add_edge("chat", END)
    return graph.compile()


# Singleton — compiled once, reused across Streamlit reruns
_agent = None


def get_agent():
    global _agent
    if _agent is None:
        _agent = build_agent()
    return _agent
