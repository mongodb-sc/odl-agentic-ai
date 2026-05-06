"""
SampleStore AI Agent — LangGraph implementation with router + planner.

Graph:
  [START] → router → chat → [END]
                   → planner → [END]

Nodes:
  - router: Lightweight LLM (Haiku) classifies if the user needs live data or not.
  - chat: Conversational node for general questions, greetings, explanations.
  - planner: Two-step process:
      Step 1 (Haiku): Vector-search registry, pick view, generate query plan.
      Step 2 (Sonnet): Translate query plan into MongoDB pipeline.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Literal

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, AIMessage, HumanMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from pydantic import BaseModel, Field

from backend.config import (
    LLM_GW_API_KEY,
    LLM_GW_BASE_URL,
    LLM_MODEL,
    LLM_MODEL_LIGHT,
    get_db,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# LLMs
# ---------------------------------------------------------------------------

llm_main = ChatAnthropic(
    model=LLM_MODEL,
    api_key=LLM_GW_API_KEY,
    base_url=LLM_GW_BASE_URL,
    default_headers={"api-key": LLM_GW_API_KEY},
    max_tokens=2048,
)

llm_light = ChatAnthropic(
    model=LLM_MODEL_LIGHT,
    api_key=LLM_GW_API_KEY,
    base_url=LLM_GW_BASE_URL,
    default_headers={"api-key": LLM_GW_API_KEY},
    max_tokens=512,
)

# ---------------------------------------------------------------------------
# Structured output schemas
# ---------------------------------------------------------------------------


class RouteDecision(BaseModel):
    """Router output: where to send the user's message."""
    route: Literal["chat", "plan"] = Field(
        description=(
            "'chat' for greetings, general questions, explanations, or anything "
            "that does NOT require querying live operational data. "
            "'plan' for questions that need real-time data from the ODL "
            "(store health, transactions, incidents, terminals, deployments)."
        )
    )
    reasoning: str = Field(description="One sentence explaining why this route was chosen.")


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

ROUTER_SYSTEM_PROMPT = """\
You are a routing classifier for the SampleStore operations agent.

Your job: decide if the user's message requires querying live operational data, or can be answered conversationally.

Route to "plan" if the user is asking about:
- Current store health, status, or availability
- Transaction volumes, decline rates, success rates
- Revenue at risk or financial exposure
- Active incidents or outages
- Terminal statuses (online/offline/degraded)
- Troubleshooting steps, runbooks, or how to handle specific errors
- Known issues with specific terminal models or services
- Anything that needs real-time numbers or operational knowledge from the database

Route to "chat" if the user is asking about:
- Greetings, small talk
- General explanations (what is X, how does Y work) that don't need DB lookup
- Opinions or recommendations not requiring live data
- Follow-up clarifications on previous answers

When in doubt, route to "plan" — it's better to query data and find nothing than to miss a data question."""

CHAT_SYSTEM_PROMPT = """\
You are the SampleStore Incident & Readiness Agent — an AI assistant \
for operations teams managing a retail payment terminal network across Indonesia.

You help operators:
- Understand current store health and incidents
- Investigate terminal issues, payment failures, and degradations
- Find relevant runbooks and known issues
- Decide what actions to take next

Be concise, factual, and operational in tone. When you don't have live data, \
say so clearly and suggest what to look at.

You are currently in CHAT mode — answering general questions without querying \
live data. If the user asks something that needs real-time data, let them know \
you'd need to check the system."""

QUERY_PLAN_SYSTEM_PROMPT = """\
You are the query planner for the SampleStore operations agent.

You will receive:
1. The user's question
2. Matching views from the semantic registry

Your ONLY job: select the best view and produce a query plan. Do NOT generate \
any MongoDB pipeline — that will be done in a separate step.

Output ONLY valid JSON:
{
  "view": "<view_id>",
  "operation": "<one of the view's operations>",
  "time": {"preset": "<time_preset>"},
  "dimensions": ["<field1>", "<field2>"],
  "measures": ["<measure_id1>", "<measure_id2>"],
  "filters": {"<field>": "<value or {$op: value}>"},
  "sort": {"field": "<field>", "order": "asc|desc"},
  "limit": <number>
}

Rules:
- "view" MUST be one of the view IDs provided.
- "operation" MUST be one of the view's declared operations.
- "dimensions" MUST only use values from dimensions_allowed.
- "measures" MUST only use values from measures_allowed.
- "filters" keys MUST only use fields from filters.allowed.
- "time" is required if time_constraints.required is true.
- "limit" must not exceed limits.max.
- Omit optional fields if not needed.
- Stick to ONE view only.

Time presets: last_5m, last_15m, last_30m, last_1h, last_2h, last_4h, last_12h, last_24h, last_48h, last_7d, last_30d"""

PIPELINE_GEN_SYSTEM_PROMPT = """\
You are a MongoDB pipeline generator.

You receive a query plan and the view definition. Translate the query plan into \
a valid MongoDB aggregate pipeline.

Output ONLY valid JSON:

For single-collection views:
{"database": "samplestore", "collection": "<collection>", "stages": [...]}

For composite views (with composite_queries in the view):
[
  {"database": "samplestore", "collection": "<col1>", "stages": [...]},
  {"database": "samplestore", "collection": "<col2>", "stages": [...]}
]

Rules:
- Use valid MongoDB aggregation syntax. All stage names and operators must be $-prefixed.
- Only use stages from the view's allowed_stages.
- Only query collections from collections_allowed.
- Always include a $limit stage.
- For "latest_per_group" strategy: $sort timestamp desc → $group with $first.
- For time presets, compute actual UTC datetime from current time provided.
- Filter early ($match before $group when possible).
- For computed measures (success_rate, decline_rate), use $group + $project \
  with $cond and $divide."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def search_semantic_registry(query: str, top_k: int = 3) -> list[dict]:
    """Vector search the semantic_registry collection for matching views."""
    db = get_db()

    try:
        results = list(db["semantic_registry"].aggregate([
            {
                "$vectorSearch": {
                    "index": "semantic_registry_vector",
                    "path": "embedding",
                    "queryVector": _get_query_embedding(query),
                    "numCandidates": 20,
                    "limit": top_k,
                    "filter": {"type": "view"},
                }
            },
            {
                "$project": {
                    "embedding": 0,
                    "_source_file": 0,
                    "loaded_at": 0,
                }
            },
        ]))
        return results
    except Exception as e:
        logger.error(f"Semantic registry search failed: {e}")
        return []


def _get_query_embedding(text: str) -> list[float]:
    """Generate embedding for a query string using Voyage AI."""
    import voyageai
    import os

    vo = voyageai.Client(api_key=os.getenv("VOYAGE_API_KEY"))
    result = vo.embed([text], model="voyage-4-large", input_type="query")
    return result.embeddings[0]


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def router_node(state: MessagesState) -> dict:
    """Classify the user's message: needs data (plan) or conversational (chat)."""
    last_message = state["messages"][-1]

    structured_llm = llm_light.with_structured_output(RouteDecision)
    decision = structured_llm.invoke([
        SystemMessage(content=ROUTER_SYSTEM_PROMPT),
        HumanMessage(content=last_message.content),
    ])

    logger.info(f"Router decision: {decision.route} — {decision.reasoning}")

    return {"messages": [AIMessage(
        content="",
        additional_kwargs={"_route": decision.route, "_reasoning": decision.reasoning},
    )]}


def chat_node(state: MessagesState) -> dict:
    """Conversational node: answer without querying live data."""
    visible_messages = [
        m for m in state["messages"]
        if not m.additional_kwargs.get("_route")
    ]

    messages = [SystemMessage(content=CHAT_SYSTEM_PROMPT)] + visible_messages
    response = llm_light.invoke(messages)
    return {"messages": [response]}


def planner_node(state: MessagesState) -> dict:
    """Two-step planner: (1) generate query plan, (2) generate pipeline."""
    # Get the original user question
    user_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    if not user_messages:
        return {"messages": [AIMessage(content="I couldn't find a question to plan for.")]}

    user_question = user_messages[-1].content
    now_utc = datetime.now(timezone.utc).isoformat()

    # Vector search for matching views
    matching_views = search_semantic_registry(user_question, top_k=3)

    if not matching_views:
        return {"messages": [AIMessage(
            content="I couldn't find a matching data view for your question. "
                    "Could you rephrase, or ask about store health, transactions, "
                    "incidents, or revenue?"
        )]}

    views_context = json.dumps(matching_views, indent=2, default=str)

    # -------------------------------------------------------------------------
    # Step 1: Generate query plan (light LLM)
    # -------------------------------------------------------------------------
    plan_response = llm_light.invoke([
        SystemMessage(content=QUERY_PLAN_SYSTEM_PROMPT),
        HumanMessage(content=(
            f"Current time (UTC): {now_utc}\n\n"
            f"User question: {user_question}\n\n"
            f"Matching views from semantic registry:\n{views_context}"
        )),
    ])

    query_plan_raw = plan_response.content
    logger.info(f"Query plan generated: {query_plan_raw[:200]}...")

    # -------------------------------------------------------------------------
    # Step 2: Generate pipeline (main LLM)
    # -------------------------------------------------------------------------
    # Find the selected view to pass as context for pipeline generation
    selected_view_context = views_context  # Pass all matching views; LLM will use the one from plan

    pipeline_response = llm_main.invoke([
        SystemMessage(content=PIPELINE_GEN_SYSTEM_PROMPT),
        HumanMessage(content=(
            f"Current time (UTC): {now_utc}\n\n"
            f"Query plan:\n{query_plan_raw}\n\n"
            f"View definitions:\n{selected_view_context}"
        )),
    ])

    pipeline_raw = pipeline_response.content
    logger.info(f"Pipeline generated: {pipeline_raw[:200]}...")

    # -------------------------------------------------------------------------
    # Combine into final output
    # -------------------------------------------------------------------------
    # Try to parse both and combine
    combined = _combine_plan_and_pipeline(query_plan_raw, pipeline_raw)

    return {"messages": [AIMessage(
        content=combined,
        additional_kwargs={"_type": "query_plan"},
    )]}


def _combine_plan_and_pipeline(plan_raw: str, pipeline_raw: str) -> str:
    """Combine query plan and pipeline into a single JSON output."""
    try:
        plan = json.loads(plan_raw.strip().strip("`").removeprefix("json").strip())
    except json.JSONDecodeError:
        plan = {"_raw": plan_raw}

    try:
        pipeline = json.loads(pipeline_raw.strip().strip("`").removeprefix("json").strip())
    except json.JSONDecodeError:
        pipeline = {"_raw": pipeline_raw}

    result = {"query_plan": plan}

    if isinstance(pipeline, list):
        result["pipelines"] = pipeline
    else:
        result["pipeline"] = pipeline

    return json.dumps(result, indent=2, default=str)


def route_after_router(state: MessagesState) -> Literal["chat", "planner"]:
    """Conditional edge: read the router's decision and branch."""
    last_message = state["messages"][-1]
    route = last_message.additional_kwargs.get("_route", "chat")

    if route == "plan":
        return "planner"
    return "chat"


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------


def build_agent():
    graph = StateGraph(MessagesState)

    # Add nodes
    graph.add_node("router", router_node)
    graph.add_node("chat", chat_node)
    graph.add_node("planner", planner_node)

    # Edges
    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", route_after_router, ["chat", "planner"])
    graph.add_edge("chat", END)
    graph.add_edge("planner", END)

    return graph.compile()


# Singleton — compiled once, reused across Streamlit reruns
_agent = None


def get_agent():
    global _agent
    if _agent is None:
        _agent = build_agent()
    return _agent
