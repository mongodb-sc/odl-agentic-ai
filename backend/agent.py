"""
SampleStore AI Agent — LangGraph implementation with router + planner + validator.

Graph:
  [START] → router → chat → [END]
                   → planner → validator → [END]

Nodes:
  - router: Lightweight LLM (Haiku) classifies if the user needs live data or not.
  - chat: Conversational node for general questions, greetings, explanations.
  - planner: Two-step process:
      Step 1 (Haiku): Vector-search registry, pick view, generate query plan.
      Step 2 (Sonnet): Translate query plan into MongoDB pipeline.
  - validator: Deterministic validation of plan + pipeline against registry contracts.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Literal, Optional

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
from backend.validator import validate_planner_output
from backend.validator import validate_planner_output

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


class QueryPlanFilter(BaseModel):
    """A single filter condition in the query plan."""
    field: str = Field(description="Field name to filter on (must be in view.filters.allowed)")
    op: str = Field(description="Operator: eq, ne, gt, gte, lt, lte, in, nin, regex")
    value: Optional[Any] = Field(default=None, description="Single value for the filter")
    values: Optional[list[Any]] = Field(default=None, description="List of values (for 'in'/'nin' ops)")


class QueryPlan(BaseModel):
    """Structured query plan output from the planner node."""
    view: str = Field(description="View ID from the semantic registry")
    operation: str = Field(description="One of the view's declared operations")
    time_preset: Optional[str] = Field(
        default=None,
        description=(
            "Time preset: last_5m, last_15m, last_30m, last_1h, last_2h, "
            "last_4h, last_12h, last_24h, last_48h, last_7d, last_30d"
        ),
    )
    dimensions: list[str] = Field(default_factory=list, description="Fields to group/dimension by")
    measures: list[str] = Field(default_factory=list, description="Measures to compute")
    filters: list[QueryPlanFilter] = Field(default_factory=list, description="Filter conditions")
    sort_field: Optional[str] = Field(default=None, description="Field to sort by")
    sort_order: Optional[Literal["asc", "desc"]] = Field(default=None, description="Sort direction")
    limit: int = Field(default=50, description="Max rows to return")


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

Your ONLY job: select the best view and produce a structured query plan. \
Do NOT generate any MongoDB pipeline — that will be done in a separate step.

Rules:
- "view" MUST be one of the view IDs provided.
- "operation" MUST be one of the view's declared operations.
- "dimensions" MUST only use values from dimensions_allowed.
- "measures" MUST only use values from measures_allowed.
- "filters" field/op MUST only use fields from filters.allowed.
- "time_preset" is required if time_constraints.required is true.
- "limit" must not exceed limits.max.
- Stick to ONE view only.
- For filter ops, use: eq, ne, gt, gte, lt, lte, in, nin, regex.
- Use "value" for single-value ops (eq, ne, gt, etc.) and "values" for list ops (in, nin)."""

PIPELINE_GEN_SYSTEM_PROMPT = """\
You are a MongoDB pipeline generator.

You receive a query plan and the view definition. Translate the query plan into \
a valid MongoDB aggregate pipeline by calling the emit_pipeline tool.

Rules:
- Use valid MongoDB aggregation syntax. All stage names and operators must be $-prefixed.
- Only use stages from the view's allowed_stages.
- Only query collections from collections_allowed.
- Always include a $limit stage.
- For "latest_per_group" strategy: $sort timestamp desc → $group with $first.
- For time presets, compute actual UTC datetime from current time provided.
- Filter early ($match before $group when possible).
- For computed measures (success_rate, decline_rate), use $group + $project \
  with $cond and $divide.
- database is always "samplestore"."""

# Tool definition for forced pipeline output
EMIT_PIPELINE_TOOL = {
  "name": "emit_pipeline",
  "description": "Emit the generated MongoDB aggregation pipeline(s).",
  "input_schema": {
    "type": "object",
    "properties": {
      "pipelines": {
        "type": "array",
        "minItems": 1,
        "description": "One or more pipelines to execute. Single-collection views use one entry; composite views use multiple.",
        "items": {
          "type": "object",
          "properties": {
            "database": {
              "type": "string",
              "enum": ["samplestore"]
            },
            "collection": {
              "type": "string"
            },
            "stages": {
              "type": "array",
              "minItems": 1,
              "items": {
                "type": "object"
              }
            }
          },
          "required": ["database", "collection", "stages"],
          "additionalProperties": False
        }
      }
    },
    "required": ["pipelines"],
    "additionalProperties": False
  }
}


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
    """Two-step planner: (1) structured query plan, (2) generate pipeline."""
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
    # Step 1: Generate query plan (light LLM + structured output)
    # -------------------------------------------------------------------------
    structured_planner = llm_light.with_structured_output(QueryPlan)
    query_plan: QueryPlan = structured_planner.invoke([
        SystemMessage(content=QUERY_PLAN_SYSTEM_PROMPT),
        HumanMessage(content=(
            f"Current time (UTC): {now_utc}\n\n"
            f"User question: {user_question}\n\n"
            f"Matching views from semantic registry:\n{views_context}"
        )),
    ])

    query_plan_dict = query_plan.model_dump(exclude_none=True)
    query_plan_json = json.dumps(query_plan_dict, indent=2)
    logger.info(f"Query plan generated (structured): {query_plan_json[:200]}...")

    # -------------------------------------------------------------------------
    # Step 2: Generate pipeline (main LLM — forced tool call)
    # -------------------------------------------------------------------------
    # Find the selected view definition to pass as context
    selected_view = next(
        (v for v in matching_views if v.get("id") == query_plan.view),
        matching_views[0],
    )
    selected_view_context = json.dumps(selected_view, indent=2, default=str)

    pipeline_response = llm_main.bind_tools(
        [EMIT_PIPELINE_TOOL],
        tool_choice={"type": "tool", "name": "emit_pipeline"},
    ).invoke([
        SystemMessage(content=PIPELINE_GEN_SYSTEM_PROMPT),
        HumanMessage(content=(
            f"Current time (UTC): {now_utc}\n\n"
            f"Query plan:\n{query_plan_json}\n\n"
            f"View definition:\n{selected_view_context}"
        )),
    ])

    # Extract tool call args — guaranteed to be structured
    tool_calls = pipeline_response.tool_calls
    if tool_calls:
        pipelines = tool_calls[0]["args"].get("pipelines", [])
    else:
        # Fallback: shouldn't happen with forced tool choice, but be safe
        pipelines = []
        logger.warning("Pipeline generation did not produce a tool call")

    logger.info(f"Pipeline generated via tool call: {len(pipelines)} pipeline(s)")

    # -------------------------------------------------------------------------
    # Combine into final output
    # -------------------------------------------------------------------------
    combined = _combine_plan_and_pipeline(query_plan_dict, pipelines)

    return {"messages": [AIMessage(
        content=combined,
        additional_kwargs={"_type": "query_plan"},
    )]}


def _combine_plan_and_pipeline(plan: dict, pipelines: list[dict]) -> str:
    """Combine query plan dict and structured pipelines into a single JSON output."""
    # Convert filters from list format to dict format for validator compatibility
    filters_dict = {}
    for f in plan.get("filters", []):
        op = f.get("op", "eq")
        val = f.get("values") if f.get("values") else f.get("value")
        if op == "eq":
            filters_dict[f["field"]] = val
        else:
            filters_dict[f["field"]] = {f"${op}": val}

    # Reshape plan to match validator's expected format
    validator_plan = {
        "view": plan.get("view"),
        "operation": plan.get("operation"),
        "dimensions": plan.get("dimensions", []),
        "measures": plan.get("measures", []),
        "filters": filters_dict,
        "limit": plan.get("limit", 50),
    }
    if plan.get("time_preset"):
        validator_plan["time"] = {"preset": plan["time_preset"]}
    if plan.get("sort_field"):
        validator_plan["sort"] = {
            "field": plan["sort_field"],
            "order": plan.get("sort_order", "desc"),
        }

    result = {"query_plan": validator_plan}

    if len(pipelines) == 1:
        result["pipeline"] = pipelines[0]
    else:
        result["pipelines"] = pipelines

    return json.dumps(result, indent=2, default=str)


def route_after_router(state: MessagesState) -> Literal["chat", "planner"]:
    """Conditional edge: read the router's decision and branch."""
    last_message = state["messages"][-1]
    route = last_message.additional_kwargs.get("_route", "chat")

    if route == "plan":
        return "planner"
    return "chat"


def validator_node(state: MessagesState) -> dict:
    """Validate the planner's output against semantic registry contracts."""
    planner_output = None
    for msg in reversed(state["messages"]):
        if msg.additional_kwargs.get("_type") == "query_plan":
            planner_output = msg.content
            break

    if not planner_output:
        return {"messages": [AIMessage(
            content="No query plan found to validate.",
            additional_kwargs={"_type": "validation_result", "_valid": False},
        )]}

    # Load registry data
    db = get_db()
    registry_views = list(db["semantic_registry"].find({"type": "view"}, {"embedding": 0}))
    registry_entities = list(db["semantic_registry"].find({"type": "entity"}, {"embedding": 0}))

    # Validate
    validation_result, parsed = validate_planner_output(
        planner_output, registry_views, registry_entities
    )

    if validation_result.valid:
        logger.info("Validation passed")
        return {"messages": [AIMessage(
            content=json.dumps({"validation": "passed", "plan": parsed}, default=str),
            additional_kwargs={"_type": "validation_result", "_valid": True},
        )]}
    else:
        logger.warning(f"Validation failed: {validation_result.violations}")
        return {"messages": [AIMessage(
            content=json.dumps({
                "validation": "failed",
                "violations": validation_result.violations,
                "original_plan": parsed,
            }, default=str),
            additional_kwargs={"_type": "validation_result", "_valid": False},
        )]}


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------


def build_agent():
    graph = StateGraph(MessagesState)

    # Add nodes
    graph.add_node("router", router_node)
    graph.add_node("chat", chat_node)
    graph.add_node("planner", planner_node)
    graph.add_node("validator", validator_node)

    # Edges
    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", route_after_router, ["chat", "planner"])
    graph.add_edge("chat", END)
    graph.add_edge("planner", "validator")
    graph.add_edge("validator", END)

    return graph.compile()


# Singleton — compiled once, reused across Streamlit reruns
_agent = None


def get_agent():
    global _agent
    if _agent is None:
        _agent = build_agent()
    return _agent
