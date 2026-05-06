"""
SampleStore AI Agent — LangGraph implementation.

Graph:
  [START] → router → chat → [END]
                   → planner → validator → executor → [END]
                                        ↘ [END] (if validation fails)

Nodes:
  - router: Lightweight LLM classifies if the user needs live data or not.
  - chat: Conversational node for general questions.
  - planner: Two-step — (1) structured query plan, (2) pipeline via forced tool call.
  - validator: Deterministic safety/contract checks.
  - executor: PyMongo explain (+ Haiku safety check) → aggregate → Sonnet synthesis (streamed).
"""

from __future__ import annotations

import json
import logging
import os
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
    get_checkpointer,
)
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

You receive a query plan, the view definition, and entity schemas for the relevant \
collections. Translate the query plan into a valid MongoDB aggregate pipeline by \
calling the emit_pipeline tool.

Rules:
- CRITICAL: Use ONLY the exact field names from the entity schemas provided. \
  Do NOT guess or invent field names. For example, if the entity says "health_status" \
  do not use "status"; if it says "region" do not use "store_region".
- Use valid MongoDB aggregation syntax. All stage names and operators must be $-prefixed.
- Only use stages from the view's allowed_stages.
- Only query collections from collections_allowed.
- Always include a $limit stage.
- For "latest_per_group" strategy: $sort timestamp desc → $group with $first.
- CRITICAL — time_preset handling: If the query plan has a "time_preset" field, you MUST \
  add a $match stage that filters on "timestamp" (or the relevant time field) using $gte \
  with the computed UTC datetime. Compute it from the current time provided. Examples:
  - "last_1h" → timestamp >= (now - 1 hour)
  - "last_24h" → timestamp >= (now - 24 hours)
  - "last_7d" → timestamp >= (now - 7 days)
  Use ISODate format strings like "2026-05-06T21:15:00Z". This $match MUST appear \
  as one of the first stages in the pipeline.
- Filter early ($match before $group when possible).
- For computed measures (success_rate, decline_rate), use $group + $project \
  with $cond and $divide.
- database is always "samplestore"."""

SYNTHESIZER_SYSTEM_PROMPT = """\
You are the SampleStore operations agent. You just queried the operational database \
and received raw results. Your job: summarize the data into a clear, actionable answer \
for the operations team.

Rules:
- Be concise and factual.
- Use bullet points or short tables for multiple items.
- Highlight critical/degraded items first.
- If results are empty, say so clearly and suggest what might be wrong.
- Include relevant numbers (counts, percentages, amounts).
- Don't explain the query — just present the findings."""

EXPLAIN_CHECK_SYSTEM_PROMPT = """\
You are a MongoDB query plan reviewer. You will receive the output of an explain() call.

Your job: determine if this query plan is safe and efficient to execute.

Flag as UNSAFE if:
- The winning plan shows COLLSCAN (full collection scan with no index)
- There are any errors in the explain output

Otherwise, respond with exactly: SAFE

Important: If the explain output shows an IXSCAN (index scan) or any indexed plan, that is SAFE.
Do NOT flag queries as unsafe just because they examine many documents — only flag COLLSCAN.
Respond with ONLY the word "SAFE" or a brief 1-sentence explanation if unsafe."""

# Tool definition for forced pipeline output
EMIT_PIPELINE_TOOL = {
    "name": "emit_pipeline",
    "description": "Emit the generated MongoDB aggregation pipeline(s).",
    "input_schema": {
        "type": "object",
        "properties": {
            "pipelines": {
                "type": "array",
                "description": "One or more pipelines to execute.",
                "items": {
                    "type": "object",
                    "properties": {
                        "database": {"type": "string"},
                        "collection": {"type": "string"},
                        "stages": {
                            "type": "array",
                            "items": {"type": "object"},
                        },
                    },
                    "required": ["database", "collection", "stages"],
                },
            }
        },
        "required": ["pipelines"],
    },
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

    vo = voyageai.Client(api_key=os.getenv("VOYAGE_API_KEY"))
    result = vo.embed([text], model="voyage-4-large", input_type="query")
    return result.embeddings[0]


def _convert_iso_dates(obj: Any) -> Any:
    """Recursively walk a pipeline structure and convert ISO 8601 date strings to datetime objects.

    This is needed because the LLM outputs JSON (strings), but MongoDB needs
    actual datetime objects for time comparisons to work.
    """
    import re

    ISO_PATTERN = re.compile(
        r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?$"
    )

    if isinstance(obj, str):
        if ISO_PATTERN.match(obj):
            try:
                # Handle Z suffix
                cleaned = obj.replace("Z", "+00:00")
                return datetime.fromisoformat(cleaned)
            except ValueError:
                return obj
        return obj
    elif isinstance(obj, dict):
        return {k: _convert_iso_dates(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_iso_dates(item) for item in obj]
    return obj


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
    """Two-step planner: (1) structured query plan, (2) pipeline via forced tool call."""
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

    # Step 1: Generate query plan (structured output)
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
    logger.info(f"Query plan: {query_plan_json}")

    # Step 2: Generate pipeline (forced tool call)
    selected_view = next(
        (v for v in matching_views if v.get("id") == query_plan.view),
        matching_views[0],
    )
    selected_view_context = json.dumps(selected_view, indent=2, default=str)

    # Fetch entity definitions for collections referenced by the view
    collections = selected_view.get("collections_allowed", [])
    db = get_db()
    entities = list(db["semantic_registry"].find(
        {"type": "entity", "collection": {"$in": collections}},
        {"embedding": 0, "_source_file": 0, "loaded_at": 0},
    ))
    entities_context = json.dumps(entities, indent=2, default=str) if entities else "None"

    pipeline_response = llm_main.bind_tools(
        [EMIT_PIPELINE_TOOL],
        tool_choice={"type": "tool", "name": "emit_pipeline"},
    ).invoke([
        SystemMessage(content=PIPELINE_GEN_SYSTEM_PROMPT),
        HumanMessage(content=(
            f"Current time (UTC): {now_utc}\n\n"
            f"Query plan:\n{query_plan_json}\n\n"
            f"View definition:\n{selected_view_context}\n\n"
            f"Entity schemas (exact field names for each collection):\n{entities_context}"
        )),
    ])

    tool_calls = pipeline_response.tool_calls
    pipelines = tool_calls[0]["args"].get("pipelines", []) if tool_calls else []

    if not pipelines:
        logger.warning("Pipeline generation produced no pipelines")

    logger.info(f"Pipeline generated: {len(pipelines)} pipeline(s)")
    logger.info(f"Pipelines: {json.dumps(pipelines, indent=2, default=str)}")

    # Combine into validator-compatible format
    combined = _combine_plan_and_pipeline(query_plan_dict, pipelines)

    return {"messages": [AIMessage(
        content=combined,
        additional_kwargs={"_type": "query_plan"},
    )]}


def _combine_plan_and_pipeline(plan: dict, pipelines: list[dict]) -> str:
    """Combine query plan dict and structured pipelines into validator-compatible JSON."""
    filters_dict = {}
    for f in plan.get("filters", []):
        op = f.get("op", "eq")
        val = f.get("values") if f.get("values") else f.get("value")
        if op == "eq":
            filters_dict[f["field"]] = val
        else:
            filters_dict[f["field"]] = {f"${op}": val}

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


def validator_node(state: MessagesState) -> dict:
    """Deterministic validation of plan + pipeline against registry contracts."""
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

    db = get_db()
    registry_views = list(db["semantic_registry"].find({"type": "view"}, {"embedding": 0}))
    registry_entities = list(db["semantic_registry"].find({"type": "entity"}, {"embedding": 0}))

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
            }, default=str),
            additional_kwargs={"_type": "validation_result", "_valid": False},
        )]}


def executor_node(state: MessagesState) -> dict:
    """Execute validated pipelines: explain (+ Haiku check) → aggregate → synthesize.

    Returns the final synthesized answer as a streaming-compatible message.
    The actual streaming happens at the frontend layer via LangGraph's stream mode.
    """
    # Find the validation result
    validation_msg = None
    for msg in reversed(state["messages"]):
        if msg.additional_kwargs.get("_type") == "validation_result":
            validation_msg = msg
            break

    if not validation_msg or not validation_msg.additional_kwargs.get("_valid"):
        try:
            val_data = json.loads(validation_msg.content) if validation_msg else {}
        except json.JSONDecodeError:
            val_data = {}
        violations = val_data.get("violations", ["Unknown validation error"])
        return {"messages": [AIMessage(
            content="I couldn't execute that query — validation failed:\n"
                    + "\n".join(f"• {v}" for v in violations),
        )]}

    # Extract pipelines from validated plan
    val_data = json.loads(validation_msg.content)
    parsed_plan = val_data.get("plan", {})
    pipelines = parsed_plan.get("pipelines", [])
    if not pipelines and "pipeline" in parsed_plan:
        pipelines = [parsed_plan["pipeline"]]

    if not pipelines:
        return {"messages": [AIMessage(content="No pipelines to execute.")]}

    # Get original user question for synthesis
    user_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    user_question = user_messages[-1].content if user_messages else ""

    db = get_db()

    # Execute each pipeline
    all_results = []
    for i, pipeline in enumerate(pipelines):
        collection = pipeline.get("collection", "")
        stages = pipeline.get("stages", [])

        if not collection or not stages:
            all_results.append({"collection": collection, "error": "Empty pipeline"})
            continue

        # Convert ISO date strings to datetime objects for proper MongoDB comparison
        stages = _convert_iso_dates(stages)

        coll = db[collection]

        # Step 1: Explain — check query plan via database command
        try:
            explain_output = db.command(
                "aggregate", collection, pipeline=stages, explain=True
            )
            explain_json = json.dumps(explain_output, indent=2, default=str)
            logger.info(f"Explain OK for pipeline[{i}] on {collection} ({len(explain_json)} chars)")
        except Exception as e:
            logger.error(f"Explain failed for pipeline[{i}]: {e}")
            return {"messages": [AIMessage(
                content=f"Query syntax error on `{collection}`: {str(e)}",
            )]}

        # Step 2: Haiku reviews explain output
        explain_check = llm_light.invoke([
            SystemMessage(content=EXPLAIN_CHECK_SYSTEM_PROMPT),
            HumanMessage(content=f"Explain output:\n{explain_json[:4000]}"),
        ])
        check_response = explain_check.content.strip()

        if not check_response.startswith("SAFE"):
            logger.warning(f"Explain check failed for pipeline[{i}]: {check_response}")
            return {"messages": [AIMessage(
                content=f"Query plan issue on `{collection}`: {check_response}",
            )]}

        logger.info(f"Haiku check passed for pipeline[{i}] on {collection}")

        # Step 3: Aggregate — run the actual query
        try:
            cursor = coll.aggregate(stages)
            docs = list(cursor)
            all_results.append({"collection": collection, "data": docs})
            logger.info(f"Aggregate OK for pipeline[{i}] on {collection}: {len(docs)} docs")
        except Exception as e:
            logger.error(f"Aggregate failed for pipeline[{i}]: {e}")
            all_results.append({"collection": collection, "error": str(e)})

    # Synthesize results (this will be streamed at the frontend layer)
    results_json = json.dumps(all_results, indent=2, default=str)
    response = llm_main.invoke([
        SystemMessage(content=SYNTHESIZER_SYSTEM_PROMPT),
        HumanMessage(content=(
            f"User question: {user_question}\n\n"
            f"Query results:\n{results_json}"
        )),
    ])

    return {"messages": [response]}


# ---------------------------------------------------------------------------
# Routing logic
# ---------------------------------------------------------------------------


def route_after_router(state: MessagesState) -> Literal["chat", "planner"]:
    """Conditional edge: read the router's decision and branch."""
    last_message = state["messages"][-1]
    route = last_message.additional_kwargs.get("_route", "chat")
    return "planner" if route == "plan" else "chat"


def route_after_validator(state: MessagesState) -> Literal["executor", "__end__"]:
    """If validation passed → executor. If failed → end (error already in messages)."""
    for msg in reversed(state["messages"]):
        if msg.additional_kwargs.get("_type") == "validation_result":
            if msg.additional_kwargs.get("_valid"):
                return "executor"
            return "__end__"
    return "__end__"


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------


def build_agent():
    graph = StateGraph(MessagesState)

    # Nodes
    graph.add_node("router", router_node)
    graph.add_node("chat", chat_node)
    graph.add_node("planner", planner_node)
    graph.add_node("validator", validator_node)
    graph.add_node("executor", executor_node)

    # Edges
    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", route_after_router, ["chat", "planner"])
    graph.add_edge("chat", END)
    graph.add_edge("planner", "validator")
    graph.add_conditional_edges("validator", route_after_validator, ["executor", "__end__"])
    graph.add_edge("executor", END)

    # Compile with MongoDB checkpointer for persistent short-term memory
    checkpointer = get_checkpointer()
    return graph.compile(checkpointer=checkpointer)


# Singleton
_agent = None


def get_agent():
    global _agent
    if _agent is None:
        _agent = build_agent()
    return _agent
