"""
Validator for planner node output.

Validates the query plan + pipeline against the semantic registry contracts.
Returns a ValidationResult with pass/fail and list of violations.

Checks (intentionally minimal — security + performance + basic contract):
1. View exists in registry
2. Operation in view.operations
3. Collection in collections_allowed
4. Blocked stages ($out, $merge, $function, etc.)
5. Has $limit (in at least one pipeline)
6. Required time bound (in at least one pipeline)
7. Pipeline length cap
8. $in list size cap
9. $lookup count cap
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BLOCKED_STAGES = {"$out", "$merge", "$function", "$accumulator", "$where"}
MAX_PIPELINE_STAGES = 15
MAX_IN_LIST_SIZE = 100
MAX_LOOKUPS = 3


@dataclass
class ValidationResult:
    valid: bool = True
    violations: list[str] = field(default_factory=list)

    def fail(self, message: str):
        self.valid = False
        self.violations.append(message)

    def to_dict(self) -> dict:
        return {"valid": self.valid, "violations": self.violations}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def validate_planner_output(
    raw_output: str,
    registry_views: list[dict],
    registry_entities: list[dict],
) -> tuple[ValidationResult, dict | None]:
    """
    Validate the planner's combined output (query_plan + pipeline(s)).

    Args:
        raw_output: JSON string from planner node
        registry_views: All view documents from semantic_registry
        registry_entities: All entity documents (unused, kept for interface compat)

    Returns:
        (ValidationResult, parsed_output or None)
    """
    result = ValidationResult()

    # --- Parse JSON ---
    parsed = _parse_output(raw_output, result)
    if parsed is None:
        return result, None

    query_plan = parsed.get("query_plan", {})
    pipelines = _extract_pipelines(parsed)

    # --- 1. View exists ---
    view_id = query_plan.get("view", "")
    view = _find_view(view_id, registry_views)
    if view is None:
        result.fail(f"View '{view_id}' not found in registry")
        return result, parsed

    # --- 2. Operation in view.operations ---
    operation = query_plan.get("operation", "")
    allowed_ops = view.get("operations", [])
    if operation and operation not in allowed_ops:
        result.fail(f"Operation '{operation}' not in view.operations: {allowed_ops}")

    # --- 3–9. Pipeline checks (across all pipelines) ---
    _validate_pipelines(pipelines, view, result)

    return result, parsed


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _parse_output(raw_output: str, result: ValidationResult) -> dict | None:
    """Parse and validate basic JSON structure."""
    text = raw_output.strip()

    # Handle markdown code blocks
    if "```" in text:
        try:
            start = text.index("```json") + 7
        except ValueError:
            start = text.index("```") + 3
        end = text.index("```", start)
        text = text[start:end].strip()
    elif not text.startswith("{"):
        first = text.find("{")
        last = text.rfind("}")
        if first != -1 and last != -1:
            text = text[first:last + 1]

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as e:
        result.fail(f"JSON parse error: {e}")
        return None

    if not isinstance(parsed, dict):
        result.fail("Output must be a JSON object")
        return None

    if "query_plan" not in parsed:
        result.fail("Missing required key: query_plan")
    if "pipeline" not in parsed and "pipelines" not in parsed:
        result.fail("Missing required key: pipeline or pipelines")

    return parsed


def _extract_pipelines(parsed: dict) -> list[dict]:
    """Normalize to a list of pipeline objects."""
    if "pipelines" in parsed and isinstance(parsed["pipelines"], list):
        return parsed["pipelines"]
    elif "pipeline" in parsed and isinstance(parsed["pipeline"], dict):
        return [parsed["pipeline"]]
    return []


def _find_view(view_id: str, registry_views: list[dict]) -> dict | None:
    for v in registry_views:
        if v.get("id") == view_id:
            return v
    return None


def _validate_pipelines(pipelines: list[dict], view: dict, result: ValidationResult):
    """Run all pipeline-level checks."""
    if not pipelines:
        result.fail("No pipelines found in output")
        return

    allowed_collections = set(view.get("collections_allowed", []))
    allowed_stages = set(view.get("allowed_stages", []))

    has_limit_anywhere = False
    has_time_filter_anywhere = False
    total_lookups = 0

    for i, pipeline in enumerate(pipelines):
        prefix = f"pipelines[{i}]" if len(pipelines) > 1 else "pipeline"
        collection = pipeline.get("collection", "")
        stages = pipeline.get("stages", [])

        # 3. Collection in collections_allowed
        if collection and allowed_collections and collection not in allowed_collections:
            result.fail(
                f"{prefix}: Collection '{collection}' not in collections_allowed: "
                f"{sorted(allowed_collections)}"
            )

        # Pipeline length cap
        if len(stages) > MAX_PIPELINE_STAGES:
            result.fail(f"{prefix}: {len(stages)} stages exceeds max {MAX_PIPELINE_STAGES}")

        for j, stage in enumerate(stages):
            if not isinstance(stage, dict):
                continue

            for stage_name in stage.keys():
                # 4. Blocked stages
                if stage_name in BLOCKED_STAGES:
                    result.fail(f"{prefix}.stages[{j}]: Blocked stage '{stage_name}'")

                # Stages in allowed_stages (if view defines them)
                if allowed_stages and stage_name not in allowed_stages:
                    result.fail(
                        f"{prefix}.stages[{j}]: Stage '{stage_name}' not in "
                        f"allowed_stages: {sorted(allowed_stages)}"
                    )

                # Track $limit
                if stage_name == "$limit":
                    has_limit_anywhere = True

                # Track $lookup
                if stage_name == "$lookup":
                    total_lookups += 1

            # $in list size cap
            _check_in_list_size(stage, result, f"{prefix}.stages[{j}]")

        # Track time filter
        if _has_time_filter(stages):
            has_time_filter_anywhere = True

    # 5. Has $limit
    if not has_limit_anywhere:
        result.fail("No $limit stage found in any pipeline (unbounded result set)")

    # 6. Required time bound
    time_constraints = view.get("time_constraints", {})
    if time_constraints.get("required") and not has_time_filter_anywhere:
        result.fail("View requires time-bounded queries but no time filter found in any pipeline")

    # 9. $lookup count cap
    if total_lookups > MAX_LOOKUPS:
        result.fail(f"Total $lookup count ({total_lookups}) exceeds max {MAX_LOOKUPS}")


def _has_time_filter(stages: list[dict]) -> bool:
    """Check if any $match stage contains a time-related filter."""
    time_fields = {"timestamp", "created_at", "started_at", "acknowledged_at", "resolved_at"}
    time_ops = {"$gte", "$gt", "$lte", "$lt"}

    for stage in stages:
        match_body = stage.get("$match", {})
        if not isinstance(match_body, dict):
            continue
        for field_name, condition in match_body.items():
            if field_name in time_fields:
                if isinstance(condition, dict) and any(op in condition for op in time_ops):
                    return True
                elif not isinstance(condition, dict):
                    return True
    return False


def _check_in_list_size(stage: dict, result: ValidationResult, prefix: str):
    """Recursively check $in arrays aren't too large."""
    if "$in" not in json.dumps(stage):
        return

    def _walk(obj, path=""):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "$in" and isinstance(v, list) and len(v) > MAX_IN_LIST_SIZE:
                    result.fail(
                        f"{prefix}: $in list at '{path}' has {len(v)} items, max {MAX_IN_LIST_SIZE}"
                    )
                _walk(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                _walk(item, f"{path}[{i}]")

    _walk(stage)
