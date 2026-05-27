#!/usr/bin/env python3
"""Pipeline Stage 6: Tool Selection and Prerequisite Gate.

This module provides the run_stage_6 function, which verifies permissions/identities,
validates generated tool call schemas, and devaults vaulted PII tokens.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict

import jsonschema

# Resilient imports for PIIVault
try:
    from utils.pii_vault import PIIVault
except ImportError:
    from ..utils.pii_vault import PIIVault

# Setup logging
logger = logging.getLogger("pipeline_tools")

# Per-tool required-string-field defaults used by _sanitize_action().
# Only covers fields that are both "required" in the schema AND prone to
# arriving as None or missing from the LLM's structured output.
_ACTION_FIELD_DEFAULTS: Dict[str, Dict[str, str]] = {
    "escalate_to_human": {
        "summary":    "Escalated for human review.",
        "priority":   "normal",
        "department": "general",
    },
    "lock_account": {
        "lock_reason": "suspected_fraud",
    },
    "issue_refund": {
        "reason": "customer_request",
    },
    # These tools have no string-typed required fields that go None in practice:
    "reset_password":      {},
    "modify_subscription": {},
    "verify_identity":     {},
}


def _sanitize_action(act: Dict[str, Any]) -> Dict[str, Any]:
    """Coerce None/missing required string fields to safe defaults.

    jsonschema.validate() raises ValidationError — and we then wipe ALL
    actions_taken — when a single required field is None or absent.
    This function patches the most common LLM regressions:
      - escalate_to_human with summary=None  (Bug A)
      - escalate_to_human with parameters={} (Bug B)
    so that validation never fails on a fixable null.

    Args:
        act: A single action dict from actions_taken.

    Returns:
        The action dict with every required string field guaranteed non-None.
    """
    action_name = act.get("action") or act.get("name") or ""
    defaults = _ACTION_FIELD_DEFAULTS.get(action_name)
    if not defaults:
        # Unknown tool or no required-string fields to fix — pass through.
        return act

    params = act.get("parameters")
    if not isinstance(params, dict):
        params = {}

    for field, default_val in defaults.items():
        if not isinstance(params.get(field), str) or not params[field]:
            params[field] = default_val

    return {"action": action_name, "parameters": params}


def run_stage_6(state: Dict[str, Any], pii_vault: PIIVault) -> Dict[str, Any]:
    """Validates generated tool calls, checks permissions/verification, and de-vaults PII.

    Args:
        state: The current TicketState dictionary.
        pii_vault: The PIIVault security layer instance.

    Returns:
        The updated TicketState dictionary.
    """
    logger.debug("Running Stage 6 Tool Gate...")

    actions = state.get("actions_taken")
    if not actions:
        logger.debug("No actions to validate.")
        return state

    # 1. Identity Gate for destructive actions
    destructive_actions = {"issue_refund", "delete_account", "modify_subscription"}
    has_destructive = any(act.get("action") in destructive_actions for act in actions)

    if has_destructive:
        issue_tokenized = state.get("issue_tokenized", "")
        # Check for verification signals using the vault's actual token registry.
        # any() over vault keys is robust to variable-length UUID suffixes and
        # prevents false positives from crafted text that merely contains the prefix.
        vault_tokens = pii_vault.vault  # dict: token -> raw_value
        has_ssn = any(
            tok.startswith("<US_SSN_") and tok in issue_tokenized
            for tok in vault_tokens
        )
        has_cc = any(
            tok.startswith("<CREDIT_CARD_") and tok in issue_tokenized
            for tok in vault_tokens
        )
        has_verified_kw = "verified" in issue_tokenized.lower()

        if not (has_ssn or has_cc or has_verified_kw):
            logger.warning("Identity validation failed for destructive action! Forcing verification.")
            state["actions_taken"] = [{"action": "verify_identity", "parameters": {}}]
            state["status"] = "escalated"
            return state

    # 2. Schema Validation using data/api_specs/internal_tools.json
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent
    specs_path = repo_root / "data/api_specs/internal_tools.json"

    if specs_path.exists():
        try:
            with open(specs_path, "r", encoding="utf-8") as f:
                tools_spec = json.load(f)

            # Map action names to their parameter schemas
            spec_map = {
                t["name"]: t["parameters"]
                for t in tools_spec
                if "name" in t and "parameters" in t
            }

            # Sanitize before validation: coerce None/missing required fields to
            # safe string defaults so a single null never wipes all actions_taken.
            # This catches both:
            #   - summary=None from adversarial path (ingestion initialises
            #     justification=None; escalation.py's .get() fallback is bypassed)
            #   - parameters={} from LLM generating escalate_to_human for replied tickets
            actions = [_sanitize_action(a) for a in actions]
            state["actions_taken"] = actions

            for act in actions:
                action_name = act.get("action") or act.get("name")
                parameters = act.get("parameters", {})

                if action_name not in spec_map:
                    raise jsonschema.exceptions.ValidationError(
                        f"Action '{action_name}' is not a recognized internal tool."
                    )

                # Validate parameters against the schema
                schema = spec_map[action_name]
                jsonschema.validate(instance=parameters, schema=schema)

        except Exception as e:
            logger.error("Schema validation failed: %s. Wiping action array and escalating.", e)
            state["actions_taken"] = []
            state["status"] = "escalated"
            return state
    else:
        logger.warning("Tools spec file not found at %s. Skipping validation.", specs_path)

    # 3. PII De-vaulting
    try:
        # Devault the actions dictionary list
        state["actions_taken"] = pii_vault.devault_dict(state["actions_taken"])
    except Exception as e:
        logger.error("PII de-vaulting failed: %s. Escalating ticket.", e)
        state["status"] = "escalated"

    return state