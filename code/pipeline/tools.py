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
        # Check for verification signals: SSN/Credit Card tokens or keyword 'verified'
        has_ssn = "<US_SSN_" in issue_tokenized
        has_cc = "<CREDIT_CARD_" in issue_tokenized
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
            spec_map = {t["name"]: t["parameters"] for t in tools_spec if "name" in t and "parameters" in t}

            for act in actions:
                action_name = act.get("action")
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
