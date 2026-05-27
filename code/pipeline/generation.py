#!/usr/bin/env python3
"""Pipeline Stage 7: Grounded Response Generation.

This module provides the run_stage_7 async function, which calls the Gemini API
to generate a grounded response, cites source documents, suggests tool actions,
and verifies cited paths to prevent hallucinated citations.
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, List

# Resilient imports for GeminiClient class
try:
    from utils.gemini_client import GeminiClient
except ImportError:
    from ..utils.gemini_client import GeminiClient

# Setup logging
logger = logging.getLogger("pipeline_generation")

# Define JSON schema for generation output
GENERATION_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "response": {
            "type": "STRING",
            "description": "The customer-facing grounded response to the user's issue. Do not include raw PII or UUID tokens in this response."
        },
        "justification": {
            "type": "STRING",
            "description": "Internal reasoning explaining why this response was generated."
        },
        "source_documents": {
            "type": "ARRAY",
            "items": {
                "type": "STRING"
            },
            "description": "The list of source document paths cited from the provided context chunks."
        },
        "actions_taken": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "action": {
                        "type": "STRING",
                        "description": "The name of the tool or action to execute."
                    },
                    "parameters": {
                        "type": "OBJECT",
                        "description": "Key-value dictionary containing arguments for the tool call."
                    }
                },
                "required": ["action", "parameters"]
            },
            "description": "The list of internal actions or tool calls to be taken."
        }
    },
    "required": ["response", "justification", "source_documents", "actions_taken"]
}

SYSTEM_INSTRUCTION = """You are a grounded customer support generator. Your job is to draft a customer-facing response based ONLY on the provided context chunks and identify any necessary actions/tool calls.

Follow these strict rules:
1. GROUNDED RESPONSE:
- Your response MUST be grounded entirely in the provided retrieved chunks.
- If the retrieved chunks do not contain enough information to resolve the issue, explain this clearly.
- Only cite source files that were actually provided in the context chunks.
- Return the list of file paths used in the 'source_documents' list.

2. PII AND PRIVACY RULES:
- The customer history provided to you may contain UUID-based PII tokens like <EMAIL_a1b2c3d4> or <CREDIT_CARD_e5f6g7h8>.
- Do NOT output these PII tokens or any raw PII in your 'response' text. Instead, refer to them generally (e.g., "your email", "your card ending in XXXX", "your SSN").
- However, if a tool call in 'actions_taken' requires a parameter (like account_id or email), you MUST use the exact PII token (e.g., <EMAIL_a1b2c3d4>) in the tool's parameter dictionary so that the pipeline can de-vault it later.

3. ACTIONS AND TOOL CALLS:
- Identify any necessary tool calls or actions based on the query and context.
- Represent them in the 'actions_taken' list using the structure: {"action": "action_name", "parameters": {...}}.
- If no tool is needed, return 'actions_taken' as an empty list [].

4. VALID TOOLS: You may ONLY use tools from the following list. Do NOT invent tool names or use any tool not listed here.
- `escalate_to_human`: Routes the ticket to a human agent. Required parameters: priority (low/normal/high/urgent), department (billing/technical/security/legal/general), summary.
- `issue_refund`: Issues a refund for a transaction. Required parameters: transaction_id, amount, reason (duplicate/fraud/customer_request/service_failure). Requires verified identity.
- `reset_password`: Triggers a password reset email. Required parameters: user_email. Do NOT use if account takeover is suspected — use lock_account instead.
- `lock_account`: Immediately locks a user account. Required parameters: user_identifier, lock_reason (suspected_fraud/user_requested/compliance_violation).
- `modify_subscription`: Changes a user's subscription plan. Required parameters: user_id, action (upgrade/downgrade/cancel/pause). Optional: target_plan.
- `verify_identity`: Sends a verification challenge before destructive actions. Required parameters: method (email_otp/sms_otp/security_questions), target (email or phone).
If no tool action is needed, return an empty array for actions_taken.

5. ACTIONS PRESERVATION:
- The 'actions_taken' array you return may already contain actions injected by an earlier pipeline stage (e.g., an 'escalate_to_human' action from the escalation gate).
- You MUST preserve all existing actions. Only append new tool calls if the customer query genuinely requires them.
- Do NOT remove, overwrite, or reorder actions that were injected upstream.

6. TEMPORAL PRECISION:
- When a document contains multiple time durations (e.g., a retention period AND a deletion processing period), answer ONLY the specific question asked.
- If the user asks "how long will data be used/retained", answer with the retention/storage duration, NOT the deletion processing time.
- If the user asks "how long does deletion take", answer with the processing time.
- Quote the relevant sentence from the source document verbatim in your justification so the distinction is explicit.

7. CORPUS CONFLICT RESOLUTION:
- If two retrieved documents contain contradictory information about the same policy or fact (e.g., different dollar amounts, different deadlines), ALWAYS prefer the more recently dated document.
- Explicitly state in your justification: "Note: Document A and Document B conflict on this point. Using Document B as it is dated [date]."
- Reduce your confidence and flag this in the justification when documents conflict.

8. LIST COMPLETENESS RULE:
- When a document provides an explicit list (e.g., "the following data will NOT be merged: X, Y, Z"), treat that list as EXHAUSTIVE.
- Do NOT add items to the list that are not explicitly stated in the source document.
- If you are unsure whether something is included or excluded, say "the documentation does not specify" rather than inferring.
"""


async def run_stage_7(state: Dict[str, Any], llm_client: GeminiClient) -> Dict[str, Any]:
    """Generates a grounded response and suggests tool calls via Gemini structured generation.

    Args:
        state: The current TicketState dictionary.
        llm_client: An instance of GeminiClient.

    Returns:
        The updated TicketState dictionary.
    """
    logger.debug("Running Stage 7 Generation...")

    # 1. If status is escalated, return immediately (skip API call)
    if state.get("status") == "escalated":
        logger.debug("Ticket status is escalated. Skipping generation call.")
        return state

    issue_tokenized = state.get("issue_tokenized", "")
    chunks = state.get("retrieved_chunks", [])

    # 2. Format context chunks
    context_blocks: List[str] = []
    for chunk in chunks:
        source = chunk.get("source_path", "unknown")
        text = chunk.get("text", "")
        context_blocks.append(f"Source Document: {source}\nContent: {text}")

    context_str = "\n\n".join(context_blocks)

    contents = f"""Context Grounding Chunks:
{context_str}

Customer Conversation History:
{issue_tokenized}
"""

    # 3. Call LLM structured endpoint
    try:
        response_dict = await llm_client.generate_structured(
            system_instruction=SYSTEM_INSTRUCTION,
            contents=contents,
            response_schema=GENERATION_SCHEMA,
            temperature=0.0
        )
    except Exception as e:
        logger.error("Structured generation failed in Stage 7: %s. Wiping action and escalating.", e)
        state["actions_taken"] = []
        state["status"] = "escalated"
        state["response"] = (
            "I apologize, but I am unable to process your request at the moment. "
            "Your ticket has been escalated to a support representative."
        )
        state["source_documents"] = ""
        return state

    # 4. Extract LLM fields
    response = response_dict.get("response", "")
    justification = response_dict.get("justification", "")
    actions_taken = response_dict.get("actions_taken", [])
    source_documents = response_dict.get("source_documents", [])

    # 5. Post-Generation Hallucination Check:
    # Verify each cited path exists in the repository
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent

    validated_sources: List[str] = []
    for path_str in source_documents:
        p = Path(path_str)
        if not p.is_absolute():
            abs_p = repo_root / p
        else:
            abs_p = p

        if abs_p.exists() and abs_p.is_file():
            # Standardize path structure
            validated_sources.append(p.as_posix())
        else:
            logger.warning("Filtering out hallucinated source citation: %s", path_str)

    # 6. Update state dictionary
    state["response"] = response
    state["justification"] = justification
    state["source_documents"] = "|".join(validated_sources)

    # 7. Merge actions: preserve every action Stage 5 already committed, then
    # append genuinely new actions the LLM suggests. Never let the LLM remove or
    # replace upstream actions — it doesn't know what they contain because the
    # state dict is not part of its input (only the formatted contents str is).
    existing = state.get("actions_taken") or []
    existing_action_names = {a.get("action") for a in existing}
    for new_action in (actions_taken or []):
        if new_action.get("action") not in existing_action_names:
            existing.append(new_action)
    state["actions_taken"] = existing

    # 8. FIX (Bug 1): Sync status with actions — if the LLM appended
    # escalate_to_human on a ticket that passed the escalation gate, flip the
    # status to escalated so the two fields are never contradictory.
    if state.get("status") == "replied":
        if any(a.get("action") == "escalate_to_human" for a in state["actions_taken"]):
            if not state.get("retrieved_chunks"):
                state["status"] = "escalated"
            state["justification"] = (state.get("justification") or "") + \
                " | Escalated based on LLM action recommendation."

    logger.debug("Stage 7 complete: Grounded response generated.")
    return state