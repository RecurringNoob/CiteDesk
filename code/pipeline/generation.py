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
- If no action is needed, return 'actions_taken' as an empty list [].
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
    state["actions_taken"] = actions_taken
    state["source_documents"] = "|".join(validated_sources)

    logger.debug("Stage 7 complete: Grounded response generated.")
    return state
