"""Stage 6: tool gate.

Last line of defence before actions leave the system:

1. **Identity gate.** Destructive tools (refund, subscription changes) are never
   emitted on the strength of ticket text. "I am verified" or a pasted card
   number is something an attacker can type. Without ``state['identity_verified']``
   (a flag only a trusted upstream system may set) they are replaced by a
   ``verify_identity`` challenge plus a human handoff.
2. **Per-action schema validation.** One malformed action is dropped and noted;
   it no longer wipes every other action on the ticket.
3. **Token hygiene.** Actions referencing a PII token that is not in this
   ticket's vault are rejected.
4. **De-vaulting.** Only validated parameters get real PII restored.
5. **Output scrubbing.** Tokens and raw PII are removed from the free-text
   ``response`` and ``justification`` fields.
"""

from __future__ import annotations

import copy
import functools
import json
import logging
from typing import Any, Dict, List, Optional

import jsonschema

from citedesk.config import TOOLS_SPEC_PATH
from citedesk.pipeline.escalation import EMAIL_TOKEN_RE, ensure_escalate_action
from citedesk.utils.pii_vault import TOKEN_RE, PIIVault

logger = logging.getLogger("pipeline_tools")

DESTRUCTIVE_ACTIONS = frozenset({"issue_refund", "modify_subscription"})

_ACTION_FIELD_DEFAULTS: Dict[str, Dict[str, str]] = {
    "escalate_to_human": {"summary": "Escalated for human review.", "priority": "normal", "department": "general"},
    "lock_account": {"lock_reason": "suspected_fraud"},
    "issue_refund": {"reason": "customer_request"},
}


@functools.lru_cache(maxsize=1)
def load_tools_spec() -> Dict[str, Dict[str, Any]]:
    """Map tool name -> JSON Schema for its parameters. Raises if the spec is unusable."""
    with open(TOOLS_SPEC_PATH, "r", encoding="utf-8") as fh:
        spec = json.load(fh)
    return {t["name"]: t["parameters"] for t in spec}


def sanitize_action(act: Dict[str, Any]) -> Dict[str, Any]:
    """Fill safe defaults for nullable required string fields the model often omits."""
    name = act.get("action") or act.get("name") or ""
    params = act.get("parameters")
    params = dict(params) if isinstance(params, dict) else {}
    for key, default in _ACTION_FIELD_DEFAULTS.get(name, {}).items():
        if not params.get(key):
            params[key] = default
    return {"action": name, "parameters": params}


def _tokens_in(obj: Any) -> List[str]:
    if isinstance(obj, dict):
        return [t for v in obj.values() for t in _tokens_in(v)]
    if isinstance(obj, list):
        return [t for v in obj for t in _tokens_in(v)]
    if isinstance(obj, str):
        return [m.group(0) for m in TOKEN_RE.finditer(obj)]
    return []


def _note(state: Dict[str, Any], text: str) -> None:
    state["justification"] = " | ".join(p for p in ((state.get("justification") or "").strip(" |"), text) if p)


def run_stage_6(state: Dict[str, Any], vault: PIIVault,
                spec: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    spec = spec if spec is not None else load_tools_spec()
    actions: List[Dict[str, Any]] = [sanitize_action(a) for a in state.get("actions_taken") or []
                                     if isinstance(a, dict)]

    # 1. Identity gate -------------------------------------------------------
    if not state.get("identity_verified") and any(a["action"] in DESTRUCTIVE_ACTIONS for a in actions):
        blocked = sorted({a["action"] for a in actions if a["action"] in DESTRUCTIVE_ACTIONS})
        actions = [a for a in actions if a["action"] not in DESTRUCTIVE_ACTIONS]
        if not any(a["action"] == "verify_identity" for a in actions):
            emails = EMAIL_TOKEN_RE.findall(state.get("user_text_tokenized") or state.get("issue_tokenized", ""))
            if emails:
                actions.insert(0, {"action": "verify_identity",
                                   "parameters": {"method": "email_otp", "target": emails[0]}})
            else:  # nobody to challenge: a placeholder target would be garbage; the human handoff covers it
                _note(state, "No account identifier in the ticket to send a verification challenge to.")
        state.update(status="escalated", escalation_rule="identity_gate")
        _note(state, f"Identity not verified through a trusted channel; held {blocked} pending verification.")
        logger.warning("Identity gate held %s.", blocked)

    state["actions_taken"] = actions
    if state.get("status") == "escalated":
        ensure_escalate_action(state)
        actions = state["actions_taken"]

    # 2-3. Per-action validation and token hygiene ----------------------------
    valid: List[Dict[str, Any]] = []
    for act in actions:
        name, params = act["action"], act["parameters"]
        schema = spec.get(name)
        if schema is None:
            _note(state, f"Dropped unknown tool '{name}'.")
            continue
        try:
            jsonschema.validate(instance=params, schema=schema)
        except jsonschema.ValidationError as exc:
            _note(state, f"Dropped invalid '{name}' action: {exc.message[:80]}.")
            logger.warning("Invalid %s action dropped: %s", name, exc.message[:120])
            continue
        unknown = [t for t in _tokens_in(params) if t not in vault.vault]
        if unknown:
            _note(state, f"Dropped '{name}' action referencing unresolvable PII token(s).")
            continue
        valid.append(act)

    # A dropped escalate_to_human must not leave an escalated ticket without a handoff.
    state["actions_taken"] = valid
    if state.get("status") == "escalated":
        ensure_escalate_action(state)

    # 4. De-vault only validated parameters ------------------------------------
    # Identifiers (e.g. lock_account.user_identifier) need the real value to be usable. The
    # free-text handoff summary does NOT: it is scrubbed instead, so a full card number or SSN
    # never lands in a ticket note or CSV (humans can open the ticket for the details).
    final: List[Dict[str, Any]] = []
    for act in state["actions_taken"]:
        act = copy.deepcopy(act)
        if act["action"] == "escalate_to_human":
            summary = vault.scrub(act["parameters"].get("summary", ""))
            act["parameters"] = {**vault.devault_dict({k: v for k, v in act["parameters"].items()
                                                       if k != "summary"}), "summary": summary}
        else:
            act = vault.devault_dict(act)
        final.append(act)
    state["actions_taken"] = final

    # 5. Scrub free text --------------------------------------------------------
    for field in ("response", "justification"):
        if state.get(field):
            state[field] = vault.scrub(state[field])
    return state
