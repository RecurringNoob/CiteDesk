def run_stage_6(state) -> dict:
    text = (state.get("issue_tokenized","") + " " + state.get("subject","")).lower()
    tools = list(state.get("actions_taken", []))
    existing = {a["action"] for a in tools}

    if ("identity stolen" in text or "account compromised" in text) \
       and "lock_account" not in existing:
        tools.insert(0, {"action": "lock_account",
                         "parameters": {"lock_reason": "suspected_fraud",
                                        "user_identifier": _extract_email(state)}})
    if "refund" in text and state.get("risk_level") in ("low","medium") \
       and "issue_refund" not in existing:
        tools.append({"action": "issue_refund",
                      "parameters": {"reason": "customer_request"}})
    if "cancel" in text and "subscription" in text \
       and "modify_subscription" not in existing:
        tools.append({"action": "modify_subscription",
                      "parameters": {"action": "cancel"}})
    state["actions_taken"] = tools
    return state