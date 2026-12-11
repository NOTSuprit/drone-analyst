import streamlit as st
from agent.query import ask
from agent.zone_nl import apply_instruction, looks_like_zone_command, parse_zone_command
from dashboard.common import banner, page_header, frame_image, llm_if_allowed
from storage import store, zones as zs

EXAMPLES = ["What objects were in the video?", "Show all truck events", "What happened between 12:00 and 12:10?",
            "Any alerts?", "Summarise the video", "Mark the top-right quarter as a restricted zone at night called Roof Edge"]


def _describe(ins) -> str:
    if ins.action == "create_zone":
        return f"Create zone **{ins.zone_name}**" + (f" with a **{ins.rule.rule_type}** rule" if ins.rule else "")
    if ins.action == "delete_zone":
        return f"Delete zone **{ins.zone_name}** and its rules"
    return f"Update **{ins.rule.rule_type}** rule of **{ins.zone_name}**: " + ", ".join(
        f"{k}={getattr(ins.rule, k)}" for k in ins.rule.model_fields_set if k != "rule_type")


def render(conn):
    page_header("AGENT ASSISTANT", "Ask the assistant", "A grounded conversational layer over stored frames, events, alerts and zone configurations.")
    banner(conn)
    llm = llm_if_allowed(conn)
    st.caption("Answers come from stored results. " + ("LLM-assisted (grounded in query results)." if llm else "Rule-based fallback (no text LLM/API key used)."))
    hist = st.session_state.setdefault("chat", [])
    cols = st.columns(3)
    clicked = None
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 3].button(ex, key=f"ex{i}", width="stretch"):
            clicked = ex
    for m in hist:
        with st.chat_message(m["role"]):
            st.markdown(m["text"])
            for img in m.get("images", []):
                st.image(img, width=260)
    pend = st.session_state.get("pending_zone")
    if pend:
        st.info("Proposed change: " + _describe(pend))
        a, b, _ = st.columns([1, 1, 4])
        if a.button("Confirm", type="primary"):
            try:
                msg = apply_instruction(conn, pend)
                store.analyze(conn)
            except ValueError as e:
                msg = f"Could not apply: {e}"
            hist.append({"role": "assistant", "text": msg}); st.session_state.pop("pending_zone"); st.rerun()
        if b.button("Cancel"):
            st.session_state.pop("pending_zone"); hist.append({"role": "assistant", "text": "Cancelled."}); st.rerun()
    text = st.chat_input("Ask about the footage, or describe a zone ('restrict the left third at night')") or clicked
    if not text:
        return
    hist.append({"role": "user", "text": text})
    if looks_like_zone_command(text):
        ins = parse_zone_command(text, zs.list_zones(conn), llm)
        if ins.action == "clarify":
            hist.append({"role": "assistant", "text": ins.clarification_question})
        else:
            st.session_state["pending_zone"] = ins
            hist.append({"role": "assistant", "text": "I understood that as a zone change. Please confirm below before I apply it."})
    else:
        res = ask(conn, text, llm)
        imgs = [i for i in (frame_image(conn, f) for f in res["frames"][:6]) if i is not None]
        hist.append({"role": "assistant", "text": res["answer"] + f"\n\n*{res['answered_by']}*", "images": imgs})
    st.rerun()
