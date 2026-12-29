from contextlib import closing
from types import SimpleNamespace
from uuid import uuid4

import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent import open_database, workflow

st.set_page_config(page_title="Sprint Status Agent", page_icon="📋")
st.title("Sprint Status Agent")
st.caption("Demo workspace · Original synthetic sprint data")

with st.sidebar:
    sprint = int(st.selectbox("Sprint", [1, 2, 3], index=0))
    simulations = {"Normal": None, "Timeout once": "once", "Always timeout": "always"}
    failure = simulations[st.selectbox("Tracker simulation", list(simulations))]

if "saver" not in st.session_state:
    st.session_state.saver = InMemorySaver()

pending = st.session_state.get("pending")
draft, query, changes = st.columns(3)
generate = draft.button("Draft weekly report", type="primary", disabled=pending is not None)
ask = query.button("What’s been stuck?", disabled=pending is not None)

compare = changes.button("Compare ticket changes", disabled=pending is not None)

if generate or ask or compare:
    config = {"configurable": {"thread_id": uuid4().hex}}
    args = SimpleNamespace(source="demo", namespace="demo", fail=failure)
    with closing(open_database()) as db:
        graph = workflow(args, db, st.session_state.saver)
        result = graph.invoke({"sprint": sprint, "previous": sprint - 1 if sprint > 1 else None, "question": ask or compare, "compare": compare}, config)
    st.session_state.result = result
    if result.get("__interrupt__"):
        st.session_state.pending = (config, args)
    st.rerun()

result = st.session_state.get("result", {})
if result.get("retried"):
    st.info("The tracker timed out. The agent retried once.")
if result.get("error"):
    st.error(result["error"])
elif pending:
    st.markdown(result["__interrupt__"][0].value)
    st.caption("Approval is required before exporting this draft.")
    approve, reject = st.columns(2)
    approved = approve.button("Approve and export", type="primary")
    rejected = reject.button("Reject draft")
    if approved or rejected:
        config, args = pending
        with closing(open_database()) as db:
            graph = workflow(args, db, st.session_state.saver)
            st.session_state.result = graph.invoke(Command(resume=approved), config)
        del st.session_state.pending
        st.rerun()
elif result.get("export"):
    st.success(result["result"])
    st.markdown(result["report"])
    st.download_button("Download Markdown", result["report"] + "\n", file_name=result["export"], mime="text/markdown")
elif result.get("result"):
    st.markdown(result["result"])
else:
    st.write("Select sprint 1 to capture a baseline, then compare sprint 2 against it.")
