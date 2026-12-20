"""Streamlit 介面，只呼叫 API：streamlit run ui/app.py"""
import json
import os

import httpx
import streamlit as st

API = os.environ.get("RAGLLM_API", "http://127.0.0.1:8000")
st.set_page_config(page_title="ragllm", layout="wide")

tab_chat, tab_docs = st.tabs(["問答", "資料"])

with tab_chat:
    colls = [c["name"] for c in httpx.get(f"{API}/v1/collections", timeout=10).json()]
    picked = st.multiselect("搜尋範圍（不選就是全部）", colls)
    if "history" not in st.session_state:
        st.session_state.history = []
    for h in st.session_state.history:
        st.chat_message("user").write(h["q"])
        st.chat_message("assistant").write(h["a"])
    if q := st.chat_input("問點什麼，例如：上次網路帳單是多少？"):
        st.chat_message("user").write(q)
        box = st.chat_message("assistant")
        out, text, sources, done = box.empty(), "", [], {}
        with httpx.stream("POST", f"{API}/v1/query", json={"question": q, "collections": picked or None},
                          timeout=600) as r:
            ev = None
            for line in r.iter_lines():
                if line.startswith("event: "):
                    ev = line[7:]
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
                    if ev == "token":
                        text += data["text"]
                        out.markdown(text)
                    elif ev == "sources":
                        sources = data
                    elif ev == "done":
                        done = data
        with box.expander(f"來源（{len(sources)}）"):
            for s in sources:
                st.markdown(f"**[{s['n']}] {s['filename']}** {s['date']} {('p.' + str(s['page'])) if s['page'] else ''}")
                st.caption(s["snippet"])
        st.session_state.history.append({"q": q, "a": text, "id": done.get("query_log_id")})
        c1, c2 = st.columns(8)[:2]
        if c1.button("👍", key=f"up{done.get('query_log_id')}"):
            httpx.post(f"{API}/v1/feedback", json={"query_log_id": done["query_log_id"], "rating": 1})
        if c2.button("👎", key=f"down{done.get('query_log_id')}"):
            httpx.post(f"{API}/v1/feedback", json={"query_log_id": done["query_log_id"], "rating": -1})

with tab_docs:
    name = st.text_input("上傳到哪個資料集", "default")
    f = st.file_uploader("上傳檔案")
    if f and st.button("上傳"):
        r = httpx.post(f"{API}/v1/collections/{name}/documents", files={"file": (f.name, f.getvalue())})
        st.success(f"已排入匯入：工作 {r.json()['job_id']}")
    st.dataframe(httpx.get(f"{API}/v1/documents", timeout=10).json(), width="stretch")
