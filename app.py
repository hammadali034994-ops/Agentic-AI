"""The web page. Run by Streamlit Cloud."""
import streamlit as st

from agent import run_research

st.set_page_config(page_title="AI Research Agent", page_icon="🔎")
st.title("🔎 AI Research Agent")
st.write("Enter a topic. The agent searches the web and writes a report.")


def get_api_key() -> str:
    """Read the key from Streamlit secrets, or ask the visitor for one."""
    try:
        return st.secrets["GROQ_API_KEY"]
    except (KeyError, FileNotFoundError):
        return st.sidebar.text_input("Groq API key", type="password")


api_key = get_api_key()
topic = st.text_input("Research topic", placeholder="e.g. Solar energy in Pakistan")

if st.button("Write report", type="primary"):
    if not api_key:
        st.error("Add your Groq API key in Secrets or in the sidebar.")
    elif not topic.strip():
        st.error("Type a research topic first.")
    else:
        st.session_state.pop("report", None)
        try:
            with st.spinner("Researching... this can take a few minutes."):
                report, sources = run_research(topic.strip(), api_key)
            st.session_state.report = report
            st.session_state.sources = sources
        except Exception as error:
            if "rate" in str(error).lower() and "limit" in str(error).lower():
                st.error("Groq's free limit was reached. Wait a minute and try again.")
            else:
                st.error(f"Something went wrong: {error}")

# session_state keeps the report on screen after you click Download
if "report" in st.session_state:
    st.markdown(st.session_state.report)
    st.download_button("Download report", st.session_state.report, "report.md")
    with st.expander("Links the agent found"):
        for url, title in st.session_state.sources.items():
            st.markdown(f"- [{title}]({url})")
