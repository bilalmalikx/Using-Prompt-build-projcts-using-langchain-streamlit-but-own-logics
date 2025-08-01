import os
from dotenv import load_dotenv
import streamlit as st
from langchain.chat_models import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain.callbacks.base import BaseCallbackHandler

# 🔐 Load .env environment variables
load_dotenv()

# 🧠 Custom callback handler for streaming in Streamlit
class StreamlitCallbackHandler(BaseCallbackHandler):
    def __init__(self, container):
        self.container = container
        self.text = ""

    def on_llm_new_token(self, token: str, **kwargs) -> None:
        self.text += token
        self.container.markdown(self.render_chat(self.text), unsafe_allow_html=True)

    def render_chat(self, message):
        return f"""
            <div style='background-color:#f1f1f1;padding:10px;border-radius:10px;margin:10px 0;color:#333;'>
                <strong>🤖 GPT:</strong> {message}
            </div>
        """

# 🌐 LLM setup
llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0, streaming=True)

# 🎨 Streamlit page settings
st.set_page_config(page_title="💬 GPT Chat", page_icon="🤖", layout="centered")
st.title("🤖 Chat with GPT-3.5 (Live Response)")
st.markdown("Ask any question below and get a live streaming answer from GPT.")

# 💾 Session state setup
if "messages" not in st.session_state:
    st.session_state.messages = []

# 📥 Chat input
with st.form("chat_form", clear_on_submit=True):
    user_input = st.text_input("💬 Your Question:", "", key="chat_input")
    submitted = st.form_submit_button("🚀 Send")

# 📤 Handle submission
if submitted and user_input:
    # Add user message to session
    st.session_state.messages.append(HumanMessage(content=user_input))

    # Show user message
    st.markdown(f"""
        <div style='background-color:#DCF8C6;padding:10px;border-radius:10px;margin:10px 0;text-align:right;color:#000;'>
            <strong>🧍 You:</strong> {user_input}
        </div>
    """, unsafe_allow_html=True)

    # Streaming response container
    stream_response = st.empty()

    # Handle GPT response with streaming
    handler = StreamlitCallbackHandler(container=stream_response)
    response = llm.invoke([st.session_state.messages[-1]], config={"callbacks": [handler]})

    # Save assistant response to history
    st.session_state.messages.append(response)

# 📜 Chat history section
if st.session_state.messages:
    st.markdown("---")
    st.subheader("🧾 Chat History")
    for msg in st.session_state.messages:
        if isinstance(msg, HumanMessage):
            st.markdown(f"""
                <div style='background-color:#DCF8C6;padding:10px;border-radius:10px;margin:10px 0;text-align:right;color:#000;'>
                    <strong>🧍 You:</strong> {msg.content}
                </div>
            """, unsafe_allow_html=True)
        elif isinstance(msg, AIMessage):
            st.markdown(f"""
                <div style='background-color:#f1f1f1;padding:10px;border-radius:10px;margin:10px 0;color:#333;'>
                    <strong>🤖 GPT:</strong> {msg.content}
                </div>
            """, unsafe_allow_html=True)
