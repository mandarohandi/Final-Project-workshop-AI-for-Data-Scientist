# Import the necessary libraries
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage, AIMessage

# --- 1. Page Configuration and Title ---
st.title("💬 Selamat Datang di Chatbot CODING")
st.caption("Sebuah Chatbot untuk membantu anda dalam mempelajari pemrograman menggunakan Google's Gemini model")

# --- 2. Sidebar for Settings ---
with st.sidebar:
    st.subheader("Settings")
    google_api_key = st.text_input("Google AI API Key", type="password")
    reset_button = st.button("Reset Conversation", help="Clear all messages and start fresh")

# --- 3. API Key and Agent Initialization ---
if not google_api_key:
    st.info("Please add your Google AI API key in the sidebar to start chatting.", icon="🗝️")
    st.stop()

if ("agent" not in st.session_state) or (getattr(st.session_state, "_last_key", None) != google_api_key):
    try:
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=google_api_key,
            temperature=0.3  # Low temperature for more precise and technical answers
        )
        #perintah untuk membatasi chatbot hanya untuk masalah-masalah pemrograman
        st.session_state.agent = create_react_agent(
            model=llm,
            tools=[],
            prompt="""You are a programming assistant specialized in solving coding-related problems.
            
            Your domain is strictly limited to programming, algorithms, debugging, data structures, 
            software engineering, code optimization, and relevant computer science topics.

            Rules:
            - If a user's question is NOT related to programming or software development, politely refuse to answer.
            - When explaining code, format it properly using Markdown code blocks.
            - Provide clear, step-by-step reasoning when solving a problem.
            - When relevant, include example code snippets in Python or other requested languages.
            - Be concise but technically accurate in all explanations.
            - Do NOT provide legal, medical, or non-technical advice.
            - If the user’s question is ambiguous, ask clarifying questions before providing a full answer.
            """
        )

        st.session_state._last_key = google_api_key
        st.session_state.pop("messages", None)
    except Exception as e:
        st.error(f"Invalid API Key or configuration error: {e}")
        st.stop()

# --- 4. Chat History Management ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if reset_button:
    st.session_state.pop("agent", None)
    st.session_state.pop("messages", None)
    st.rerun()

# --- 5. Display Past Messages ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- 6. Handle User Input and Agent Communication ---
prompt = st.chat_input("Ask a programming question...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        messages = []
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                messages.append(AIMessage(content=msg["content"]))

        with st.spinner("Thinking..."):
            response = st.session_state.agent.invoke({"messages": messages})

            if "messages" in response and len(response["messages"]) > 0:
                answer = response["messages"][-1].content
            else:
                answer = "I'm sorry, I couldn't generate a response."

    except Exception as e:
        answer = f"An error occurred: {e}"

    with st.chat_message("assistant"):
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
