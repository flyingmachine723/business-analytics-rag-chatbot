import streamlit as st
from business_chatbot import App, vectorize_data

# Load data + initialize app only once
if "app" not in st.session_state:
    vectorize_data()  # load data into ChromaDB
    st.session_state.app = App()
    st.session_state.messages = [{
        "role": "assistant",
        "content": st.session_state.app.get_first_message()
    }]

# Display existing chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Input from user
if prompt := st.chat_input("Ask me about sales, expenses, or market trends..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get assistant response
    with st.chat_message("assistant"):
        response = st.session_state.app.invoke_app(prompt)
        st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})
