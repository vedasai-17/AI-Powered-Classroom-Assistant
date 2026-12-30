from contextlib import closing

import streamlit as st
from assistant.inference_engine import generate_response  
from assistant.safety import REFUSAL, check_question, is_unsafe_answer

st.set_page_config(page_title="AI Assistant", layout="wide")
st.title("🧠 Classroom AI Assistant")
st.write("Ask me any academic question!")

# Streamlit reruns this file on every question, so the chat is kept in
# session_state. It is cleared when the page is refreshed.
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Enter your question here")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Saved while it is written, so a new question does not lose a partial answer.
    answer = {"role": "assistant", "content": ""}
    st.session_state.messages.append(answer)

    with st.chat_message("assistant"):
        response_placeholder = st.empty()

        # An unsafe question gets a fixed message and never reaches the model.
        blocked_message = check_question(user_input)
        if blocked_message:
            answer["content"] = blocked_message
        else:
            # closing() stops the model if a new question interrupts this answer.
            with closing(generate_response(user_input)) as tokens:
                for token in tokens:
                    answer["content"] += token
                    if is_unsafe_answer(answer["content"]):
                        answer["content"] = REFUSAL
                        break
                    response_placeholder.markdown(answer["content"] + "▌")

        response_placeholder.markdown(answer["content"])
