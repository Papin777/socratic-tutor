"""Streamlit demo: streamlit run app.py

The sidebar shows what happens inside the tutor (ladder level, confidence, guard,
learner memory), which is what the defense will ask about.
"""

from __future__ import annotations

import streamlit as st

from socratic_tutor.config import Settings
from socratic_tutor.exercises import load_exercises
from socratic_tutor.tutor import Tutor

st.set_page_config(page_title="Tuteur socratique", page_icon="🎓")
st.title("Tuteur socratique : évaluer un modèle de classification")

exercises = load_exercises()

with st.sidebar:
    st.header("Réglages")
    backend = st.selectbox("Modèle", ["ollama", "openai", "none"],
                           index=["ollama", "openai", "none"].index(Settings.from_env().backend)
                           if Settings.from_env().backend in {"ollama", "openai", "none"} else 0)
    choice = st.selectbox("Exercice", ["(choisi par la mémoire)"] + list(exercises))
    if st.button("Nouvelle session") or "tutor" not in st.session_state:
        settings = Settings.from_env()
        settings.backend = backend
        tutor = Tutor(settings=settings, exercises=exercises)
        st.session_state.tutor = tutor
        first = tutor.start(None if choice.startswith("(") else choice)
        st.session_state.chat = [("assistant", first.message)]
        st.session_state.last = first

tutor: Tutor = st.session_state.tutor

for role, text in st.session_state.chat:
    with st.chat_message(role):
        st.markdown(text.replace("\n", "  \n"))

if prompt := st.chat_input("Ta réponse, ou « je ne sais pas »"):
    st.session_state.chat.append(("user", prompt))
    turn = tutor.respond(prompt)
    st.session_state.chat.append(("assistant", turn.message))
    st.session_state.last = turn
    st.rerun()

with st.sidebar:
    st.header("Dans la tête du tuteur")
    last = st.session_state.last
    st.write(f"**Modèle :** {tutor.llm.name}")
    st.write(f"**Action :** {last.action}  \n**Étape :** {last.step_id}  \n"
             f"**Niveau d'aide :** {last.level} / 3")
    st.write(f"**Lecture de la réponse :** {last.verdict}  \n"
             f"**Confiance :** {last.confidence:.2f}  \n**Source :** {last.source}")
    if last.misconception:
        st.warning(f"Erreur diagnostiquée : {last.misconception}")
    if last.guard_triggered:
        st.error("La garde anti-fuite a bloqué un brouillon qui révélait une réponse.")
    st.header("Mémoire de l'apprenant")
    st.text(tutor.memory.summary())
