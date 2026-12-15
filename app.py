import streamlit as st
import joblib
import re
import numpy as np

# Load saved model files
model = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')
encoder = joblib.load('encoder.pkl')

rude_words = ['fuck', 'shit', 'bitch', 'asshole', 'idiot', 'stupid', 'shut up', 'hate you']

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

st.title("AI Message Tone Checker")
st.write("Type a message below to check how your words might sound before you hit send.")

message = st.text_area("Your Message:", placeholder="Type a text message or email draft here...")

if st.button("Check Message Tone"):
    if not message.strip():
        st.warning("Please type a message first.")
    else:
        cleaned = clean_text(message)

        if any(word in cleaned.split() or word in cleaned for word in rude_words):
            st.error("Detected Tone: HOSTILE / PROFANE (100%)\n\n⚠️ Warning: This message contains profanity or rude language. Do not send this!")
        else:
            vectorized = vectorizer.transform([cleaned])
            probs = model.predict_proba(vectorized)[0]
            best_idx = np.argmax(probs)
            emotion = encoder.inverse_transform([best_idx])[0]
            confidence = probs[best_idx] * 100

            if emotion in ['anger', 'sadness', 'fear']:
                st.warning(f"Detected Tone: {emotion.upper()} ({confidence:.1f}%)\n\n⚠️ Warning: This message might sound upset, harsh, or anxious. Consider softening your wording before sending.")
            else:
                st.success(f"Detected Tone: {emotion.upper()} ({confidence:.1f}%)\n\n✅ Safe to send: This message sounds positive or friendly.")
