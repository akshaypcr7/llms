"""
Multimodal AI Playground (Streamlit)
====================================
A web UI mirroring the `llms.ipynb` notebook: pick a TASK, a PROVIDER and a
MODEL, then run it. Supported tasks:

    1. Text  -> Text         (OpenAI, Groq, Gemini)
    2. Image -> Text          (OpenAI, Groq, Gemini)
    3. Audio -> Text          (Gemini)
    4. Text  -> Image          (OpenAI image-generation tool)
    5. Text  -> Audio / TTS    (Gemini TTS)

API keys are read from the `.env` file in this folder. The sidebar shows which
keys are detected.

Run with:  streamlit run streamlit_app.py
"""

import os
import io
import base64
import wave

import streamlit as st
from dotenv import load_dotenv

# Load keys from the .env that sits next to this file.
# override=True so the .env wins over any stale key already in the environment.
load_dotenv(override=True)

# ---------------------------------------------------------------------------
# Lazy / guarded imports — a missing package only disables its provider,
# it does not crash the whole app.
# ---------------------------------------------------------------------------
try:
    from langchain_openai import ChatOpenAI
except Exception:
    ChatOpenAI = None

try:
    from langchain_groq import ChatGroq
except Exception:
    ChatGroq = None

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
except Exception:
    ChatGoogleGenerativeAI = None

from langchain_core.messages import HumanMessage, SystemMessage


# ---------------------------------------------------------------------------
# Registry: which providers + models serve which task.
# ---------------------------------------------------------------------------
TEXT_PROVIDERS = {
    "OpenAI": ["gpt-4o-mini", "gpt-4o", "gpt-5-nano"],
    "Groq":   ["qwen/qwen3-32b", "llama-3.3-70b-versatile", "openai/gpt-oss-20b"],
    "Gemini": ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.5-pro"],
}

TASKS = {
    "Text → Text": TEXT_PROVIDERS,
    "Image → Text": {
        "OpenAI": ["gpt-4o-mini", "gpt-4o"],
        "Groq":   ["meta-llama/llama-4-scout-17b-16e-instruct"],
        "Gemini": ["gemini-2.5-flash", "gemini-2.5-pro"],
    },
    "Audio → Text": {
        "Gemini": ["gemini-2.5-flash", "gemini-2.5-pro"],
    },
    "Text → Image": {
        "OpenAI": ["gpt-4o-mini", "gpt-4.1-mini"],
    },
    "Text → Audio (TTS)": {
        "Gemini": ["gemini-2.5-flash-preview-tts"],
    },
}

# Which env var holds each provider's key.
PROVIDER_KEY_ENV = {
    "OpenAI": "OPENAI_API_KEY",
    "Groq":   "GROQ_API_KEY",
    "Gemini": "GOOGLE_API_KEY",
}

# Gemini TTS prebuilt voices.
TTS_VOICES = ["Kore", "Puck", "Charon", "Fenrir", "Aoede", "Leda", "Orus", "Zephyr"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def encode_bytes(data: bytes) -> str:
    return base64.b64encode(data).decode("utf-8")


def extract_text(response) -> str:
    """Pull plain text out of a LangChain response whose content may be a
    string or a list of content blocks."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", ""))
            else:
                parts.append(str(block))
        return "".join(parts)
    return str(content)


def get_chat_llm(provider, model, temperature, max_tokens):
    """Return a ready-to-invoke LangChain chat model for a given provider."""
    if provider == "OpenAI":
        if ChatOpenAI is None:
            raise RuntimeError("langchain-openai is not installed.")
        # GPT-5 models only accept the default temperature (1); passing a custom
        # value returns a 400, so omit it for that family.
        kwargs = {"model": model, "max_tokens": max_tokens}
        if not model.startswith("gpt-5"):
            kwargs["temperature"] = temperature
        return ChatOpenAI(**kwargs)
    if provider == "Groq":
        if ChatGroq is None:
            raise RuntimeError("langchain-groq is not installed.")
        return ChatGroq(model=model, temperature=temperature, max_tokens=max_tokens)
    if provider == "Gemini":
        if ChatGoogleGenerativeAI is None:
            raise RuntimeError("langchain-google-genai is not installed.")
        return ChatGoogleGenerativeAI(
            model=model, temperature=temperature, max_output_tokens=max_tokens
        )
    raise ValueError(f"Unknown provider: {provider}")


def build_image_message(provider, prompt_text, image_bytes, mime):
    """Different providers want a slightly different image payload."""
    b64 = encode_bytes(image_bytes)
    text_block = {"type": "text", "text": prompt_text or "Describe this image in detail."}
    if provider == "Gemini":
        image_block = {"type": "image_url", "image_url": f"data:{mime};base64,{b64}"}
    else:  # OpenAI, Groq
        image_block = {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
    return HumanMessage(content=[text_block, image_block])


def build_audio_message(prompt_text, audio_bytes, mime):
    b64 = encode_bytes(audio_bytes)
    return HumanMessage(content=[
        {"type": "text", "text": prompt_text or "Transcribe this audio into English text."},
        {"type": "media", "mime_type": mime, "data": b64},
    ])


def gemini_tts(text, voice, model):
    """Generate speech with the google-genai SDK and return WAV bytes."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
    response = client.models.generate_content(
        model=model,
        contents=text,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
                )
            ),
        ),
    )
    pcm = response.candidates[0].content.parts[0].inline_data.data

    # Wrap raw 24kHz mono 16-bit PCM in a WAV container.
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm)
    buf.seek(0)
    return buf.read()


def openai_generate_image(prompt_text, model, max_tokens):
    """Use OpenAI's image-generation tool (the bind_tools pattern from the notebook)."""
    llm = ChatOpenAI(model=model, max_tokens=max_tokens)
    llm_with_tools = llm.bind_tools([{"type": "image_generation", "quality": "low"}])
    ai_message = llm_with_tools.invoke(prompt_text)
    blocks = getattr(ai_message, "content_blocks", None) or []
    img = next((b for b in blocks if b.get("type") == "image"), None)
    if img and img.get("base64"):
        return base64.b64decode(img["base64"])
    return None


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Multimodal AI Playground", page_icon="🤖", layout="wide")
    st.title("🤖 Multimodal AI Playground")
    st.caption("Text · Image · Audio across OpenAI, Groq & Gemini")

    # ---- Sidebar: task / provider / model / params ----
    with st.sidebar:
        st.header("⚙️ Settings")
        task = st.selectbox("Task", list(TASKS.keys()))
        providers = TASKS[task]
        provider = st.selectbox("Provider", list(providers.keys()))

        models = providers[provider]
        model = st.selectbox("Model", models)
        custom_model = st.text_input("…or custom model id", "")
        if custom_model.strip():
            model = custom_model.strip()

        temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.1)
        max_tokens = st.number_input("Max tokens", 64, 8192, 1024, 64)

        # API key status for the selected provider.
        key_env = PROVIDER_KEY_ENV[provider]
        if os.getenv(key_env):
            st.success(f"✓ {key_env} loaded")
        else:
            st.error(f"✗ {key_env} not found in .env")

        with st.expander("All key status"):
            for prov, env in PROVIDER_KEY_ENV.items():
                mark = "✓" if os.getenv(env) else "✗"
                st.write(f"{mark} {prov} — `{env}`")

    # ---- Main panel per task ----
    if task == "Text → Text":
        _render_text_to_text(provider, model, temperature, max_tokens)
    elif task == "Image → Text":
        _render_image_to_text(provider, model, temperature, max_tokens)
    elif task == "Audio → Text":
        _render_audio_to_text(provider, model, temperature, max_tokens)
    elif task == "Text → Image":
        _render_text_to_image(provider, model, max_tokens)
    elif task == "Text → Audio (TTS)":
        _render_text_to_audio(model)


def _render_text_to_text(provider, model, temperature, max_tokens):
    st.subheader("💬 Text → Text")
    system_prompt = st.text_input("System prompt (optional)", "You are a helpful assistant.")
    user_prompt = st.text_area("Your message", "Explain multimodal AI in 3 sentences.", height=140)

    if st.button("Generate", type="primary"):
        with st.spinner(f"Calling {provider} · {model}…"):
            try:
                llm = get_chat_llm(provider, model, temperature, max_tokens)
                messages = []
                if system_prompt.strip():
                    messages.append(SystemMessage(content=system_prompt))
                messages.append(HumanMessage(content=user_prompt))
                response = llm.invoke(messages)
                st.markdown(extract_text(response))
            except Exception as e:
                st.error(f"Failed: {e}")


def _render_image_to_text(provider, model, temperature, max_tokens):
    st.subheader("🖼️ Image → Text")
    src = st.radio("Image source", ["Upload", "Image URL"], horizontal=True)
    image_bytes, mime, image_url = None, "image/png", None

    if src == "Upload":
        up = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "webp"])
        if up:
            image_bytes = up.read()
            mime = up.type or "image/png"
            st.image(image_bytes, width=320)
    else:
        image_url = st.text_input("Image URL")
        if image_url:
            st.image(image_url, width=320)

    prompt_text = st.text_input("Prompt", "Describe this image in detail.")

    if st.button("Analyze", type="primary"):
        if not image_bytes and not image_url:
            st.warning("Provide an image first.")
            return
        with st.spinner(f"Calling {provider} · {model}…"):
            try:
                llm = get_chat_llm(provider, model, temperature, max_tokens)
                if image_url:
                    # URL form works the same across providers.
                    if provider == "Gemini":
                        img_block = {"type": "image_url", "image_url": image_url}
                    else:
                        img_block = {"type": "image_url", "image_url": {"url": image_url}}
                    message = HumanMessage(content=[
                        {"type": "text", "text": prompt_text}, img_block
                    ])
                else:
                    message = build_image_message(provider, prompt_text, image_bytes, mime)
                response = llm.invoke([message])
                st.markdown(extract_text(response))
            except Exception as e:
                st.error(f"Failed: {e}")


def _render_audio_to_text(provider, model, temperature, max_tokens):
    st.subheader("🎙️ Audio → Text")
    up = st.file_uploader("Upload audio", type=["mp3", "wav", "m4a", "ogg"])
    prompt_text = st.text_input("Prompt", "Transcribe this audio into English text.")
    if up:
        st.audio(up)

    if st.button("Transcribe", type="primary"):
        if not up:
            st.warning("Upload an audio file first.")
            return
        with st.spinner(f"Calling {provider} · {model}…"):
            try:
                audio_bytes = up.read()
                mime = up.type or "audio/mpeg"
                llm = get_chat_llm(provider, model, temperature, max_tokens)
                message = build_audio_message(prompt_text, audio_bytes, mime)
                response = llm.invoke([message])
                st.markdown(extract_text(response))
            except Exception as e:
                st.error(f"Failed: {e}")


def _render_text_to_image(provider, model, max_tokens):
    st.subheader("🎨 Text → Image")
    st.caption("Uses OpenAI's image-generation tool.")
    prompt_text = st.text_area("Image prompt", "An elephant riding a skateboard, cartoon style.", height=100)

    if st.button("Draw", type="primary"):
        with st.spinner(f"Generating with {model}…"):
            try:
                if ChatOpenAI is None:
                    raise RuntimeError("langchain-openai is not installed.")
                img = openai_generate_image(prompt_text, model, max_tokens)
                if img:
                    st.image(img, caption=prompt_text)
                else:
                    st.warning("No image was returned by the model.")
            except Exception as e:
                st.error(f"Failed: {e}")


def _render_text_to_audio(model):
    st.subheader("🔊 Text → Audio (TTS)")
    st.caption("Uses Gemini TTS via the google-genai SDK.")
    text = st.text_area("Text to speak", "Hello students, today we are learning multimodal AI.", height=100)
    voice = st.selectbox("Voice", TTS_VOICES)

    if st.button("Speak", type="primary"):
        if not os.getenv("GOOGLE_API_KEY"):
            st.error("GOOGLE_API_KEY not found in .env")
            return
        with st.spinner(f"Synthesizing with {voice}…"):
            try:
                wav = gemini_tts(text, voice, model)
                st.audio(wav, format="audio/wav")
                st.download_button("Download WAV", wav, "speech.wav", "audio/wav")
            except Exception as e:
                st.error(f"Failed: {e}")


if __name__ == "__main__":
    main()
