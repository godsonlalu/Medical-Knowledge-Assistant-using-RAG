import streamlit as st
import os
import tempfile
import uuid
from main import process_medical_query, ingest_pipeline, delete_namespace

st.set_page_config(page_title="Medical RAG Chatbot", page_icon="🩺", layout="centered")


# CHANGED: added a cached Pinecone connection check at startup.
# @st.cache_resource ensures this only runs once per app session (not on
# every rerun/interaction), and gives the user a clear loading indicator
# plus a fast, visible failure if Pinecone credentials/env are broken,
# rather than an obscure error later during ingestion or querying.
@st.cache_resource
def init_pinecone():
    from pinecone import Pinecone
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index = pc.Index("medical-knowledge-assistant")
    return index


with st.spinner("Connecting to Pinecone database..."):
    try:
        pinecone_index = init_pinecone()
    except Exception as e:
        st.error(f"Failed to connect to Pinecone: {e}")
        st.stop()

st.title("🩺 Medical RAG Chatbot")
st.write(
    "Upload one or more PDF documents to chat with them. "
    "I will ONLY answer based on the uploaded documents!"
)

# Generate a unique session ID for Pinecone namespaces
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "ingested_files" not in st.session_state:
    st.session_state.ingested_files = set()

if "messages" not in st.session_state:
    st.session_state.messages = []

# CHANGED: uploader_key added. Streamlit's file_uploader keeps the
# previously uploaded files "remembered" across reruns unless its key
# changes. Without this, clicking a clear/reset button wiped
# st.session_state.ingested_files but the uploader still returned the
# old files on the next rerun, which the ingestion loop below then
# treated as "new" and silently re-ingested - this was the "it keeps
# loading again after I clear" bug. Bumping this key on clear forces
# Streamlit to throw away the old widget (and its remembered files)
# and mount a fresh, empty uploader.
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

uploaded_files = st.file_uploader(
    "Choose PDF file(s)",
    type="pdf",
    accept_multiple_files=True,
    key=f"uploader_{st.session_state.uploader_key}",
)

if uploaded_files:
    new_files = [f for f in uploaded_files if f.name not in st.session_state.ingested_files]

    if new_files:
        progress_bar = st.progress(0.0, text="Starting ingestion...")
        status_text = st.empty()

        total_files = len(new_files)
        skipped = []
        ingested = []

        for file_idx, uploaded_file in enumerate(new_files):
            status_text.info(f"Processing **{uploaded_file.name}** ({file_idx + 1}/{total_files})...")

            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name

            # Check if already ingested in THIS session
            if uploaded_file.name in st.session_state.ingested_files:
                st.info(f"**{uploaded_file.name}** is already ingested — skipping.")
                skipped.append(uploaded_file.name)
                os.remove(tmp_path)
                continue

            def _make_progress_cb(file_idx, total_files, file_name):
                def _cb(current, total, message):
                    file_fraction = (current / total) if total else 0
                    overall = (file_idx + file_fraction) / total_files
                    progress_bar.progress(
                        min(overall, 1.0),
                        text=f"{file_name}: {message}",
                    )
                return _cb

            try:
                ingest_pipeline(
                    tmp_path,
                    original_filename=uploaded_file.name,
                    namespace=st.session_state.session_id,
                    progress_callback=_make_progress_cb(file_idx, total_files, uploaded_file.name),
                )
                st.session_state.ingested_files.add(uploaded_file.name)
                ingested.append(uploaded_file.name)
            except Exception as e:
                st.error(f"Error ingesting {uploaded_file.name}: {e}")
            finally:
                os.remove(tmp_path)

        progress_bar.progress(1.0, text="Done!")
        parts = []
        if ingested:
            parts.append(f"Ingested: {', '.join(ingested)}")
        if skipped:
            parts.append(f"Skipped (already ingested): {', '.join(skipped)}")
        status_text.success(" | ".join(parts) if parts else "Done!")

if st.session_state.ingested_files:
    st.divider()

    # CHANGED: split the old single "Clear all" button into two buttons.
    # Before, there was only one button that wiped documents AND chat
    # together, and (combined with the uploader-key bug above) triggered
    # an unwanted re-ingestion loop. Now:
    #   - "Clear chat"  -> wipes only the conversation, keeps documents.
    #   - "Clear all"   -> wipes documents + chat + resets the uploader.
    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        st.markdown(f"📚 **Loaded documents:** {', '.join(sorted(st.session_state.ingested_files))}")
    with col2:
        if st.button("Clear chat", use_container_width=True, help="Clear the conversation only, keep documents loaded"):
            st.session_state.messages = []
            st.rerun()
    with col3:
        if st.button("Clear all", use_container_width=True, help="Remove documents and clear the conversation"):
            # Delete namespace from Pinecone
            delete_namespace(st.session_state.session_id)

            # Reset session state
            st.session_state.ingested_files = set()
            st.session_state.messages = []
            st.session_state.session_id = str(uuid.uuid4())  # Generate new session ID
            st.session_state.uploader_key += 1  # Force the file_uploader widget to reset
            st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question about your uploaded documents..."):
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                history = st.session_state.messages[:-1]
                try:
                    response = process_medical_query(
                        prompt,
                        conversation_history=history,
                        namespace=st.session_state.session_id,
                    )
                except Exception as e:
                    response = f"An error occurred while answering: {e}"
                st.markdown(response)

        st.session_state.messages.append({"role": "assistant", "content": response})
else:
    st.info("Please upload one or more PDF documents above to begin chatting.")