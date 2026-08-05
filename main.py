import os
import re
import sys
import time
import unicodedata
from typing import List, Dict, Any, Optional, Tuple

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

_groq_token = os.environ.get("GROQ_API_KEY", "")
if not _groq_token:
    raise ValueError(
        "GROQ_API_KEY not found in environment. Make sure a .env file "
        "containing GROQ_API_KEY=... exists in the same folder as main.py."
    )
os.environ["OPENAI_API_KEY"] = _groq_token
os.environ.setdefault("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")


def log_debug(msg: str):
    """Print debug messages to stderr so they always appear in the
    terminal even when Streamlit is capturing stdout."""
    print(msg, file=sys.stderr, flush=True)


def log_timing(label: str, seconds: float):
    """Dedicated timing logger so [TIMING] lines are easy to grep out
    of the rest of the debug output, e.g.:
        python main.py 2> log.txt; grep TIMING log.txt
    """
    log_debug(f"[TIMING] {label}: {seconds:.2f}s")

# ===========================================================================
# CONFIG (single source of truth for model names)
# ===========================================================================

LLM_MODEL_NAME = "llama-3.3-70b-versatile"

# CHANGED: switched from a locally-downloaded SentenceTransformer model
# (BAAI/bge-m3, ~560M params) to Pinecone's hosted inference API. Local
# CPU encoding was taking ~94s for 48 chunks (see [TIMING] logs); hosted
# inference offloads that compute to Pinecone's infrastructure. This also
# means EMBEDDING_MODEL_NAME is now a Pinecone-hosted model id, not a
# Hugging Face repo id, and EMBEDDING_DIMENSION must match what that model
# produces (must also match the Pinecone index's `dimension`).
EMBEDDING_MODEL_NAME = "llama-text-embed-v2"
EMBEDDING_DIMENSION = 1024

NEMO_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nemo_config")

STRICT_REFUSAL_MESSAGE = (
    "Sorry, I can't help you with that. I can only answer based on the "
    "documents you've uploaded."
)


_pinecone_client: Optional[Any] = None


def get_pinecone_client() -> Any:
    global _pinecone_client
    if _pinecone_client is None:
        from pinecone import Pinecone
        api_key = os.getenv("PINECONE_API_KEY", "dummy_key_if_not_set")
        _pinecone_client = Pinecone(api_key=api_key)
    return _pinecone_client


def get_pinecone_index(index_name: str = "medical-knowledge-assistant") -> Any:
    pc = get_pinecone_client()
    return pc.Index(index_name)


# ===========================================================================
# HOSTED EMBEDDINGS (Pinecone Inference)
# ===========================================================================

# CHANGED: replaces the old get_embedding_model()/SentenceTransformer.encode()
# path entirely. input_type must be "passage" when embedding document chunks
# at ingest time, and "query" when embedding a user's search query - the
# model uses this to produce better-aligned vectors for retrieval.
def embed_texts_hosted(texts: List[str], input_type: str = "passage") -> List[List[float]]:
    """
    Generates embeddings via Pinecone's hosted inference API instead of a
    locally-loaded model. Offloads compute to Pinecone's infrastructure,
    removing the local CPU bottleneck entirely.
    """
    if not texts:
        return []

    pc = get_pinecone_client()
    _t0 = time.time()

    all_embeddings: List[List[float]] = []
    batch_size = 96  # llama-text-embed-v2 max_batch_size
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        result = pc.inference.embed(
            model=EMBEDDING_MODEL_NAME,
            inputs=batch,
            parameters={
                "input_type": input_type,
                "truncate": "END",
                "dimension": EMBEDDING_DIMENSION,
            },
        )
        all_embeddings.extend([r["values"] for r in result])

    log_timing(f"Pinecone hosted embed ({len(texts)} texts, input_type={input_type})", time.time() - _t0)
    return all_embeddings


# ===========================================================================
# NEMO GUARDRAILS SETUP
# ===========================================================================

_rails_cache: Optional[Any] = None


def get_rails():
    global _rails_cache
    if _rails_cache is None:
        _t0 = time.time()
        from nemoguardrails import LLMRails, RailsConfig
        config = RailsConfig.from_path(NEMO_CONFIG_PATH)
        _rails_cache = LLMRails(config)
        log_timing("NeMo Guardrails cold-load (first call only)", time.time() - _t0)
    return _rails_cache


def input_guardrails(query: str) -> bool:
    log_debug(f"\n[DEBUG] --- Running Input Guardrails for Query: '{query}' ---")
    _t0 = time.time()
    rails = get_rails()
    try:
        log_debug("[DEBUG] Generating input rails check response...")
        result = rails.generate(
            messages=[{"role": "user", "content": query}],
            options={"rails": ["input"]},
        )
        if isinstance(result, dict):
            blocked = result.get("bot_intent") == "refuse" or result.get("blocked", False)
        else:
            blocked = False
        if blocked:
            log_debug("[DEBUG] Blocked by NeMo Guardrails: input rail triggered.")
            log_timing("input_guardrails (blocked)", time.time() - _t0)
            return False
        log_debug("[DEBUG] Input Guardrails Check: SAFE")
        log_timing("input_guardrails (passed)", time.time() - _t0)
        return True
    except Exception as e:
        log_debug(f"[DEBUG] Input guardrail check failed ({e}); failing closed (blocking).")
        log_timing("input_guardrails (errored)", time.time() - _t0)
        return False


def output_guardrails(response: str, context: str) -> bool:
    log_debug("\n[DEBUG] --- Running Output Guardrails ---")
    log_debug(f"[DEBUG] Checking generated response snippet: '{response[:150]}...'")
    _t0 = time.time()
    rails = get_rails()
    try:
        log_debug("[DEBUG] Generating output rails check response...")
        result = rails.generate(
            messages=[
                {"role": "user", "content": "N/A"},
                {"role": "assistant", "content": response},
            ],
            options={
                "rails": ["output"],
                "context": {"relevant_chunks": context, "bot_response": response},
            },
        )
        if isinstance(result, dict):
            blocked = result.get("bot_intent") == "refuse" or result.get("blocked", False)
        else:
            blocked = False
        if blocked:
            log_debug("[DEBUG] Blocked by NeMo Guardrails: output rail triggered.")
            log_timing("output_guardrails (blocked)", time.time() - _t0)
            return False
        log_debug("[DEBUG] Output Guardrails Check: SAFE")
        log_timing("output_guardrails (passed)", time.time() - _t0)
        return True
    except Exception as e:
        log_debug(f"[DEBUG] Output guardrail check failed ({e}); failing closed (blocking).")
        log_timing("output_guardrails (errored)", time.time() - _t0)
        return False


# ===========================================================================
# STEP 1: DOCUMENT INGESTION PHASE
# ===========================================================================

MEDICAL_SYMBOL_MAP = {
    "µg": "microgram",
    "µL": "microliter",
    "µm": "micrometer",
    "°C": " degrees Celsius",
    "°F": " degrees Fahrenheit",
    "±": "+/-",
    "≥": ">=",
    "≤": "<=",
    "→": "->",
    "™": "",
    "®": "",
    "•": "-",
}


def normalize_special_characters(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    for symbol, replacement in MEDICAL_SYMBOL_MAP.items():
        text = text.replace(symbol, replacement)
    text = "".join(ch for ch in text if ch.isprintable() or ch in ("\n", "\t"))
    return text


def regex_whitespace_cleanup(text: str) -> str:
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return text.strip()


FOOTER_CODE_PATTERN = re.compile(r"^\s*\d+[A-Za-z]?\.\d+\s*$")


def strip_footer_lines(text: str) -> str:
    lines = text.split("\n")
    kept = [ln for ln in lines if not FOOTER_CODE_PATTERN.match(ln.strip())]
    return "\n".join(kept)


PAGE_MARKER_PATTERN = re.compile(r"\[\[PAGE:(-?\d+)\]\]\n?")


def clean_document_layout_aware(pdf_path: str, original_filename: Optional[str] = None) -> List[Document]:
    import fitz
    import pymupdf4llm

    _t_total = time.time()

    pdf = fitz.open(pdf_path)
    pdf.close()

    _t0 = time.time()
    page_dicts = pymupdf4llm.to_markdown(pdf_path, page_chunks=True)
    log_timing(f"pymupdf4llm.to_markdown ({len(page_dicts)} pages)", time.time() - _t0)

    combined_parts = []

    _t0 = time.time()
    for page_dict in page_dicts:
        page_md = page_dict.get("text", "")

        meta = page_dict.get("metadata", {}) or {}
        page_num = (
            meta.get("page")
            if meta.get("page") is not None
            else page_dict.get("page")
        )
        if page_num is None:
            page_num = meta.get("page_number", page_dict.get("page_number"))
        if page_num is None:
            page_num = -1

        if page_num is not None and page_num != -1:
            page_num = page_num + 0

        lines = page_md.split("\n")
        if lines and re.match(r"^\s*\d+\s*$", lines[-1]):
            lines = lines[:-1]

        page_text = "\n".join(lines)
        page_text = normalize_special_characters(page_text)
        page_text = strip_footer_lines(page_text)
        page_text = regex_whitespace_cleanup(page_text)

        if page_text.strip():
            combined_parts.append(f"[[PAGE:{page_num}]]\n{page_text}")
    log_timing("per-page cleanup loop (normalize/strip/whitespace)", time.time() - _t0)

    if not combined_parts:
        return []

    source_name = os.path.basename(original_filename) if original_filename else os.path.basename(pdf_path)

    full_text = "\n\n".join(combined_parts)
    log_timing("clean_document_layout_aware TOTAL", time.time() - _t_total)
    return [Document(page_content=full_text, metadata={"source": source_name})]


def extract_page_and_clean(chunk_text: str) -> Tuple[str, int]:
    matches = PAGE_MARKER_PATTERN.findall(chunk_text)
    page_num = int(matches[0]) if matches else -1
    clean_text = PAGE_MARKER_PATTERN.sub("", chunk_text).strip()
    return clean_text, page_num


def scalar_quantize_embeddings(embeddings, bit_depth: int = 8):
    import numpy as np

    embeddings = np.asarray(embeddings, dtype=np.float32)
    qmin, qmax = (0, 255) if bit_depth == 8 else (0, 65535)
    dtype = np.uint8 if bit_depth == 8 else np.uint16

    mins = embeddings.min(axis=1, keepdims=True)
    maxs = embeddings.max(axis=1, keepdims=True)
    scale = (maxs - mins)
    scale[scale == 0] = 1e-8

    quantized = ((embeddings - mins) / scale * qmax).round().astype(dtype)
    dequantized = (quantized.astype(np.float32) / qmax) * scale + mins

    return quantized, dequantized, mins, maxs


# ===========================================================================
# METADATA-DRIVEN GENERATION HELPERS
# ===========================================================================

def extract_chunks_metadata_topics(chunk_texts: List[str], batch_size: int = 5) -> List[Dict[str, str]]:
    """
    Batched metadata extraction: processes chunks in small batches of `batch_size`
    (e.g., 5 chunks per LLM call) with truncated text snippets to respect
    rate/token limits (e.g. Groq 8k TPM limit).

    Falls back to per-chunk defaults (empty strings) if parsing fails,
    so ingestion never breaks because of this enrichment step.

    NOTE: not currently called from ingest_pipeline (see CHANGED note
    there) - kept here in case metadata-driven suggestions are re-enabled
    later. Left un-instrumented since it's dead code on the hot path.
    """
    if not chunk_texts:
        return []

    results = [{"subtopic": "", "entities": ""} for _ in chunk_texts]
    try:
        client = get_llm_client()
    except Exception as e:
        log_debug(f"[DEBUG] Could not get LLM client for metadata extraction: {e}")
        return results

    for batch_start in range(0, len(chunk_texts), batch_size):
        batch = chunk_texts[batch_start : batch_start + batch_size]
        numbered_chunks = "\n\n".join(
            f"[Chunk {batch_start + i + 1}]\n{text[:350]}" for i, text in enumerate(batch)
        )

        prompt = (
            "For EACH numbered chunk below, output exactly one line in this format:\n"
            "N | <3-6 word subtopic label> | <comma-separated key entities, max 5>\n\n"
            "Where N is the chunk number. If a chunk has no clear entities, leave that field empty.\n\n"
            f"{numbered_chunks}"
        )

        try:
            response = client.chat.completions.create(
                model=LLM_MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=180,
            )
            content = response.choices[0].message.content.strip()

            for line in content.split("\n"):
                line = line.strip()
                if not line or "|" not in line:
                    continue
                parts = [p.strip() for p in line.split("|")]
                if len(parts) < 2:
                    continue
                try:
                    idx = int(re.sub(r"[^\d]", "", parts[0])) - 1
                except ValueError:
                    continue
                if 0 <= idx < len(results):
                    subtopic = parts[1] if len(parts) > 1 else ""
                    entities = parts[2] if len(parts) > 2 else ""
                    results[idx] = {"subtopic": subtopic, "entities": entities}

        except Exception as e:
            log_debug(f"[DEBUG] Batched metadata extraction failed for batch {batch_start}: {e}")

    return results


def generate_metadata_driven_questions(
    retrieved_chunks: List[Dict],
    num_questions: int = 2,
) -> List[str]:
    """
    Generates relevant follow-up questions directly from retrieved document chunks
    and metadata.
    """
    if not retrieved_chunks:
        return []

    top_chunks = retrieved_chunks[:3]
    context_parts = []
    for i, m in enumerate(top_chunks):
        meta = m.get("metadata", {})
        subtopic = meta.get("subtopic", "")
        entities = meta.get("entities", "")
        text = meta.get("text", "")[:400]

        meta_info = f" (Topic: {subtopic}, Entities: {entities})" if (subtopic or entities) else ""
        context_parts.append(f"[Chunk {i+1}]{meta_info}\n{text}")

    context_text = "\n\n".join(context_parts)

    prompt = f"""You are a medical assistant. Based ONLY on the medical document context below, suggest {num_questions} clear, relevant follow-up questions that a user might ask to learn more about the topics mentioned.

Context:
{context_text}

Rules:
- Output ONLY the questions, one per line.
- Do not add bullet points, numbering, or introductory text."""

    _t0 = time.time()
    try:
        client = get_llm_client()
        response = client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=250,
        )
        content = response.choices[0].message.content.strip()
        lines = [re.sub(r"^\d+[\.\)]\s*|^[-*]\s*", "", line).strip() for line in content.split("\n")]
        questions = [q for q in lines if q and (len(q) > 10)]
        log_timing("generate_metadata_driven_questions", time.time() - _t0)
        return questions[:num_questions]
    except Exception as e:
        log_debug(f"[DEBUG] Metadata-driven question generation failed: {e}")
        log_timing("generate_metadata_driven_questions (errored)", time.time() - _t0)
        return []


def generate_query_expansion_suggestions(
    query: str,
    retrieved_chunks: List[Dict],
    num_suggestions: int = 3,
) -> List[str]:
    """
    Query-expansion based suggestions: generates semantically adjacent but
    different questions from the user's original query.
    """
    if not query.strip():
        return []

    chunk_summaries = []
    for i, m in enumerate(retrieved_chunks[:3]):
        meta = m.get("metadata", {})
        text = meta.get("text", "")[:300]
        source = meta.get("source", "")
        if text:
            chunk_summaries.append(f"[Doc {i+1}: {source}] {text}")

    context_hint = "\n".join(chunk_summaries) if chunk_summaries else "(no context)"

    prompt = f"""You are a medical knowledge assistant. The user just asked:
"{query}"

Based on the document context below, suggest exactly {num_suggestions} follow-up questions the user might want to ask next. Each question should explore a DIFFERENT angle of the same topic.

Use these medical expansion templates as inspiration:
- If the query is about a condition -> ask about its treatment, prognosis, or risk factors
- If the query is about a drug -> ask about side effects, dosage, or contraindications
- If the query is about a symptom -> ask about differential diagnosis or when to seek care
- If the query is about a mechanism -> ask about clinical significance or related conditions
- If the query is about treatment -> ask about alternatives, efficacy, or patient populations

Document context (for grounding):
{context_hint}

Rules:
- Output ONLY the questions, one per line.
- Each question must be short (under 15 words).
- Do NOT repeat or rephrase the original question.
- Do NOT add numbering, bullets, or any other formatting."""

    _t0 = time.time()
    try:
        client = get_llm_client()
        response = client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
        )
        content = response.choices[0].message.content.strip()
        lines = [
            re.sub(r"^\d+[\.)\]]\s*|^[-*•]\s*|^\*\*\d+\.\*\*\s*", "", line).strip()
            for line in content.split("\n")
        ]
        # CHANGED: previously required the line to literally end with "?",
        # which silently dropped valid questions whose trailing punctuation
        # the model rendered differently (or wrapped in quotes/markdown).
        # Now we just require a reasonable length and strip stray quotes,
        # and only fall back to raw non-empty lines if nothing survives.
        cleaned = []
        for q in lines:
            q = q.strip().strip('"').strip("*").strip()
            if q and len(q) > 10:
                cleaned.append(q)
        log_timing("generate_query_expansion_suggestions", time.time() - _t0)
        return cleaned[:num_suggestions]
    except Exception as e:
        log_debug(f"[DEBUG] Query-expansion suggestion generation failed: {e}")
        log_timing("generate_query_expansion_suggestions (errored)", time.time() - _t0)
        return []


def ingest_pipeline(
    pdf_path: str,
    index_name: str = "medical-knowledge-assistant",
    namespace: str = "",
    use_scalar_quantization: bool = False,
    progress_callback=None,
    original_filename: Optional[str] = None,
):
    _t_pipeline_total = time.time()

    if progress_callback:
        progress_callback(0.0, 1.0, "Parsing document layout...")
    _t0 = time.time()
    docs = clean_document_layout_aware(pdf_path, original_filename=original_filename)
    log_timing("STAGE: PDF parsing (clean_document_layout_aware)", time.time() - _t0)
    print(f"Parsed {len(docs)} combined document(s) (1 per PDF, spanning all pages).")

    if progress_callback:
        progress_callback(0.25, 1.0, "Splitting document into chunks...")
    _t0 = time.time()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = text_splitter.split_documents(docs)

    # CHANGED: a single page's text can exceed chunk_size and get split
    # into multiple chunks. The [[PAGE:N]] marker only appears once, at
    # the very start of a page's text - so only the FIRST chunk of that
    # page contains the marker; every subsequent chunk of the same page
    # previously fell back to page_num = -1, which caused resolve_citations
    # to silently drop the page number for those chunks. Since chunks are
    # produced in original document order, we forward-fill: if a chunk has
    # no marker of its own, it inherits the most recently seen page number
    # (it necessarily belongs to that same page, since a new page always
    # starts with its own marker).
    last_seen_page = -1
    for chunk in chunks:
        clean_text, page_num = extract_page_and_clean(chunk.page_content)
        if page_num == -1:
            page_num = last_seen_page
        else:
            last_seen_page = page_num
        chunk.page_content = clean_text
        chunk.metadata["page"] = page_num

    chunks = [c for c in chunks if c.page_content.strip()]
    log_timing(f"STAGE: chunking + page-marker extraction ({len(chunks)} chunks)", time.time() - _t0)

    print(f"Created {len(chunks)} chunks.")

    # CHANGED: subtopic/entity extraction used to call the LLM once per
    # batch of 5 chunks (~10 calls for a 48-chunk PDF), just to populate
    # a fallback path for suggested questions that's rarely used now that
    # query-expansion handles suggestions directly from the user's query.
    # That was burning a large chunk of the daily Groq token quota on
    # every single ingest, before a single chat question was even asked.
    # Skipping it here - generate_metadata_driven_questions() already
    # works fine with empty subtopic/entities, it just uses chunk text.
    if progress_callback:
        progress_callback(0.4, 1.0, f"Preparing metadata for {len(chunks)} chunks...")
    topic_metadata = [{"subtopic": "", "entities": ""} for _ in chunks]

    # CHANGED: previously loaded a local SentenceTransformer model and
    # called .encode() on CPU, which was the dominant cost of ingestion
    # (~94s for 48 chunks - see [TIMING] STAGE: embedding.encode() logs).
    # Now delegates to Pinecone's hosted inference API (embed_texts_hosted),
    # which offloads that compute off this machine entirely.
    if progress_callback:
        progress_callback(0.5, 1.0, f"Generating embeddings for {len(chunks)} chunks...")
    _t0 = time.time()
    texts = [chunk.page_content for chunk in chunks]
    embeddings = embed_texts_hosted(texts, input_type="passage")
    log_timing(f"STAGE: hosted embedding for {len(texts)} chunks", time.time() - _t0)

    if use_scalar_quantization:
        _t0 = time.time()
        _, embeddings, _, _ = scalar_quantize_embeddings(embeddings, bit_depth=8)
        log_timing("STAGE: scalar quantization", time.time() - _t0)
        print("Applied int8 scalar quantization (dequantized to float32 for Pinecone upsert).")

    if progress_callback:
        progress_callback(0.75, 1.0, "Connecting to Pinecone...")
    _t0 = time.time()
    pc = get_pinecone_client()

    if index_name not in [idx["name"] for idx in pc.list_indexes()]:
        if progress_callback:
            progress_callback(0.8, 1.0, f"Creating Pinecone index '{index_name}'...")
        from pinecone import ServerlessSpec
        pc.create_index(
            name=index_name,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(index_name).status["ready"]:
            time.sleep(1)
    log_timing("STAGE: Pinecone client/index setup", time.time() - _t0)

    index = get_pinecone_index(index_name)

    def _safe_metadata(chunk, topic_meta: Dict[str, str]) -> Dict[str, Any]:
        page = chunk.metadata.get("page")
        source = chunk.metadata.get("source")
        if source and source != "unknown":
            source = os.path.basename(source)
        else:
            source = "unknown"

        return {
            "text": chunk.page_content or "",
            "page": page if page is not None else -1,
            "source": source,
            "subtopic": topic_meta.get("subtopic", ""),
            "entities": topic_meta.get("entities", ""),
        }

    doc_stem = re.sub(r"[^a-zA-Z0-9_-]", "_", os.path.splitext(os.path.basename(pdf_path))[0])

    # CHANGED: embeddings from embed_texts_hosted() are already plain
    # Python lists (not numpy arrays), so the old `.tolist()` call is
    # removed - it would raise AttributeError on a hosted response.
    vectors_to_upsert = [
        {
            "id": f"{doc_stem}-chunk-{i}",
            "values": embeddings[i],
            "metadata": _safe_metadata(chunks[i], topic_metadata[i]),
        }
        for i in range(len(chunks))
    ]

    if progress_callback:
        progress_callback(0.9, 1.0, f"Upserting {len(vectors_to_upsert)} chunks to Pinecone...")
    _t0 = time.time()
    batch_size = 100
    for i in range(0, len(vectors_to_upsert), batch_size):
        batch = vectors_to_upsert[i : i + batch_size]
        if namespace:
            index.upsert(vectors=batch, namespace=namespace)
        else:
            index.upsert(vectors=batch)
    log_timing(f"STAGE: Pinecone upsert ({len(vectors_to_upsert)} vectors)", time.time() - _t0)

    if progress_callback:
        progress_callback(1.0, 1.0, "Ingestion complete!")
    log_timing("STAGE: TOTAL ingest_pipeline", time.time() - _t_pipeline_total)
    log_debug(f"[DEBUG] Upserted {len(vectors_to_upsert)} chunks to Pinecone index '{index_name}' in namespace '{namespace}'.")


def delete_namespace(namespace: str, index_name: str = "medical-knowledge-assistant"):
    if not namespace:
        return
    log_debug(f"[DEBUG] Deleting namespace '{namespace}' from index '{index_name}'.")
    try:
        index = get_pinecone_index(index_name)
        index.delete(delete_all=True, namespace=namespace)
        log_debug(f"[DEBUG] Successfully deleted namespace '{namespace}'.")
    except Exception as e:
        log_debug(f"[DEBUG] Failed to delete namespace '{namespace}': {e}")


def ingest_multiple_pdfs(pdf_paths: List[str], index_name: str = "medical-knowledge-assistant", use_scalar_quantization: bool = False):
    for path in pdf_paths:
        print(f"\n--- Ingesting {path} ---")
        ingest_pipeline(path, index_name=index_name, use_scalar_quantization=use_scalar_quantization, original_filename=os.path.basename(path))


INGEST_LOG_PATH = ".ingested_files.json"


def _load_ingest_log(log_path: str) -> Dict[str, float]:
    if os.path.exists(log_path):
        try:
            import json
            with open(log_path, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_ingest_log(log_path: str, log: Dict[str, float]):
    import json
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)


def ingest_folder(
    folder_path: str,
    index_name: str = "medical-knowledge-assistant",
    force_reingest: bool = False,
    log_path: str = INGEST_LOG_PATH,
    use_scalar_quantization: bool = False,
):
    if not os.path.isdir(folder_path):
        raise NotADirectoryError(f"'{folder_path}' is not a valid folder path.")

    all_pdf_paths = sorted(
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if f.lower().endswith(".pdf")
    )

    if not all_pdf_paths:
        print(f"No PDF files found in '{folder_path}'.")
        return

    ingest_log = _load_ingest_log(log_path)

    if force_reingest:
        pdf_paths_to_ingest = all_pdf_paths
        print(f"force_reingest=True: re-ingesting all {len(all_pdf_paths)} PDF(s).")
    else:
        pdf_paths_to_ingest = []
        for p in all_pdf_paths:
            mtime = os.path.getmtime(p)
            if ingest_log.get(p) == mtime:
                print(f"Skipping already-ingested (unchanged): {p}")
            else:
                pdf_paths_to_ingest.append(p)

    if not pdf_paths_to_ingest:
        print("No new or changed PDFs to ingest.")
        return

    print(f"Ingesting {len(pdf_paths_to_ingest)} PDF(s):")
    for p in pdf_paths_to_ingest:
        print(f"  - {p}")

    ingest_multiple_pdfs(pdf_paths_to_ingest, index_name=index_name, use_scalar_quantization=use_scalar_quantization)

    for p in pdf_paths_to_ingest:
        ingest_log[p] = os.path.getmtime(p)
    _save_ingest_log(log_path, ingest_log)


# ===========================================================================
# METADATA HELPERS
# ===========================================================================

SOURCE_INTENT_PATTERNS = [
    r"\bsource\b",
    r"\bwhich (document|file|pdf)\b",
    r"\bwhere (is|did) this (come from|from)\b",
    r"\bwhat (document|file|pdf)\b",
    r"\bfilename\b",
    r"\bfile name\b",
]


def query_asks_for_source(query: str) -> bool:
    q = query.lower()
    return any(re.search(p, q) for p in SOURCE_INTENT_PATTERNS)


# ===========================================================================
# STEP 2: QUERY PROCESSING PHASE
# ===========================================================================

_llm_client_cache: Optional[OpenAI] = None


def get_llm_client() -> OpenAI:
    global _llm_client_cache
    if _llm_client_cache is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in environment. Check your .env file.")
        _llm_client_cache = OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=api_key,
        )
    return _llm_client_cache


def decompose_query(query: str) -> List[str]:
    word_count = len(query.split())
    multi_part_signals = [" and ", " vs ", " versus ", "compare", "difference between"]
    looks_compound = any(sig in query.lower() for sig in multi_part_signals)

    if word_count <= 12 and not looks_compound:
        return [query]

    prompt = (
        "You are a medical query processor. Break down the following complex "
        "question into 1-3 simple, independent sub-queries for vector search. "
        "Output ONLY the sub-queries, one per line. Do not add any "
        f"introductory text.\nQuestion: {query}"
    )
    _t0 = time.time()
    try:
        client = get_llm_client()
        response = client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=100,
        )
        content = response.choices[0].message.content
        sub_queries = [q.strip("- ").strip() for q in content.split("\n") if q.strip()]
        log_timing("decompose_query (LLM call)", time.time() - _t0)
        if not sub_queries:
            return [query]
        return sub_queries
    except Exception as e:
        print(f"Query decomposition failed: {e}. Using original query.")
        log_timing("decompose_query (errored)", time.time() - _t0)
        return [query]


def retrieve_context(
    query: str,
    index_name: str = "medical-knowledge-assistant",
    namespace: str = "",
    top_k: int = 8,
    final_top_n: int = 6,
    min_score: float = 0.35,
) -> List[Dict]:
    log_debug(f"\n[DEBUG] --- Retrieving Context for Query: '{query}' ---")
    _t_total = time.time()

    sub_queries = decompose_query(query)
    log_debug(f"[DEBUG] Decomposed Queries: {sub_queries}")

    log_debug("[DEBUG] Connecting to Pinecone...")
    index = get_pinecone_index(index_name)

    all_results: Dict[str, Dict] = {}

    for sq in sub_queries:
        log_debug(f"[DEBUG] Embedding sub-query: '{sq}'...")
        _t0 = time.time()
        # CHANGED: query embedding now goes through Pinecone's hosted
        # inference too (input_type="query" tells the model this is a
        # search query, not a passage - matches ingest-time "passage" type).
        vector = embed_texts_hosted([sq], input_type="query")[0]
        log_timing(f"query embedding for sub-query '{sq[:40]}'", time.time() - _t0)

        log_debug(f"[DEBUG] Querying Pinecone index '{index_name}' (top_k={top_k}, namespace='{namespace}')...")
        _t0 = time.time()
        if namespace:
            res = index.query(vector=vector, top_k=top_k, include_metadata=True, namespace=namespace)
        else:
            res = index.query(vector=vector, top_k=top_k, include_metadata=True)
        log_timing(f"Pinecone query for sub-query '{sq[:40]}'", time.time() - _t0)

        log_debug(f"[DEBUG] Pinecone returned {len(res['matches'])} matches.")
        for match in res["matches"]:
            src = match["metadata"].get("source") if match.get("metadata") else "unknown"
            page = match["metadata"].get("page") if match.get("metadata") else -1
            log_debug(f"  - Match ID: {match['id']}, Score: {match['score']:.4f}, Source: {src}, Page: {page}")
            if match["score"] < min_score:
                log_debug(f"    [Skipped] Score {match['score']:.4f} < min_score {min_score}")
                continue
            chunk_id = match["id"]
            if chunk_id not in all_results or match["score"] > all_results[chunk_id]["score"]:
                all_results[chunk_id] = match

    sorted_matches = sorted(all_results.values(), key=lambda x: x["score"], reverse=True)
    final_matches = sorted_matches[:final_top_n]
    log_debug(f"[DEBUG] Final retrieved and filtered matches: {len(final_matches)}")
    log_timing(f"retrieve_context TOTAL ({len(sub_queries)} sub-quer{'y' if len(sub_queries)==1 else 'ies'})", time.time() - _t_total)
    return final_matches


# ===========================================================================
# STEP 3: GENERATION PHASE
# ===========================================================================


def resolve_citations(llm_answer: str, retrieved_chunks: List[Dict]) -> str:
    """
    Replaces [Chunk N] placeholders (and unicode bracket variants like
    [Chunk N]) generated by the LLM with true, programmatically attached
    metadata [Source: <source>, Page: <page>].

    CHANGED: previously this returned the answer completely unchanged
    when the model cited zero chunks (a frequent occurrence with small,
    fast models on Groq, which often ignore citation-format instructions).
    That was the direct cause of "no source/page shown" - there was no
    fallback path at all. Now, if the model produced no valid [Chunk N]
    tags, we append a deduplicated "Sources" list built directly from the
    chunks that were actually retrieved and used as context, so source/page
    info is always shown regardless of whether the model cooperated.
    """
    pattern = re.compile(r"[\[【]\s*(?:Chunk|chunk)\s*(\d+)\s*[\]】]", re.IGNORECASE)

    def format_meta(chunk_idx: int) -> Optional[str]:
        if 0 <= chunk_idx < len(retrieved_chunks):
            meta = retrieved_chunks[chunk_idx].get("metadata", {})
            src = meta.get("source", "unknown")
            if src != "unknown":
                src = os.path.basename(src)
            page = meta.get("page", -1)
            if page != -1:
                return f"[Source: {src}, Page: {page}]"
            else:
                return f"[Source: {src}]"
        return None

    found_any = False

    def replace_match(match):
        nonlocal found_any
        idx = int(match.group(1)) - 1
        formatted = format_meta(idx)
        if formatted:
            found_any = True
        # If the LLM cited a chunk number that doesn't exist in what was
        # actually retrieved, drop the tag silently rather than show a
        # broken/hallucinated reference to the user.
        return formatted if formatted else ""

    resolved = pattern.sub(replace_match, llm_answer)

    if not found_any:
        seen = set()
        lines = []
        for m in retrieved_chunks:
            meta = m.get("metadata", {})
            src = meta.get("source", "unknown")
            if src != "unknown":
                src = os.path.basename(src)
            page = meta.get("page", -1)
            key = (src, page)
            if key in seen:
                continue
            seen.add(key)
            if page != -1:
                lines.append(f"- {src}, Page {page}")
            else:
                lines.append(f"- {src}")
        if lines:
            resolved = resolved.rstrip() + "\n\n**Sources:**\n" + "\n".join(lines)

    return resolved


def generate_response(
    query: str,
    retrieved_chunks: List[Dict],
    conversation_history: Optional[List[Dict[str, str]]] = None,
) -> str:
    context_parts = []
    for i, m in enumerate(retrieved_chunks):
        text = m.get("metadata", {}).get("text", "")
        context_parts.append(f"[Chunk {i+1}]\n{text}")

    context_text = "\n\n".join(context_parts)

    system_prompt = """You are a Medical Knowledge Assistant. Answer ONLY using the information
provided in the retrieved context below. Do not use any external or
general medical knowledge, even if you know the answer.

If the answer is not present in the provided context, respond exactly with:
"Sorry, I can't help you with that. I can only answer based on the
documents you've uploaded."

Do not speculate, infer beyond the context, or fabricate information.
When the context contains enough relevant detail, give a thorough,
well-developed answer. Use all relevant details found in the context,
including specific numbers, mechanisms, and study findings where present.

CRITICAL INSTRUCTION FOR CITATIONS:
When you use information from the context, cite it using EXACTLY this format: [Chunk N]
where N is a single number matching one of the [Chunk N] labels shown in the context above.

Rules:
- One number per tag only. Correct: [Chunk 1][Chunk 2]. Incorrect: [Chunk 1, 2] or [Chunks 1 and 2].
- If multiple chunks support a sentence, place multiple separate tags next to each other, e.g. [Chunk 1][Chunk 3].
- Never invent a chunk number that was not shown to you in the context.
- Do not invent source names or page numbers yourself. Only output the chunk tag; the real source and page are attached automatically afterward.
- You MUST include at least one [Chunk N] tag somewhere in your answer whenever you use the context."""

    log_debug("\n[DEBUG] System prompt sent to LLM:")
    log_debug(system_prompt)

    messages = [{"role": "system", "content": system_prompt}]

    if conversation_history:
        messages.extend(conversation_history)

    messages.append(
        {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion:\n{query}"}
    )

    _t0 = time.time()
    try:
        client = get_llm_client()
        response = client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=messages,
            max_tokens=600,
        )
        log_timing("generate_response (main answer LLM call)", time.time() - _t0)
        return response.choices[0].message.content.strip()
    except Exception as e:
        log_timing("generate_response (errored)", time.time() - _t0)
        return f"Generation failed: {e}"


MAX_HISTORY_TURNS = 6

# Keyed per namespace so each document/session's cache stays isolated
# (a single shared list would leak citations across sessions/namespaces).
_last_matches_cache: Dict[str, List[Dict]] = {}


def process_medical_query(
    query: str,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    namespace: str = "",
) -> str:
    """
    End-to-End processing for a user query.
    """
    global _last_matches_cache
    _t_pipeline_total = time.time()
    log_debug(f"\n[DEBUG] === process_medical_query started for query: '{query}' ===")

    if not input_guardrails(query):
        log_debug("[DEBUG] Query blocked by input guardrails. Returning refusal.")
        log_timing("process_medical_query TOTAL (blocked at input guardrail)", time.time() - _t_pipeline_total)
        return STRICT_REFUSAL_MESSAGE

    trimmed_history = None
    if conversation_history:
        trimmed_history = conversation_history[-(MAX_HISTORY_TURNS * 2):]

    cached_for_namespace = _last_matches_cache.get(namespace, [])

    is_short_source_followup = (
        query_asks_for_source(query)
        and len(query.split()) <= 8
        and len(cached_for_namespace) > 0
    )

    if is_short_source_followup:
        log_debug("[DEBUG] Reusing cached matches from the previous query for source follow-up.")
        matches = cached_for_namespace
    else:
        log_debug("[DEBUG] Querying retriever for context...")
        matches = retrieve_context(query, namespace=namespace)
        if matches:
            _last_matches_cache[namespace] = matches

    if not matches:
        log_debug("[DEBUG] No relevant matches retrieved from Pinecone index. Returning refusal.")
        log_timing("process_medical_query TOTAL (no matches found)", time.time() - _t_pipeline_total)
        return STRICT_REFUSAL_MESSAGE

    log_debug(f"[DEBUG] Found {len(matches)} matches. Sending to generation pipeline...")
    response = generate_response(query, matches, conversation_history=trimmed_history)
    log_debug(f"[DEBUG] LLM generated raw response: '{response[:150]}...'")

    response_lower = response.strip().lower()
    is_non_answer_response = (
        response.strip() == STRICT_REFUSAL_MESSAGE
        or response_lower.startswith("i'm sorry")
        or response_lower.startswith("i am sorry")
        or response_lower.startswith("sorry")
        or response_lower.startswith("i don't have")
        or response_lower.startswith("i do not have")
        or "do not have the capability" in response_lower
        or "don't have the capability" in response_lower
    )

    if is_non_answer_response:
        log_debug("[DEBUG] Response is a non-answer/refusal. Returning without citations.")
        log_timing("process_medical_query TOTAL (non-answer response)", time.time() - _t_pipeline_total)
        return response

    # CHANGED: resolve_citations now always appends source/page info,
    # even when the model emitted no [Chunk N] tags at all (see the
    # fallback logic inside resolve_citations above).
    response = resolve_citations(response, matches)
    log_debug(f"[DEBUG] Response after resolving citations: '{response[:150]}...'")

    context_str = "\n".join([m["metadata"].get("text", "") for m in matches])
    if not output_guardrails(response, context_str):
        log_debug("[DEBUG] Response blocked by output guardrails (hallucination, ungrounded claim, etc.). Returning refusal.")
        log_timing("process_medical_query TOTAL (blocked at output guardrail)", time.time() - _t_pipeline_total)
        return STRICT_REFUSAL_MESSAGE

    # --- Generate suggested follow-up questions ---
    # CHANGED: previously this chained up to THREE separate LLM calls
    # (query-expansion -> metadata-driven -> vector-based single suggestion)
    # in a single request, right after the main answer call. On Groq's
    # rate-limited free tier this made every fallback likely to hit the
    # same limit as the one before it, so all three would silently return
    # empty and the user would see no suggestions at all. Now we make at
    # most ONE extra call (falling back to a second only if the first
    # returns literally nothing), and drop the third (vector-based) path
    # entirely since it was the least reliable and rarely reached anyway.
    _t0 = time.time()
    all_questions = generate_query_expansion_suggestions(query, matches, num_suggestions=3)
    if not all_questions:
        all_questions = generate_metadata_driven_questions(matches, num_questions=2)
    log_timing("STAGE: suggested-questions block (runs AFTER answer is ready)", time.time() - _t0)

    # Deduplicate defensively in case both lists ever get combined later.
    seen_lower = set()
    deduped = []
    for q in all_questions:
        q_key = q.strip().lower()
        if q_key not in seen_lower:
            seen_lower.add(q_key)
            deduped.append(q)
    deduped = deduped[:3]

    if deduped:
        formatted_qs = "\n".join(f"- {q}" for q in deduped)
        suggestion = f"\n\n**Suggested follow-up questions:**\n{formatted_qs}"
    else:
        suggestion = ""

    log_debug("[DEBUG] process_medical_query completed successfully.")
    log_timing("process_medical_query TOTAL", time.time() - _t_pipeline_total)
    return response + suggestion


CONVERSATION_LOG_PATH = ".conversation_history.json"


def load_conversation_history(log_path: str = CONVERSATION_LOG_PATH) -> List[Dict[str, str]]:
    if os.path.exists(log_path):
        try:
            import json
            with open(log_path, "r") as f:
                return json.load(f)
        except Exception as e:
            print(f"Could not load conversation history ({e}); starting fresh.")
            return []
    return []


def save_conversation_history(history: List[Dict[str, str]], log_path: str = CONVERSATION_LOG_PATH):
    import json
    with open(log_path, "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    print("Ingesting the medical document...")
    ingest_folder("datainjectionparsing")
    print("Ingestion complete!\n")

    print("=========================================")
    print("Medical RAG Assistant is Ready! (NeMo Guardrails enabled)")
    print("Type your question below ('quit' to exit, 'history' to view chat log, 'clear history' to reset, 'suggest questions' for metadata-driven questions)")
    print("=========================================\n")

    conversation_history: List[Dict[str, str]] = load_conversation_history()
    if conversation_history:
        print(f"(Resumed previous conversation: {len(conversation_history) // 2} earlier exchange(s) loaded)\n")

    while True:
        user_query = input("You: ")
        if user_query.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break

        if user_query.lower() == "clear history":
            conversation_history = []
            save_conversation_history(conversation_history)
            print("Conversation history cleared.\n")
            continue

        if user_query.lower() == "history":
            if not conversation_history:
                print("No conversation history yet.\n")
            else:
                print("\n" + "=" * 40)
                print("CONVERSATION HISTORY")
                print("=" * 40)
                for turn in conversation_history:
                    role = "You" if turn["role"] == "user" else "Assistant"
                    print(f"{role}: {turn['content']}\n")
                print("=" * 40 + "\n")
            continue

        if user_query.lower() == "suggest questions":
            cached = _last_matches_cache.get("", [])
            if not cached:
                print("No cached retrieval context yet - ask a question first.\n")
            else:
                qs = generate_metadata_driven_questions(cached)
                print("\nMetadata-driven suggested questions:")
                if not qs:
                    print("  (none generated)")
                for q in qs:
                    print(f"  - {q}")
                print()
            continue

        if not user_query.strip():
            continue

        print("\nThinking...")
        answer = process_medical_query(user_query, conversation_history=conversation_history)
        print(f"\nAssistant: {answer}\n")
        print("-" * 40)

        conversation_history.append({"role": "user", "content": user_query})
        conversation_history.append({"role": "assistant", "content": answer})

        if len(conversation_history) > MAX_HISTORY_TURNS * 2:
            conversation_history = conversation_history[-(MAX_HISTORY_TURNS * 2):]

        save_conversation_history(conversation_history)