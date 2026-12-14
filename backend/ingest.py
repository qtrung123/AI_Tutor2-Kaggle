import hashlib
import re
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from backend import document_storage, pdf_ocr, pdf_structure, perf_timing, vector_store, visual_cache_store
from backend.auth_store import LEGACY_USER_ID
from backend.indexed_document_store import (
    delete_indexed_document,
    is_object_referenced,
    list_indexed_documents,
    upsert_indexed_document,
)
from backend.pdf_structure import HIGH_STRUCTURE_CONFIDENCE, MIN_MEANINGFUL_SPAN

from config import (
    DATA_DIR,
    VECTORSTORE_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)


# One indexing run, document delete or figure-chunk write at a time, across all users (see
# backend/api/documents.py). A per-process lock: it relies on the single Uvicorn worker.
INDEXING_LOCK = threading.Lock()

# Chunks added after the text chunks, by backend/visual_enrichment.py. Only chat retrieval reads them.
CONTENT_TYPE_OCR = "image_text"
CONTENT_TYPE_FIGURE = "image_description"
VISUAL_CONTENT_TYPES = frozenset({CONTENT_TYPE_OCR, CONTENT_TYPE_FIGURE})
# The one-shot `python -m backend.ingest` exits right away; the API server picks up its documents.
_schedule_visuals = True


def is_visual_vector_id(vector_id: str) -> bool:
    return "_visual_" in str(vector_id)


def calculate_file_hash(file_path: Path) -> str:
    """
    Calculate a unique SHA256 hash for a file.

    This hash is used to check whether a file has already been indexed.
    If the file content changes, the hash will also change.
    """
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def load_indexed_files(owner_id: str = LEGACY_USER_ID) -> dict:
    """
    Load the owner's already-indexed documents, keyed by document id.

    Metadata (file hash, chunk count, storage path) lives in the
    indexed_documents SQLite table (backend/indexed_document_store.py); an empty
    dictionary means nothing has been indexed yet.
    """
    return {document["document_id"]: document for document in list_indexed_documents(owner_id)}


def _normalize_layout_text(documents):
    """Collapse layout-mode padding to single spaces while keeping each extracted line."""
    for doc in documents:
        lines = (re.sub(r"[ \t]+", " ", line).strip() for line in doc.page_content.splitlines())
        doc.page_content = "\n".join(line for line in lines if line)
    return documents


def _visible_length(documents) -> int:
    return sum(len(re.sub(r"\s+", "", doc.page_content or "")) for doc in documents)


def _has_reliable_structure(documents) -> bool:
    """Require a confident multi-heading hierarchy whose every major heading governs a meaningful span of
    text, so stray layout labels (e.g. numbered diagram steps) cannot pass as document structure."""
    headings = sorted(pdf_structure.detect_headings(documents), key=lambda heading: heading.document_offset)
    document_length = sum(len(doc.page_content or "") + 1 for doc in documents)
    selected, confidence = pdf_structure.select_major_headings(headings, document_length)
    if len(selected) < 2 or confidence < HIGH_STRUCTURE_CONFIDENCE:
        return False
    offsets = sorted(heading.document_offset for heading in selected) + [document_length]
    return all(end - start >= MIN_MEANINGFUL_SPAN for start, end in zip(offsets, offsets[1:]))


# Plain extraction of some PDFs loses the spaces ("Hardwareandsoftwaredesigned"). A run of this many letters
# is hardly ever one word; a page is damaged when such runs hold this share of its letters. The lecture PDFs
# measured 0.64-0.95 on damaged pages and at most 0.22 on sound ones (code identifiers).
GLUED_WORD_LETTERS = 20
GLUED_PAGE_SHARE = 0.4
MIN_GLUED_WORDS = 3
# Layout spacing: pypdf's default (1.25) still joins some words ("ofthe"); on the damaged lecture pages this
# value found all but 1 of 6,972 word gaps and added none.
LAYOUT_SCALE_WEIGHT = 1.8
MAX_SINGLE_LETTER_SHARE = 0.1   # above it, the layout text has split words into letters ("H a r d")
_LETTER_RUN = re.compile(r"[^\W\d_]+")


def _glued_words(text: str) -> tuple[float, int]:
    """(share of the letters that sit in abnormally long runs, number of those runs)."""
    runs = [len(run) for run in _LETTER_RUN.findall(text)]
    glued = [length for length in runs if length >= GLUED_WORD_LETTERS]
    return sum(glued) / max(1, sum(runs)), len(glued)


def _has_glued_words(text: str) -> bool:
    share, count = _glued_words(text)
    return share >= GLUED_PAGE_SHARE and count >= MIN_GLUED_WORDS


def _is_restored(plain: str, layout: str) -> bool:
    """Same characters in the same order, nearly all glued words gone, and no words split into letters."""
    runs = _LETTER_RUN.findall(layout)
    return ("".join(layout.split()) == "".join(plain.split())
            and _glued_words(layout)[0] <= _glued_words(plain)[0] / 4
            and sum(len(run) == 1 for run in runs) <= MAX_SINGLE_LETTER_SHARE * sum(map(len, runs)))


def _restore_lost_spaces(file_path: Path, documents) -> None:
    """Replace the text of pages that lost their spaces with their layout extraction, page by page.

    Layout text is used only when it has exactly the same characters in the same order (so reading order,
    numbers and formulas cannot change, only spaces and line breaks) and nearly all glued words are gone.
    Any other page, and any page whose layout extraction fails, keeps its plain text."""
    damaged = [doc for doc in documents if _has_glued_words(doc.page_content)]
    if not damaged:
        return
    restored = 0
    try:
        pages = PdfReader(str(file_path)).pages
        for doc in damaged:
            text = pages[doc.metadata["page"]].extract_text(
                extraction_mode="layout", layout_mode_space_vertically=False, layout_mode_scale_weight=LAYOUT_SCALE_WEIGHT)
            [layout] = _normalize_layout_text([Document(page_content=text)])
            if _is_restored(doc.page_content, layout.page_content):
                doc.page_content = layout.page_content
                restored += 1
    except Exception as error:   # an optional improvement: it must never fail an upload
        print(f"Could not restore lost spaces ({type(error).__name__}): {file_path.name}")
    perf_timing.count(spacing_restored_pages=restored)
    print(f"Plain PDF extraction lost spaces on {len(damaged)} page(s); restored {restored}: {file_path.name}")


def load_pdf_pages(file_path: Path, restore_spaces: bool = True):
    """Load PDF pages with explicit pypdf extraction modes.

    Plain extraction is used whenever it keeps heading lines. Some pypdf versions collapse a page's
    line structure, which leaves no heading candidates; layout extraction rebuilds lines from glyph
    positions, so it replaces plain only when it keeps the text and yields a confident hierarchy.
    """
    documents = clean_documents(PyPDFLoader(str(file_path), extraction_mode="plain").load())
    if restore_spaces:
        _restore_lost_spaces(file_path, documents)
    if not documents or pdf_structure.detect_headings(documents):
        return documents
    perf_timing.count(layout_attempt=1)   # a second, full parse in layout mode
    layout = clean_documents(_normalize_layout_text(PyPDFLoader(
        str(file_path), extraction_mode="layout", extraction_kwargs={"layout_mode_space_vertically": False},
    ).load()))
    if layout and _visible_length(layout) >= 0.9 * _visible_length(documents) and _has_reliable_structure(layout):
        print(f"Plain PDF extraction lost heading lines; using layout extraction: {file_path.name}")
        perf_timing.count(layout_fallback=1)
        return layout
    return documents


def load_single_file(file_path: Path, restore_spaces: bool = True):
    """Load one PDF or TXT file."""
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        print(f"Loading PDF: {file_path.name}")
        return load_pdf_pages(file_path, restore_spaces)

    if suffix == ".txt":
        print(f"Loading TXT: {file_path.name}")
        loader = TextLoader(str(file_path), encoding="utf-8")
        return loader.load()

    print(f"Skipping unsupported file: {file_path.name}")
    return []


def clean_documents(documents):
    """Remove empty pages/documents."""
    return [doc for doc in documents if doc.page_content and doc.page_content.strip()]


def split_documents(documents):
    """Split documents into chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )

    return splitter.split_documents(documents)


def get_vectorstore():
    """The chunk store: durable pgvector on PostgreSQL, local Chroma on SQLite (backend/vector_store.py)."""
    return vector_store.get_vectorstore()


def migrate_legacy_vector_ownership(vectorstore) -> int:
    """Add legacy ownership in place without changing vector IDs or chunk traceability."""
    if getattr(vectorstore, "is_durable", False):
        return 0  # pgvector rows always carry owner_id; only old local Chroma data needs this
    result = vectorstore.get(limit=100000)
    ids = result.get("ids", []) or []
    metadatas = result.get("metadatas", []) or []
    update_ids = []
    update_metadatas = []
    for vector_id, metadata in zip(ids, metadatas):
        metadata = dict(metadata or {})
        if metadata.get("owner_id"):
            continue
        metadata["owner_id"] = LEGACY_USER_ID
        metadata["document_id"] = str(metadata.get("document_id") or metadata.get("source") or "")
        update_ids.append(vector_id)
        update_metadatas.append(metadata)
    if update_ids:
        vector_store.update_chunk_metadata(vectorstore, update_ids, update_metadatas)
    return len(update_ids)


def assign_chunk_ids(chunks, ids) -> None:
    """Record each chunk's stable provenance ID in its metadata (chunk text is unchanged)."""
    for chunk, chunk_id in zip(chunks, ids):
        chunk.metadata["chunk_id"] = chunk_id


def delete_stale_source_vectors(vectorstore, owner_id: str, document_id: str, current_ids: list[str]) -> list[str]:
    """Delete source vectors not present in the completed replacement index."""
    result = vectorstore.get(where={"$and": [{"owner_id": owner_id}, {"document_id": document_id}]})
    stale_ids = sorted(set(result.get("ids", []) or []) - set(current_ids))
    if stale_ids:
        vectorstore.delete(ids=stale_ids)
    return stale_ids


def has_source_vectors(vectorstore, owner_id: str, document_id: str) -> bool:
    """Whether the local vectorstore still holds chunks for this owner's document.

    The document registry can outlive the vectors (PostgreSQL survives a Kaggle reset; the local
    Chroma directory does not), so a matching hash alone does not mean the file is still indexed."""
    result = vectorstore.get(where={"$and": [{"owner_id": owner_id}, {"document_id": document_id}]}, limit=1, include=[])
    return bool(result.get("ids"))


def load_document_chunks(file_path: Path, owner_id: str, file_hash: str, use_ocr: bool = True, restore_spaces: bool = True):
    """Load pages and split them into chunks carrying the document's ownership metadata."""
    with perf_timing.stage("parse"):
        documents = clean_documents(load_single_file(file_path, restore_spaces))
    if use_ocr and file_path.suffix.lower() == ".pdf":
        documents = pdf_ocr.recover_scanned_pages(file_path, documents, owner_id, file_hash)
    for doc in documents:
        doc.metadata["source"] = file_path.name
        doc.metadata["document_id"] = file_path.name
        doc.metadata["owner_id"] = owner_id
        doc.metadata["file_hash"] = file_hash
    with perf_timing.stage("split"):
        chunks = split_documents(documents) if documents else []
    perf_timing.count(pages=len(documents), chunks=len(chunks))
    return documents, chunks


def rebuild_document_chunks(file_path: Path, owner_id: str, file_hash: str, chunk_count: int):
    """The chunks of content that is already registered: its vectors are missing, or it was uploaded again
    under another name.

    Chunk ids are the file hash and a position, and saved quizzes refer to them, so the text must be split as
    it was when the document was first indexed: without restored spaces for documents older than that repair.
    The registered chunk count tells the two apart; when neither matches, the older text is kept."""
    original = load_document_chunks(file_path, owner_id, file_hash, restore_spaces=False)
    if len(original[1]) == chunk_count:
        return original
    restored = load_document_chunks(file_path, owner_id, file_hash)
    return restored if len(restored[1]) == chunk_count else original


def owner_vector_ids(owner_id: str, provenance_ids: list[str]) -> list[str]:
    # Chroma IDs are owner-namespaced for isolation. Provenance IDs remain
    # stable document-chunk identities and are carried in metadata.
    return [
        provenance_id if owner_id == LEGACY_USER_ID else f"{owner_id}_{provenance_id}"
        for provenance_id in provenance_ids
    ]


def _discard_unreferenced_object(owner_id: str, object_path: str | None) -> None:
    """Delete a stored original that no registered document points at (never masks the caller's error)."""
    if not object_path or is_object_referenced(owner_id, object_path):
        return
    try:
        document_storage.delete(owner_id, object_path)
    except Exception as error:  # best effort; reported without credentials
        print(f"[storage] could not delete an unreferenced object for owner {owner_id} ({type(error).__name__})")


def _store_original_for_existing(owner_id: str, file_key: str, file_path: Path, file_hash: str, info: dict) -> dict:
    """A document indexed before durable storage existed: upload its original now and record the
    reference, without re-embedding."""
    stored_path = document_storage.upload(owner_id, file_path, file_hash)
    stored = {**info, "object_path": stored_path, "object_bucket": document_storage.bucket_name()}
    upsert_indexed_document(owner_id, file_key, stored)
    return stored


@contextmanager
def _file_timing(position: int, total: int):
    """With AI_TUTOR_PERF_TIMING=1, one [ingest] line per file: stage times and counts only."""
    timer = perf_timing.stage_timer("[ingest]")
    with perf_timing.recording(timer):
        perf_timing.count(file=position, files=total)
        try:
            yield
        finally:
            if timer is not None:
                timer.emit()


def index_files(file_paths: List[Path], owner_id: str = LEGACY_USER_ID):
    """
    Incremental indexing:
    - only index new files
    - skip files that were already indexed

    With durable storage (PostgreSQL deployments) the original is uploaded to the private bucket
    before anything is recorded, and the call returns only after the original, its vectors and its
    registry row are all stored. A failure removes the object it just uploaded unless an existing
    document still references it, so no orphaned objects are left behind.
    """
    DATA_DIR.mkdir(exist_ok=True)
    VECTORSTORE_DIR.mkdir(exist_ok=True)

    indexed_files = load_indexed_files(owner_id)
    vectorstore = get_vectorstore()
    migrate_legacy_vector_ownership(vectorstore)

    total_new_files = 0
    total_chunks = 0
    skipped_files = []
    indexed_documents = []   # document ids whose content was (re)indexed and persisted by this call

    # Process each file in the given list
    for position, file_path in enumerate(file_paths, start=1):
        with _file_timing(position, len(file_paths)):
            file_path = Path(file_path)

            if not file_path.exists():
                print(f"File does not exist: {file_path}")
                perf_timing.outcome("missing")
                continue

            with perf_timing.stage("hash"):
                file_hash = calculate_file_hash(file_path)
            file_key = file_path.name
            durable = document_storage.durable_storage_enabled()
            previous = indexed_files.get(file_key)

            with perf_timing.stage("registry_lookup"):
                already_indexed = (file_key in indexed_files and indexed_files[file_key]["hash"] == file_hash
                                   and has_source_vectors(vectorstore, owner_id, file_key))
            if already_indexed:
                if durable and not indexed_files[file_key].get("object_path"):
                    with perf_timing.stage("storage"):
                        indexed_files[file_key] = _store_original_for_existing(
                            owner_id, file_key, file_path, file_hash, indexed_files[file_key])
                print(f"Skipping already indexed file: {file_path.name}")
                skipped_files.append(file_path.name)
                perf_timing.outcome("skipped")
                continue

            # Durable original first: nothing is recorded for a file that is not safely stored.
            with perf_timing.stage("storage"):
                stored_path = document_storage.upload(owner_id, file_path, file_hash) if durable else None
            try:
                # The same content registered before, also under another name: both share their chunk ids.
                same = [previous] if previous and previous["hash"] == file_hash else [
                    info for info in indexed_files.values() if info["hash"] == file_hash]
                if same:
                    documents, chunks = rebuild_document_chunks(file_path, owner_id, file_hash, int(same[0].get("chunks") or 0))
                else:
                    documents, chunks = load_document_chunks(file_path, owner_id, file_hash)

                if not documents:
                    print(f"No extractable text found in: {file_path.name}")
                    _discard_unreferenced_object(owner_id, stored_path)
                    perf_timing.outcome("empty")
                    continue

                if not chunks:
                    print(f"No chunks created for: {file_path.name}")
                    _discard_unreferenced_object(owner_id, stored_path)
                    perf_timing.outcome("empty")
                    continue

                provenance_ids = [f"{file_hash}_{i}" for i in range(len(chunks))]
                vector_ids = owner_vector_ids(owner_id, provenance_ids)

                assign_chunk_ids(chunks, provenance_ids)

                with perf_timing.stage("vectors"):  # embedding + vector write (split into embed/insert on pgvector)
                    vectorstore.add_documents(
                        documents=chunks,
                        ids=vector_ids,
                    )
                with perf_timing.stage("stale_cleanup"):
                    delete_stale_source_vectors(vectorstore, owner_id, file_key, vector_ids)

                info = {
                    "hash": file_hash,
                    "chunks": len(chunks),
                    "path": str(file_path),
                }
                is_pdf = file_path.suffix.lower() == ".pdf"
                if is_pdf:
                    info["visual_status"] = "pending"
                if stored_path:
                    info.update(object_path=stored_path, object_bucket=document_storage.bucket_name())
                indexed_files[file_key] = info
                with perf_timing.stage("metadata"):
                    upsert_indexed_document(owner_id, file_key, info)
            except BaseException:
                _discard_unreferenced_object(owner_id, stored_path)
                raise
            # Replaced content: this document no longer references its previous original.
            if previous and previous.get("object_path") and previous["object_path"] != stored_path:
                _discard_unreferenced_object(owner_id, previous["object_path"])

            if is_pdf and _schedule_visuals:
                try:
                    from backend import visual_enrichment   # it imports this module

                    visual_enrichment.schedule(owner_id, file_key)
                except Exception as error:   # the text is indexed; a restart resumes the figures
                    print(f"[visual] could not schedule figure indexing ({type(error).__name__})")

            total_new_files += 1
            total_chunks += len(chunks)
            indexed_documents.append(file_key)

            print(f"Indexed: {file_path.name} - {len(chunks)} chunks")
            perf_timing.outcome("indexed")

    return {
        "new_files": total_new_files,
        "new_chunks": total_chunks,
        "skipped_files": skipped_files,
        "indexed_documents": indexed_documents,
        "total_indexed_files": len(indexed_files),
    }


def delete_indexed_file(file_name: str, owner_id: str = LEGACY_USER_ID) -> dict:
    """
    Remove one indexed file from the app.

    This deletes three things that belong together:
    - Chroma vectors created for the file,
    - the document's row in the indexed_documents table,
    - the original uploaded file in data/ when it exists there.
    """
    indexed_files = load_indexed_files(owner_id)
    file_key = Path(file_name).name

    if file_key not in indexed_files:
        raise ValueError("Document was not found in indexed files.")

    info = indexed_files[file_key]
    file_hash = info.get("hash")
    chunk_count = int(info.get("chunks", 0))

    vectorstore = get_vectorstore()
    ids = [
        f"{file_hash}_{index}" if owner_id == LEGACY_USER_ID else f"{owner_id}_{file_hash}_{index}"
        for index in range(chunk_count)
    ] if file_hash and chunk_count else []
    # Also every vector still filed under this document (e.g. left by an interrupted re-index).
    filed = vectorstore.get(where={"$and": [{"owner_id": owner_id}, {"document_id": file_key}]}, include=[])
    ids = sorted(set(ids) | set(filed.get("ids") or []))
    if ids:
        vectorstore.delete(ids=ids)

    source_path = Path(info.get("path") or DATA_DIR / file_key)
    if not source_path.is_absolute():
        source_path = DATA_DIR / source_path.name

    data_root = (DATA_DIR if owner_id == LEGACY_USER_ID else DATA_DIR / "users" / owner_id).resolve()
    resolved_source = source_path.resolve()
    if resolved_source.exists() and resolved_source.is_file():
        if resolved_source.parent == data_root:
            resolved_source.unlink()

    delete_indexed_document(owner_id, file_key)
    if file_hash:
        try:
            visual_cache_store.delete_for_file(owner_id, file_hash)
        except Exception as error:   # best effort: the document itself is already gone
            print(f"[visual] could not clear cached results ({type(error).__name__})")
    # The registry row goes first, so a failed object delete never leaves a dangling reference.
    if info.get("object_path"):
        _discard_unreferenced_object(owner_id, info["object_path"])

    return {
        "deleted": file_key,
        "deleted_chunks": chunk_count,
        "total_indexed_files": len(indexed_files),
    }


def index_all_data_files(owner_id: str = LEGACY_USER_ID):
    """Index all supported files in data/ incrementally."""
    files = []

    for pattern in ["*.pdf", "*.txt"]:
        files.extend(DATA_DIR.glob(pattern))

    return index_files(files, owner_id)


def main():
    global _schedule_visuals
    _schedule_visuals = False
    print("Starting Incremental Indexing Pipeline...")

    if document_storage.durable_storage_enabled():
        # Durable deployments keep originals in Supabase Storage; the repository's sample files in
        # data/ are not uploaded or embedded again on every start.
        print("Durable storage enabled: skipping data/ folder indexing.")
        return
    result = index_all_data_files()

    print("Indexing completed.")
    print(f"New files indexed: {result['new_files']}")
    print(f"New chunks added: {result['new_chunks']}")
    print(f"Skipped files: {len(result['skipped_files'])}")
    print(f"Total indexed files: {result['total_indexed_files']}")


if __name__ == "__main__":
    main()
