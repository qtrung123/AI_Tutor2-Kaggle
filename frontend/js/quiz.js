// Quiz: library, Create Quiz sheet, Quiz Player (autosave, navigation, finish) and Results/Review.
// Classic script (shared global scope), loaded by index.html before app.js.

function selectedAssessmentScope() {
  return "document";
}

function currentQuizKey() {
  return quizGenerationRequestKey(selectedQuizGenerationRequest());
}

// A saved quiz counts as "saved" for the current form only if it was made with the same model and
// (for a Custom count) number of questions. A quiz whose model is unknown (saved before models were
// recorded) never matches: it is never reused for any model. AI Auto sizes every quiz from its
// material, so any count matches it.
function variantMatchesSettings(variant) {
  const modelMatches = !selectedModelId || Boolean(variant.model_id) && variant.model_id === selectedModelId;
  const count = selectedQuestionCount();
  const countMatches = count === null || !variant.requested_count || variant.requested_count === count;
  return modelMatches && countMatches;
}

// A new quiz is built from the flashcards the SELECTED model generated and the document's text:
// without them the Create Quiz sheet says "Create Flashcards first" and links to the Flashcards tab
// (nothing is generated for the learner); another model's flashcards never count. flashcard_count
// comes with the quiz statuses for the selected model; unknown counts as available and the backend
// still refuses (409) when that model has none.
function selectedDocumentHasFlashcards() {
  const count = getSelectedQuizStatus()?.flashcard_count;
  return count === undefined || count > 0;
}

function renderQuizFlashcardRequirement() {
  if (!generateQuizButton) return;
  let panel = document.getElementById("quiz-flashcards-required");
  if (!panel) {
    panel = document.createElement("div");
    panel.id = "quiz-flashcards-required";
    panel.className = "quiz-flashcards-required";
    panel.innerHTML = '<p><strong>Create Flashcards first</strong><span class="quiz-flashcards-required-detail"></span></p>';
    const go = document.createElement("button");
    go.type = "button";
    go.className = "secondary-button";
    go.id = "quiz-go-to-flashcards";
    go.textContent = "Go to Flashcards";
    go.addEventListener("click", () => {
      closeQuizCreateDialog();
      setSessionTab("flashcards");
    });
    panel.appendChild(go);
    generateQuizButton.before(panel);
  }
  // Names the selected model: its own flashcards are required, whatever other models have made.
  const model = modelLabel(selectedModelId) || "the selected model";
  panel.querySelector(".quiz-flashcards-required-detail").textContent =
    `A quiz is built from the flashcards ${model} generated for this document and its text. Generate them with ${model} in the Flashcards tab, then come back here.`;
  const ready = selectedDocumentHasFlashcards();
  panel.hidden = ready;
  if (!quizGenerationInFlight) generateQuizButton.disabled = !ready;
}

function updateDifficultyOptions() {
  if (!quizDifficultySelect) {
    return;
  }
  const savedLevels = (getSelectedQuizStatus()?.variants || [])
    .filter((variant) => !variant.practice && variant.topic_id === selectedTopicId() && variantMatchesSettings(variant))
    .map((variant) => variant.difficulty);
  Array.from(quizDifficultySelect.options).forEach((option) => {
    const label = option.value.charAt(0).toUpperCase() + option.value.slice(1);
    option.textContent = savedLevels.includes(option.value) ? `${label} (saved)` : label;
  });
  renderQuizDifficultySegments();
}

// The Create Quiz sheet's visible Difficulty control: segmented buttons that mirror the real
// (now visually hidden) #quiz-difficulty-select -- same options/labels/"(saved)" hints, same value,
// same change event, so every existing difficulty-driven behavior keeps working unchanged.
function renderQuizDifficultySegments() {
  const container = document.getElementById("quiz-difficulty-segmented");
  if (!container || !quizDifficultySelect) return;
  container.innerHTML = "";
  Array.from(quizDifficultySelect.options).forEach((option) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "quiz-segmented-option";
    button.textContent = option.textContent;
    button.setAttribute("role", "radio");
    const selected = option.value === quizDifficultySelect.value;
    button.setAttribute("aria-checked", String(selected));
    button.classList.toggle("active", selected);
    button.addEventListener("click", () => {
      if (quizDifficultySelect.value === option.value) return;
      quizDifficultySelect.value = option.value;
      renderQuizDifficultySegments();
      quizDifficultySelect.dispatchEvent(new Event("change", { bubbles: true }));
    });
    container.appendChild(button);
  });
}

// flashcard_count in each status is the selected model's: a quiz needs flashcards from its own model
// (the backend enforces the same rule), so the statuses are re-read whenever the model changes.
async function loadQuizStatuses() {
  const requestModelId = viewModelId();
  try {
    const response = await fetch(`${QUIZZES_API_URL}?${new URLSearchParams({ model_id: requestModelId })}`);
    if (!response.ok) {
      throw new Error(`Quiz status API returned ${response.status}`);
    }
    const statuses = await response.json();
    if (viewModelId() === requestModelId) quizStatuses = statuses;   // never another model's quizzes or counts
  } catch (error) {
    if (viewModelId() === requestModelId) quizStatuses = [];
  }
}

// ---- Model scope: each list holds only the selected model's quizzes ---------------------------------
// The backend already filters by model; these also drop anything loaded for a model that is no
// longer selected (a response that landed during a switch), so nothing leaks between models.

function modelQuizVariants(documentId) {
  const modelId = viewModelId();
  return (quizStatuses.find((item) => item.document_id === documentId)?.variants || [])
    .filter((variant) => variant.model_id === modelId);
}

function modelQuizHistory() {
  const modelId = viewModelId();
  return quizHistory.filter((attempt) => attempt.model_id === modelId);
}

function modelPendingQuizzes(documentId) {
  const modelId = viewModelId();
  return [...pendingQuizGenerations.values()].filter((item) => item.documentId === documentId && item.modelId === modelId);
}

// A model switch: nothing of the previous model's quizzes stays on screen. An open quiz is saved
// (its progress stays resumable from that model's Library) and the player, results and review are
// closed; the history and statuses are read again for the new model. A generation still running
// keeps going and its quiz appears when its own model is selected again. `closePlayer: false` (the
// model list arriving at startup) keeps a quiz the learner explicitly opened, e.g. from a planned session.
async function switchQuizModelView({ closePlayer = true } = {}) {
  quizHistory = [];
  quizLibraryLoadedAt = 0;
  if (closePlayer || !quizPlayerOpen) {
    quizDetailRequestSeq += 1;   // a still-loading quiz can no longer land
    if (quizPlayerOpen) {
      detachQuizAutosave();
      setQuizPlayerVisible(false);
    }
    backToQuizzes();
  }
  const documentId = quizDocumentSelect?.value || activeDocumentId || "";
  await Promise.all([loadQuizStatuses(), documentId ? loadQuizHistory(documentId, { background: true }) : null]);
  updateDifficultyOptions();
  renderQuizFlashcardRequirement();
  renderQuizHistory();
  if (document.body.dataset.sessionTab === "overview" && typeof renderSessionOverview === "function") renderSessionOverview();
}

async function loadIndexedDocuments() {
  if (!quizDocumentSelect) {
    return;
  }

  try {
    const response = await fetch(DOCUMENTS_API_URL);
    if (!response.ok) {
      throw new Error(`Documents API returned ${response.status}`);
    }

    indexedDocuments = await response.json();
    pcalRenderSheet();   // the planner's add-materials sheet may already be open
    await loadQuizStatuses();
    quizDocumentSelect.innerHTML = "";

    if (!indexedDocuments.length) {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = "No indexed documents found";
      quizDocumentSelect.appendChild(option);
      updateAssessmentSummary();
      return;
    }

    indexedDocuments.forEach((documentItem) => {
      const option = document.createElement("option");
      option.value = documentItem.id;
      const status = quizStatuses.find((item) => item.document_id === documentItem.id);
      const levels = [...new Set((status?.variants || []).filter((variant) => !variant.practice).map((variant) => variant.difficulty))];
      const quizLabel = levels.length ? `saved: ${levels.join(", ")}` : "no quiz yet";
      option.textContent = `${documentItem.title} (${documentItem.chunks} chunks, ${quizLabel})`;
      quizDocumentSelect.appendChild(option);
    });

    await loadSelectedQuiz();
  } catch (error) {
    quizDocumentSelect.innerHTML = "";
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "Could not load documents";
    quizDocumentSelect.appendChild(option);
    showToast("Could not load indexed documents");
    updateAssessmentSummary();
  }
}

async function handleQuizDocumentChange() {
  const documentId = quizDocumentSelect?.value || "";
  currentQuiz = null;
  currentAttempt = null;
  quizAttemptSummary = null;
  quizAnswers = {};
  quizExplanations = {};
  quizQuestionIndex = 0;
  quizHistory = [];
  renderAssessmentQuiz();
  renderQuizHistory();
  await Promise.all([loadSelectedQuiz(), loadQuizHistory(documentId)]);
}

function setAssessmentLoading(isLoading) {
  assessmentLoading.classList.toggle("show", isLoading);
  generateQuizButton.disabled = isLoading;
  newQuizButton.disabled = isLoading;
  resetQuizButton.disabled = isLoading;
  if (deleteQuizButton) deleteQuizButton.disabled = isLoading;
  [quizNameInput, quizDocumentSelect, quizScopeSelect, quizDifficultySelect,
    quizQuestionCountSelect].forEach((control) => {
    if (control) control.disabled = isLoading;
  });
}

// Quiz generation is one long request, and on Kaggle/Colab it passes through Cloudflare (which ends a
// proxied request after ~100 s with HTTP 524) and nginx (600 s). The backend keeps generating and saves
// the quiz after the proxy gives up, so a lost response is not a failure: these statuses, a non-JSON
// error page and a network error mean "outcome unknown", reconciled through the generation status
// (reconcileQuizGeneration) before anything is shown. A JSON error from the backend is a real failure.
const QUIZ_OUTCOME_UNKNOWN_STATUSES = new Set([408, 502, 503, 504, 520, 521, 522, 523, 524]);
const QUIZ_GENERATION_IN_PROGRESS = "quiz_generation_in_progress";
const QUIZ_GENERATION_POLL_MS = 5000;
// Longer than the backend's own budget (model preparation plus quiz_units.QUIZ_TOTAL_DEADLINE_S).
const QUIZ_GENERATION_RECONCILE_MS = 15 * 60 * 1000;

function newClientRequestId() {
  if (window.crypto?.randomUUID) return window.crypto.randomUUID();
  return `q${Date.now().toString(36)}${Math.random().toString(36).slice(2, 12)}`;
}

function quizRequestError(message, fields = {}) {
  return Object.assign(new Error(message), fields);
}

async function requestGeneratedQuiz(request) {
  // An explicit Generate/Create Quiz click always creates a new quiz artifact -- it must never be
  // silently answered with an older compatible quiz just because the settings match one.
  request = { ...request, regenerate: true };
  let response;
  try {
    response = await fetch(QUIZ_GENERATE_API_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify(request)
    });
  } catch (error) {
    throw quizRequestError(error.message || "The quiz request was interrupted.", { outcomeUnknown: true });
  }

  if (!response.ok) {
    let detail = `Quiz API returned ${response.status}`;
    let isJson = false;
    let code = "";
    try {
      const errorData = await response.json();
      isJson = true;
      code = typeof errorData.detail === "object" ? errorData.detail.code || "" : "";
      detail = typeof errorData.detail === "object"
        ? errorData.detail.message || JSON.stringify(errorData.detail)
        : errorData.detail || detail;
    } catch (error) {
      // Keep the status message if the backend does not return JSON.
    }
    const outcomeUnknown = code === QUIZ_GENERATION_IN_PROGRESS
      || QUIZ_OUTCOME_UNKNOWN_STATUSES.has(response.status) || !isJson;
    throw quizRequestError(detail, { status: response.status, outcomeUnknown });
  }

  return response.json();
}

// After a lost response: poll the backend's record of this click's generation until it completes
// (returns the same body the POST would have), fails (throws its real error) or is unknown/too long
// (throws `lostError`). The Generating… state stays on meanwhile; nothing is ever re-POSTed.
async function reconcileQuizGeneration(clientRequestId, lostError) {
  const deadline = Date.now() + QUIZ_GENERATION_RECONCILE_MS;
  const url = `${QUIZ_API_BASE_URL}/generation/${encodeURIComponent(clientRequestId)}`;
  while (Date.now() < deadline) {
    let status = null;
    try {
      const response = await fetch(url);
      if (response.ok) status = await response.json();
    } catch (error) {
      // A poll can be lost the same way; keep trying until the deadline.
    }
    if (status?.status === "completed" && status.quiz) return status.quiz;
    if (status?.status === "failed") {
      const detail = status.detail;
      throw quizRequestError(typeof detail === "object" ? detail?.message || JSON.stringify(detail) : detail || lostError.message,
        { status: status.status_code });
    }
    if (status?.status === "unknown") throw lostError;
    await new Promise((resolve) => setTimeout(resolve, QUIZ_GENERATION_POLL_MS));
  }
  throw quizRequestError(`The quiz was still generating after ${Math.round(QUIZ_GENERATION_RECONCILE_MS / 60000)} minutes. `
    + "It will appear in the Quiz Library if it finishes.", { stillGenerating: true });
}

// With quizId, the backend loads exactly that quiz artifact -- never a different (e.g. newer)
// quiz sharing the same document/topic/difficulty slot. Required now that several quizzes can
// share one slot (see backend/quiz_attempt_service.load_quiz_with_attempt).
async function requestQuizDetail(documentId, quizId) {
  const query = new URLSearchParams({ difficulty: selectedDifficulty(), topic_id: selectedTopicId() });
  if (quizId) query.set("quiz_id", quizId);
  const response = await fetch(`${QUIZ_API_BASE_URL}/${encodeURIComponent(documentId)}?${query}`);
  if (!response.ok) {
    let detail = `Quiz detail API returned ${response.status}`;
    try {
      const errorData = await response.json();
      detail = errorData.detail || detail;
    } catch (error) {
      // Keep the status message if the backend does not return JSON.
    }
    throw new Error(detail);
  }
  return response.json();
}

async function requestQuizRegeneration(documentId, request) {
  const response = await fetch(`${QUIZ_API_BASE_URL}/${encodeURIComponent(documentId)}/regenerate`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify({
      difficulty: request.difficulty,
      assessment_scope: request.assessment_scope,
      question_count: request.question_count,
      model_id: request.model_id
    })
  });
  if (!response.ok) {
    let detail = `Regenerate API returned ${response.status}`;
    try {
      const errorData = await response.json();
      detail = typeof errorData.detail === "object"
        ? errorData.detail.message || JSON.stringify(errorData.detail)
        : errorData.detail || detail;
    } catch (error) {
      // Keep the status message if the backend does not return JSON.
    }
    throw new Error(detail);
  }
  return response.json();
}

// `payload` carries quiz_id explicitly (never omitted for a live caller -- see
// backend/quiz_attempt_service.update_quiz_progress, which never falls back to "the newest quiz in this
// slot" once quiz_id is given) plus whichever of question_id/selected_answer/current_question_index
// changed.
async function requestQuizProgress(payload, quiz = currentQuiz) {
  const response = await fetch(`${QUIZ_API_BASE_URL}/${encodeURIComponent(quiz.document_id)}/progress`, {
    method: "PATCH",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify({
      difficulty: quiz.difficulty,
      topic_id: quiz.topic_id,
      quiz_id: quiz.quiz_id,
      ...payload
    })
  });

  if (!response.ok) {
    let detail = `Progress API returned ${response.status}`;
    try {
      const errorData = await response.json();
      detail = errorData.detail || detail;
    } catch (error) {
      // Keep the status message if the backend does not return JSON.
    }
    throw new Error(detail);
  }
  return response.json();
}

async function requestQuizSubmission({ allowUnanswered = false } = {}) {
  const response = await fetch(`${QUIZ_API_BASE_URL}/${encodeURIComponent(currentQuiz.document_id)}/submit`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      difficulty: currentQuiz.difficulty,
      topic_id: currentQuiz.topic_id,
      quiz_id: currentQuiz.quiz_id,
      answers: quizAnswers,
      ...(allowUnanswered ? { allow_unanswered: true } : {}),
      // The started Planner session this quiz belongs to; the server checks it before completing it.
      ...(plannerQuizSessionFor(currentQuiz.document_id) ? { planner_session_id: plannerQuizSessionFor(currentQuiz.document_id) } : {})
    })
  });
  if (!response.ok) {
    let detail = `Submit API returned ${response.status}`;
    try { detail = (await response.json()).detail || detail; } catch (error) { /* Keep HTTP status. */ }
    throw new Error(detail);
  }
  return response.json();
}

async function requestQuizProgressReset() {
  const query = new URLSearchParams({ difficulty: currentQuiz.difficulty, topic_id: currentQuiz.topic_id });
  if (currentQuiz.quiz_id) query.set("quiz_id", currentQuiz.quiz_id);
  const response = await fetch(
    `${QUIZ_API_BASE_URL}/${encodeURIComponent(currentQuiz.document_id)}/progress?${query}`,
    { method: "DELETE" }
  );
  if (!response.ok) {
    throw new Error(`Reset progress API returned ${response.status}`);
  }
  return response.json();
}

// ---- Quiz Player autosave -------------------------------------------------------------------
// Local state (quizAnswers/quizQuestionIndex) is always the source of truth for the UI -- autosave
// only mirrors it to the backend so Resume can restore it later. A failed or superseded autosave
// therefore never touches quizAnswers/quizQuestionIndex, only the subtle Saving/Saved/error status.

function setQuizPlayerSaveStatus(status) {
  const el = document.getElementById("quiz-player-save-status");
  if (!el) return;
  if (status === "saving") { el.hidden = false; el.textContent = "Saving…"; el.className = "quiz-player-save-status"; }
  else if (status === "saved") { el.hidden = false; el.textContent = "Saved"; el.className = "quiz-player-save-status is-saved"; }
  else if (status === "error") { el.hidden = false; el.textContent = "Could not save — will retry"; el.className = "quiz-player-save-status is-error"; }
  else { el.hidden = true; }
}

// Debounced (~500ms) so rapid answer changes or navigation do not fire one request per click.
// Every save sends the FULL local snapshot (all answers + position), so a later navigation save
// can never drop an answer made just before it, and only one request is in flight at a time, so
// an older snapshot can never land on the server after a newer one.
function scheduleQuizAutosave() {
  if (!currentQuiz?.quiz_id) return;
  quizAutosaveDirty = true;
  setQuizPlayerSaveStatus("saving");
  if (quizAutosaveTimer) clearTimeout(quizAutosaveTimer);
  quizAutosaveTimer = setTimeout(() => { flushQuizAutosave().catch(() => {}); }, 500);
}

// Resolves once everything changed so far is saved; rejects if the latest save failed (the local
// state is kept and a retry is scheduled). Exit and Finish await this before leaving/submitting.
async function flushQuizAutosave() {
  if (quizAutosaveTimer) { clearTimeout(quizAutosaveTimer); quizAutosaveTimer = null; }
  while (quizAutosaveInFlight) {
    try { await quizAutosaveInFlight; } catch (error) { /* retried below while still dirty */ }
  }
  if (!quizAutosaveDirty || !currentQuiz?.quiz_id) return;
  const quizId = currentQuiz.quiz_id;
  const seq = ++quizAutosaveSeq;
  quizAutosaveDirty = false;
  const request = requestQuizProgress({ answers: { ...quizAnswers }, current_question_index: quizQuestionIndex });
  quizAutosaveInFlight = request;
  let saved;
  try {
    saved = await request;
  } catch (error) {
    if (quizAutosaveInFlight === request) quizAutosaveInFlight = null;
    if (currentQuiz?.quiz_id === quizId && seq === quizAutosaveSeq) {
      quizAutosaveDirty = true;
      setQuizPlayerSaveStatus("error");
      if (quizPlayerOpen && !quizAutosaveTimer) {
        quizAutosaveTimer = setTimeout(() => { flushQuizAutosave().catch(() => {}); }, 4000);
      }
    }
    throw error;
  }
  if (quizAutosaveInFlight === request) quizAutosaveInFlight = null;
  if (currentQuiz?.quiz_id !== quizId || seq !== quizAutosaveSeq) return;   // exited/reset meanwhile
  // Local answers/position stay the source of truth -- only attempt metadata comes from the server.
  currentAttempt = saved;
  if (quizAutosaveDirty) return flushQuizAutosave();
  setQuizPlayerSaveStatus("saved");
}

// Leaving the Quiz Player without awaiting (document/session switch, or Exit after a failed save):
// captures the newest local snapshot BEFORE the player state is reset, then persists it to that
// snapshot's own quiz. It queues behind any in-flight save (so the newest snapshot lands last),
// retries a few times since the learner has already moved on, and never touches the new
// session's state. resetQuizAutosave() makes any older in-flight response stale.
function detachQuizAutosave() {
  const pending = quizAutosaveDirty || Boolean(quizAutosaveInFlight);
  const snapshot = pending && currentQuiz?.quiz_id && !currentAttempt?.completed ? {
    quiz: {
      document_id: currentQuiz.document_id, difficulty: currentQuiz.difficulty,
      topic_id: currentQuiz.topic_id, quiz_id: currentQuiz.quiz_id,
    },
    payload: { answers: { ...quizAnswers }, current_question_index: quizQuestionIndex },
  } : null;
  resetQuizAutosave();
  if (!snapshot) return Promise.resolve();
  quizDetachedSave = persistDetachedQuizSnapshot(snapshot).catch(() => {});
  return quizDetachedSave;
}

async function persistDetachedQuizSnapshot(snapshot, maxAttempts = 3) {
  for (let attempt = 1; ; attempt += 1) {
    while (quizAutosaveInFlight) {
      try { await quizAutosaveInFlight; } catch (error) { /* this snapshot supersedes it */ }
    }
    const request = requestQuizProgress(snapshot.payload, snapshot.quiz);
    quizAutosaveInFlight = request;
    try {
      await request;
      return;
    } catch (error) {
      if (attempt >= maxAttempts) throw error;
    } finally {
      if (quizAutosaveInFlight === request) quizAutosaveInFlight = null;
    }
    await new Promise((resolve) => setTimeout(resolve, 1000 * attempt));
  }
}

function resetQuizAutosave() {
  if (quizAutosaveTimer) clearTimeout(quizAutosaveTimer);
  quizAutosaveTimer = null;
  quizAutosaveDirty = false;
  quizAutosaveSeq += 1;
  setQuizPlayerSaveStatus(null);
}

// The Quiz Library is read when its document opens and re-read when the Quiz tab is shown again after
// QUIZ_LIBRARY_STALE_MS (quizzes may have been taken or made on another device). A background re-read
// keeps the current list on screen until the new one arrives (no empty flash).
const QUIZ_LIBRARY_STALE_MS = 30 * 1000;
let quizLibraryLoadedAt = 0;

function showQuizLibrary() {
  renderQuizHistory();
  const documentId = quizDocumentSelect?.value || activeDocumentId || "";
  if (!documentId || quizPlayerOpen || Date.now() - quizLibraryLoadedAt < QUIZ_LIBRARY_STALE_MS) return;
  quizLibraryLoadedAt = Date.now();
  Promise.all([loadQuizStatuses(), loadQuizHistory(documentId, { background: true })]).then(() => renderQuizHistory());
}

async function loadQuizHistory(documentId = quizDocumentSelect?.value || activeDocumentId || "", { background = false } = {}) {
  const requestDocumentId = typeof documentId === "string" ? documentId : (quizDocumentSelect?.value || activeDocumentId || "");
  if (!background) {
    quizHistory = [];
    renderQuizHistory();
  }
  if (!requestDocumentId) return;
  quizLibraryLoadedAt = Date.now();
  const requestModelId = viewModelId();
  // Another document or model was selected while this was loading: its answer is not shown.
  const stale = () => (quizDocumentSelect?.value || "") !== requestDocumentId || viewModelId() !== requestModelId;
  try {
    const query = new URLSearchParams({ document_id: requestDocumentId, model_id: requestModelId });
    const response = await fetch(`${QUIZ_HISTORY_API_URL}?${query}`);
    if (!response.ok) {
      throw new Error(`Quiz history API returned ${response.status}`);
    }
    const history = await response.json();
    if (stale()) return;
    quizHistory = history.filter((attempt) => attempt.document_id === requestDocumentId && attempt.model_id === requestModelId);
  } catch (error) {
    if (stale()) return;
    quizHistory = [];
  }
  renderQuizHistory();
}

async function requestQuizHistoryDetail(attemptId) {
  const response = await fetch(`${QUIZ_HISTORY_API_URL}/${encodeURIComponent(attemptId)}`);
  if (!response.ok) {
    throw new Error(`Quiz history detail API returned ${response.status}`);
  }
  return response.json();
}

async function requestQuizForRetake(attemptId) {
  const response = await fetch(`${QUIZ_HISTORY_API_URL}/${encodeURIComponent(attemptId)}/retake`);
  if (!response.ok) {
    let detail = `Retake API returned ${response.status}`;
    try { detail = (await response.json()).detail || detail; } catch (error) { /* Keep HTTP status. */ }
    throw new Error(detail);
  }
  return response.json();
}

// What the Quizzes screen lists for the open document: completed quizzes (attempts), plus quizzes that
// are still being generated and saved quizzes (also partial ones) not attempted yet -- a quiz must not
// look "missing" only because nobody has completed it.
function quizListState(groups) {
  const passesFilters = (difficulty) => quizHistoryDifficultyFilter === "all" || difficulty === quizHistoryDifficultyFilter;
  const activeDocument = quizDocumentSelect?.value || activeDocumentId;
  const attemptedQuizIds = new Set(groups.map((group) => group.quizId));
  const savedVariants = modelQuizVariants(activeDocument)
    .filter((variant) => variant.quiz_id && variant.topic_id === "document" && !attemptedQuizIds.has(variant.quiz_id));
  const pending = modelPendingQuizzes(activeDocument);
  const visibleGroups = groups.filter(({ latest }) => passesFilters(latest.difficulty));
  const visibleSaved = savedVariants.filter((variant) => passesFilters(variant.difficulty));
  const visiblePending = pending.filter((item) => passesFilters(item.difficulty));
  let emptyMessage = "";
  if (!groups.length && !savedVariants.length && !pending.length) emptyMessage = "No quizzes yet. Create one to get started.";
  else if (!visibleGroups.length && !visibleSaved.length && !visiblePending.length) emptyMessage = "No quizzes match these filters.";
  const hasPractice = groups.some((group) => group.attempts.some((attempt) => attempt.practice)) || savedVariants.some((variant) => variant.practice);
  return { visibleGroups, visibleSaved, visiblePending, emptyMessage, hasPractice };
}

function renderQuizHistory() {
  if (!quizHistoryList) {
    return;
  }
  quizHistoryList.innerHTML = "";
  const groups = Object.values(modelQuizHistory().reduce((byQuiz, attempt) => {
    const key = attempt.quiz_id || `legacy:${attempt.document_id}:${attempt.topic_id}:${attempt.difficulty}`;
    if (!byQuiz[key]) byQuiz[key] = { quizId: key, attempts: [] };
    byQuiz[key].attempts.push(attempt);
    return byQuiz;
  }, {})).map((group) => {
    group.attempts.sort((left, right) => new Date(right.completed_at || 0) - new Date(left.completed_at || 0));
    group.latest = group.attempts[0];
    group.best = Math.max(...group.attempts.map((attempt) => Number(attempt.percentage || 0)));
    group.average = group.attempts.reduce((sum, attempt) => sum + Number(attempt.percentage || 0), 0) / group.attempts.length;
    return group;
  }).sort((left, right) => new Date(right.latest.completed_at || 0) - new Date(left.latest.completed_at || 0));

  let filters = quizHistoryList.parentElement?.querySelector(".quiz-history-filters");
  if (!filters) {
    filters = document.createElement("div");
    filters.className = "quiz-history-filters";
    const makeFilter = (labelText, values, onChange) => {
      const label = document.createElement("label");
      label.append(document.createTextNode(labelText));
      const select = document.createElement("select");
      values.forEach(([value, text]) => select.add(new Option(text, value)));
      select.addEventListener("change", () => onChange(select.value));
      label.appendChild(select);
      return { label, select };
    };
    const difficulty = makeFilter("Difficulty", [["all", "All"], ["easy", "Easy"], ["medium", "Medium"], ["difficult", "Difficult"]], (value) => {
      quizHistoryDifficultyFilter = value;
      renderQuizHistory();
    });
    filters.append(difficulty.label);
    quizHistoryList.before(filters);
  }
  // The Difficulty filter only helps when the library holds more than one difficulty.
  const libraryDocument = quizDocumentSelect?.value || activeDocumentId;
  const libraryDifficulties = new Set([
    ...groups.map((group) => group.latest.difficulty),
    ...modelQuizVariants(libraryDocument)
      .filter((variant) => variant.quiz_id && variant.topic_id === "document").map((variant) => variant.difficulty),
    ...modelPendingQuizzes(libraryDocument).map((item) => item.difficulty),
  ].filter(Boolean));
  filters.hidden = libraryDifficulties.size < 2;
  if (filters.hidden) quizHistoryDifficultyFilter = "all";
  const filterSelects = filters.querySelectorAll("select");
  filterSelects[0].value = quizHistoryDifficultyFilter;

  const { visibleGroups, visibleSaved, visiblePending, emptyMessage } = quizListState(groups);
  if (emptyMessage) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = emptyMessage;
    quizHistoryList.appendChild(empty);
    // The true empty state (no quizzes at all, as opposed to "no filters match") also gets its
    // own Create Quiz entry point, alongside the landing header's "+ New Quiz".
    if (emptyMessage.startsWith("No quizzes yet")) {
      const create = document.createElement("button");
      create.className = "primary-button quiz-empty-create-button";
      create.type = "button";
      create.textContent = "Create Quiz";
      create.addEventListener("click", openQuizCreateDialog);
      quizHistoryList.appendChild(create);
    }
    return;
  }
  // Flashcard written practice (backend `practice` flag, planner_version flashcard_written_v1) is
  // listed under its own "Practice" section, apart from the document's normal quizzes.
  const quizzesSection = createQuizListSection("Quizzes", "quiz-list-section-quizzes");
  const practiceSection = createQuizListSection("Practice", "quiz-list-section-practice");
  const sectionListFor = (isPractice) => (isPractice ? practiceSection : quizzesSection).list;
  visiblePending.forEach((pending) => quizzesSection.list.appendChild(createPendingQuizCard(pending)));
  visibleSaved.forEach((variant) => sectionListFor(variant.practice).appendChild(createSavedQuizCard(variant)));

  visibleGroups.forEach((group) => {
    const attempt = group.latest;
    const isPractice = group.attempts.some((pastAttempt) => pastAttempt.practice);
    const titleText = (attempt.title || "").trim() || (isPractice ? "Untitled Practice" : "Untitled Quiz");
    const card = document.createElement("article");
    card.className = "quiz-history-card";
    const info = document.createElement("div");
    const title = document.createElement("strong");
    title.textContent = titleText;
    const meta = document.createElement("small");
    meta.className = "quiz-history-meta";
    // Practice has no real difficulty (the backend stores a fixed placeholder), so it is not shown.
    meta.textContent = isPractice ? "Flashcard practice" : `Entire Document · ${attempt.difficulty}`;
    const date = document.createElement("small");
    date.textContent = attempt.completed_at ? `Latest activity ${new Date(attempt.completed_at).toLocaleString("en-US", { month: "short", day: "numeric", year: "numeric", hour: "2-digit", minute: "2-digit", hourCycle: "h23" })}` : "Activity time unavailable";
    const status = document.createElement("span");
    status.className = "quiz-history-scope";
    status.textContent = "Completed";
    const scope = document.createElement("small");
    scope.textContent = `${attempt.total} questions · ${group.attempts.length} attempt${group.attempts.length === 1 ? "" : "s"}`;
    info.append(title, meta, status, scope, date);

    const score = document.createElement("div");
    score.className = "quiz-history-score";
    score.innerHTML = `<span>Latest <strong>${Math.round(attempt.percentage)}%</strong></span><span>Best ${Math.round(group.best)}%</span><span>Average ${Math.round(group.average)}%</span>`;
    const actions = document.createElement("div");
    actions.className = "quiz-history-actions";
    const retake = document.createElement("button");
    retake.className = "text-button";
    retake.type = "button";
    retake.textContent = isPractice ? "Retake Practice" : "Retake Quiz";
    retake.addEventListener("click", () => startHistoryQuizRetake(attempt));
    const review = document.createElement("button");
    review.className = "text-button";
    review.type = "button";
    review.textContent = "Review Answers";
    review.addEventListener("click", () => openQuizResults(attempt));
    const regenerate = document.createElement("button");
    regenerate.className = "text-button";
    regenerate.type = "button";
    regenerate.textContent = "Regenerate Quiz";
    regenerate.addEventListener("click", () => regenerateHistoryQuiz(attempt));
    // Practice is never regenerated here: "Regenerate Quiz" would generate a normal quiz instead.
    if (!isPractice) actions.append(retake, review, regenerate);
    else actions.append(retake, review);
    if (attempt.quiz_id) actions.appendChild(createQuizCardMenu(attempt.quiz_id, titleText, isPractice));
    const history = document.createElement("details");
    history.className = "quiz-attempt-history";
    const historySummary = document.createElement("summary");
    historySummary.textContent = `Attempt history (${group.attempts.length})`;
    history.appendChild(historySummary);
    group.attempts.forEach((pastAttempt) => {
      const row = document.createElement("button");
      row.className = "quiz-attempt-history-row";
      row.type = "button";
      const activity = pastAttempt.completed_at ? new Date(pastAttempt.completed_at).toLocaleString("en-US", { month: "short", day: "numeric", year: "numeric", hour: "2-digit", minute: "2-digit", hourCycle: "h23" }) : "time unavailable";
      row.textContent = `Attempt ${pastAttempt.attempt_number} · ${Math.round(pastAttempt.percentage)}% · ${activity}`;
      row.addEventListener("click", () => openQuizResults(pastAttempt));
      history.appendChild(row);
    });
    card.append(info, score, actions, history);
    sectionListFor(isPractice).appendChild(card);
  });
  // An empty section is hidden. Practice quizzes made earlier (Flashcards -> Practice as Quiz, the
  // Planner's written quizzes) stay listed; new quizzes are only created with Create Quiz.
  const shown = [quizzesSection, practiceSection].filter(({ list }) => list.children.length);
  shown.forEach(({ section }) => quizHistoryList.appendChild(section));
  // A lone "Quizzes" group under the Quiz Library heading needs no heading of its own.
  if (shown.length === 1 && shown[0] === quizzesSection) quizzesSection.section.querySelector(".quiz-list-section-heading").hidden = true;
}

function createQuizListSection(headingText, className) {
  const section = document.createElement("section");
  section.className = `quiz-list-section ${className}`;
  const heading = document.createElement("h3");
  heading.className = "quiz-list-section-heading";
  heading.textContent = headingText;
  const list = document.createElement("div");
  list.className = "quiz-list-section-cards";
  section.append(heading, list);
  return { section, list };
}

function createQuizStatusCard(className, titleText, metaText, statusText, detailText) {
  const card = document.createElement("article");
  card.className = `quiz-history-card ${className}`;
  const info = document.createElement("div");
  const title = document.createElement("strong");
  title.textContent = titleText;
  const meta = document.createElement("small");
  meta.className = "quiz-history-meta";
  meta.textContent = metaText;
  const status = document.createElement("span");
  status.className = "quiz-history-scope";
  status.textContent = statusText;
  const detail = document.createElement("small");
  detail.textContent = detailText;
  info.append(title, meta, status, detail);
  card.appendChild(info);
  return { card, info };
}

function createPendingQuizCard(pending) {
  return createQuizStatusCard(
    "quiz-pending-card", pending.name || "Untitled Quiz", `Entire Document · ${pending.difficulty}`,
    pending.count ? `Generating ${pending.count} questions…` : "Generating quiz (AI Auto)…", `Using ${modelLabel(pending.modelId)} · this quiz appears here as soon as it is ready`,
  ).card;
}

// "..." menu: Delete only, for now -- Rename has no backend support yet (see backend/main.py,
// there is no quiz-title PATCH endpoint), so it is intentionally left out rather than half-built.
function createQuizCardMenu(quizId, titleText, isPractice = false) {
  const menu = document.createElement("details");
  menu.className = "quiz-card-menu";
  const summary = document.createElement("summary");
  summary.setAttribute("aria-label", `More actions for ${titleText}`);
  summary.textContent = "⋯";
  const list = document.createElement("div");
  list.className = "quiz-card-menu-list";
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "text-button danger-button";
  remove.textContent = "Delete";
  remove.addEventListener("click", async (event) => {
    event.preventDefault();
    if (deletingQuizzes.has(quizId)) return;
    if (!(await confirmAction({ title: `Delete "${titleText}"?`, message: "Its questions, attempts, and answers cannot be recovered.",
      confirmLabel: isPractice ? "Delete practice" : "Delete quiz" }))) return;
    if (deletingQuizzes.has(quizId)) return;
    deletingQuizzes.add(quizId);
    remove.disabled = true;
    try {
      await fetchJson(`${QUIZZES_API_URL}/${encodeURIComponent(quizId)}`, { method: "DELETE" });
      if (currentQuiz?.quiz_id === quizId) { currentQuiz = null; currentAttempt = null; renderAssessmentQuiz(); }
      showToast(isPractice ? "Practice deleted" : "Quiz deleted");
      await Promise.allSettled([loadQuizStatuses(), loadQuizHistory(), loadDashboard()]);   // a refresh failure is not a delete failure
    } catch (error) { showToast(error.message || "Could not delete quiz"); }
    finally { deletingQuizzes.delete(quizId); remove.disabled = false; }
  });
  list.appendChild(remove);
  menu.append(summary, list);
  return menu;
}

function formatQuizCardTimestamp(iso) {
  if (!iso) return "";
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? "" : date.toLocaleString("en-US", { month: "short", day: "numeric", year: "numeric", hour: "2-digit", minute: "2-digit", hourCycle: "h23" });
}

// The Quiz Library card for a quiz with no completed attempt yet -- Not Started or In Progress.
// (A quiz with a completed attempt is represented by its history group instead; see
// quizListState's attemptedQuizIds exclusion.)
function createSavedQuizCard(variant) {
  const partial = variant.status === "partial";
  const counts = partial ? `${variant.question_count}/${variant.requested_count} questions (partial)` : `${variant.question_count} questions`;
  const model = variant.model_name ? modelLabel(variant.model_id, variant.model_name) : "";
  const inProgress = variant.progress_status === "in_progress";
  const statusLabel = inProgress ? "In Progress" : "Not Started";
  const progressText = inProgress ? `${variant.answered || 0} / ${variant.total || variant.question_count} answered` : "";
  const updated = formatQuizCardTimestamp(variant.updated_at || variant.created_at);
  const detailParts = [counts, progressText, model ? `Generated by ${model}` : (variant.practice ? "From your flashcards" : "Saved quiz"), updated].filter(Boolean);
  const titleText = (variant.title || "").trim() || (variant.practice ? "Untitled Practice" : "Untitled Quiz");
  const { card } = createQuizStatusCard(
    "quiz-saved-card", titleText, variant.practice ? "Flashcard practice" : `Entire Document · ${variant.difficulty}`,
    statusLabel, detailParts.join(" · "),
  );
  const actions = document.createElement("div");
  actions.className = "quiz-history-actions";
  const start = document.createElement("button");
  start.className = "text-button";
  start.type = "button";
  start.textContent = inProgress ? "Resume" : "Start";
  start.addEventListener("click", async () => {
    try { await openQuizPlayer({ document_id: activeDocumentId, topic_id: variant.topic_id, difficulty: variant.difficulty, quiz_id: variant.quiz_id }); }
    catch (error) { showToast(error.message || "Could not open this quiz"); }
  });
  actions.appendChild(start);
  if (variant.quiz_id) actions.appendChild(createQuizCardMenu(variant.quiz_id, titleText, Boolean(variant.practice)));
  card.appendChild(actions);
  return card;
}

function registerPendingQuiz(request, fallbackName = "") {
  const id = ++pendingQuizSequence;
  pendingQuizGenerations.set(id, {
    documentId: request.document_id, name: request.quiz_name || fallbackName, difficulty: request.difficulty,
    count: request.question_count, modelId: request.model_id,
  });
  renderQuizHistory();
  return id;
}

// The request is over (saved, failed or superseded): drop the "generating" card and re-read what
// the backend has saved, whether or not the user is still looking at that quiz.
async function finishPendingQuiz(id) {
  pendingQuizGenerations.delete(id);
  renderQuizHistory();
  await loadQuizStatuses();
  updateDifficultyOptions();
  renderQuizHistory();
}

async function showQuizHistoryDetail(attemptId) {
  quizHistoryDetail.hidden = false;
  quizHistoryDetail.textContent = "Loading attempt...";
  try {
    const attempt = await requestQuizHistoryDetail(attemptId);
    quizQuestionIndex = 0;
    const questions = (attempt.question_results || []).map((result) => ({
      id: result.question_id,
      question: result.question || `Question ${result.question_id}`,
      options: result.options || [],
      question_type: result.question_type,   // matching / blanks / written answers render by their type
      explanation: result.explanation || "",
    }));
    renderCompletedQuizReview(quizHistoryDetail, attempt, questions, {
      back: backToQuizzes,
      retake: () => startHistoryQuizRetake(attempt),
      regenerate: () => regenerateHistoryQuiz(attempt),
    });
    return;
    quizHistoryDetail.innerHTML = "";
    const heading = document.createElement("div");
    heading.className = "quiz-history-detail-heading";
    const title = document.createElement("h3");
    title.textContent = `${attempt.document_id} · ${attempt.difficulty} · ${attempt.score}/${attempt.total}`;
    const actions = document.createElement("div");
    actions.className = "quiz-history-detail-actions";
    const retake = document.createElement("button");
    retake.className = "primary-button";
    retake.type = "button";
    retake.textContent = "Retake Quiz";
    retake.addEventListener("click", () => startHistoryQuizRetake(attempt));
    const close = document.createElement("button");
    close.className = "text-button";
    close.type = "button";
    close.textContent = "← Back to Quizzes";
    close.addEventListener("click", backToQuizzes);
    actions.append(retake, close);
    heading.append(title, actions);
    quizHistoryDetail.appendChild(heading);

    (attempt.question_results || []).forEach((result, index) => {
      const item = document.createElement("article");
      item.className = `quiz-history-question ${result.is_correct ? "correct" : "incorrect"}`;
      const question = document.createElement("strong");
      const multiBlank = isMultiBlankQuestionType(result.question_type);
      const questionText = result.question || `Question ${result.question_id}`;
      question.textContent = `${index + 1}. ${multiBlank ? numberedBlankText(questionText) : questionText}`;
      const options = document.createElement("div");
      options.className = "review-answer-list";
      if (isWrittenQuestionType(result.question_type)) {
        options.append(...fillBlankReviewRows(result.selected_answer || "", result.correct_answers || [result.correct_answer], result.is_correct, "review-answer-option"));
      }
      if (multiBlank) options.append(...multiBlankAnswerRows(result));
      (isWrittenQuestionType(result.question_type) || multiBlank ? [] : result.options || []).forEach((option) => {
        const letter = option.trim().charAt(0).toUpperCase();
        const row = document.createElement("div");
        row.className = "review-answer-option";
        const correctAnswers = result.correct_answers || [result.correct_answer];
        const selectedAnswers = result.selected_answers || [result.selected_answer];
        if (correctAnswers.includes(letter)) row.classList.add("correct");
        if (selectedAnswers.includes(letter)) row.classList.add("selected");
        if (selectedAnswers.includes(letter) && !correctAnswers.includes(letter)) row.classList.add("incorrect");
        row.textContent = option;
        options.appendChild(row);
      });
      // Collapsed by default; each question's explanation opens on its own.
      const explanation = document.createElement("details");
      explanation.className = "review-explanation";
      const explanationSummary = document.createElement("summary");
      explanationSummary.textContent = "Explanation";
      const explanationText = document.createElement("p");
      explanationText.textContent = result.explanation || "Explanation unavailable.";
      explanation.append(explanationSummary, explanationText);
      item.append(question, options, explanation);
      quizHistoryDetail.appendChild(item);
    });
  } catch (error) {
    quizHistoryDetail.textContent = error.message || "Could not load this attempt.";
  }
}

async function loadSelectedQuiz(quizId) {
  if (typeof quizId !== "string") quizId = "";   // also bound directly as a change handler (an Event)
  const documentId = quizDocumentSelect?.value;
  const requestedQuizKey = currentQuizKey();
  const requestSeq = ++quizDetailRequestSeq;
  updateDifficultyOptions();
  currentQuiz = null;
  currentAttempt = null;
  quizAttemptSummary = null;
  quizAnswers = {};
  quizExplanations = {};
  quizQuestionIndex = 0;
  renderAssessmentQuiz();
  // Outside the focused player the Quiz tab stays the Library: a quiz is only loaded for an
  // explicit quiz_id (Start/Resume), never "the document's default quiz" into the old stacked
  // inline view.
  if (!documentId || (!quizId && !quizPlayerOpen)) {
    return;
  }

  try {
    const detail = await requestQuizDetail(documentId, quizId);
    const stale = quizId ? requestSeq !== quizDetailRequestSeq : requestedQuizKey !== currentQuizKey();
    if (stale) {
      return;
    }
    currentQuiz = detail.quiz || null;
    currentAttempt = detail.latest_attempt || null;
    quizAttemptSummary = detail.attempt_summary || null;
    quizExplanations = {};
    // The Quiz Player resumes an in-progress attempt exactly where it was left: its saved answers
    // and saved current_question_index. The older inline view keeps its completed-only restore.
    const resumeInProgress = quizPlayerOpen && currentAttempt && !currentAttempt.completed;
    quizAnswers = (currentAttempt?.completed || resumeInProgress) && currentAttempt.answers ? { ...currentAttempt.answers } : {};
    if (resumeInProgress) {
      const lastIndex = Math.max((currentQuiz?.questions?.length || 1) - 1, 0);
      quizQuestionIndex = Math.max(0, Math.min(Number(currentAttempt.current_question_index) || 0, lastIndex));
    } else {
      const firstUnansweredIndex = currentQuiz?.questions?.findIndex(
        (question) => !quizAnswers[String(question.id)]
      );
      quizQuestionIndex = firstUnansweredIndex >= 0 ? firstUnansweredIndex : 0;
    }
    renderAssessmentQuiz();
  } catch (error) {
    currentQuiz = null;
    currentAttempt = null;
    quizAttemptSummary = null;
    quizAnswers = {};
    quizExplanations = {};
    quizQuestionIndex = 0;
    renderAssessmentQuiz();
  }
}

async function handleQuizDifficultyChange() {
  currentQuiz = null;
  currentAttempt = null;
  quizAttemptSummary = null;
  quizAnswers = {};
  quizExplanations = {};
  quizQuestionIndex = 0;
  renderAssessmentQuiz();
  await loadSelectedQuiz();
}

// An explicit Generate/Create Quiz submission always produces a brand-new quiz artifact (its own
// quiz_id) -- it must never silently hand back whatever happens to already be loaded in
// currentQuiz (that was the old behavior; see requestGeneratedQuiz's regenerate:true and
// backend/quiz_service.py's explicit_new_quiz handling).
// Two distinct entry points share this one button/handler:
//  - The Create Quiz sheet (currentQuiz empty -- the only way to reach the sheet at all, since the
//    "+ New Quiz" header button and the Library's empty-state button are both hidden/absent
//    whenever a quiz is loaded): fills the form, clicks Generate, always gets a brand-new quiz
//    artifact (its own quiz_id, see requestGeneratedQuiz's regenerate:true) -- it is never auto-
//    loaded into the player; the sheet closes, the Library refreshes, and the user opens it later
//    with Start/Resume from its card.
//  - The inline form next to an already-loaded quiz (Start/Resume from the Library put it there):
//    a player-adjacent affordance, unchanged from before -- clicking it just re-shows what is
//    already loaded rather than generating anything.
async function generateAssessmentQuiz() {
  if (quizGenerationInFlight) return;   // no duplicate submissions
  if (!quizDocumentSelect.value) {
    showToast("Choose an indexed document first");
    return;
  }
  if (currentQuiz?.questions?.length) {
    renderAssessmentQuiz();
    showToast(quizSettingsMismatch(currentQuiz) || (currentAttempt?.completed ? "Reviewing saved quiz" : "Quiz ready"));
    return;
  }

  if (!selectedDocumentHasFlashcards()) {
    renderQuizFlashcardRequirement();
    showToast("Create Flashcards first");
    return;
  }
  const generationRequest = selectedQuizGenerationRequest();
  if (!generationRequest.quiz_name) {
    showToast("Enter a quiz name");
    quizNameInput?.focus();
    return;
  }
  hideQuizSheetError();
  setQuizSheetGenerating(true);   // set synchronously, before any await, so a rapid double-click is blocked

  // Model preparation happens BEFORE generation timing starts: a lazily-pulled model is fetched
  // here, not inside the "Generating…" state below (see model_prepare_ms).
  try { await ensureSelectedModelReadyWithStatus(); }
  catch (error) {
    showToast(error.message || "Model could not be prepared.");
    setQuizSheetGenerating(false);
    return;
  }

  // One id per click; a Retry of a click whose outcome is still unresolved (the backend may still be
  // generating it) reuses that id, so the backend answers with its result instead of a second quiz.
  const requestKey = JSON.stringify(generationRequest);
  const clientRequestId = unresolvedQuizGeneration?.requestKey === requestKey
    ? unresolvedQuizGeneration.clientRequestId : newClientRequestId();
  unresolvedQuizGeneration = null;
  const pendingId = registerPendingQuiz(generationRequest);
  setAssessmentLoading(true);

  try {
    let generatedQuiz;
    try {
      generatedQuiz = await requestGeneratedQuiz({ ...generationRequest, client_request_id: clientRequestId });
    } catch (error) {
      if (!error.outcomeUnknown) throw error;
      // The response was lost (proxy timeout, network) or the quiz is still being generated: keep the
      // Generating… state and ask the backend for this click's outcome before showing anything.
      unresolvedQuizGeneration = { requestKey, clientRequestId };
      generatedQuiz = await reconcileQuizGeneration(clientRequestId, error);
    }
    unresolvedQuizGeneration = null;
    if (quizNameInput) quizNameInput.value = "";
    closeQuizCreateDialog({ force: true });
    // A partial result (fewer distinct grounded questions than requested) is still a success -- the
    // quiz never repeats a concept or invents material to reach the count.
    const actual = generatedQuiz.actual_count ?? generatedQuiz.question_count;
    // The model was switched meanwhile: the quiz is listed under its own model, not the one on screen.
    const otherModel = generationRequest.model_id !== viewModelId() ? ` for ${modelLabel(generationRequest.model_id)}` : "";
    showToast(generatedQuiz.status === "partial"
      ? (generatedQuiz.assessment_plan?.shortfall_message || `Quiz created${otherModel} with ${actual} questions. Grounded quality was prioritized.`)
      : `Quiz created${otherModel} with ${actual} questions`);
  } catch (error) {
    // Only a reconciliation that ran out of time leaves the outcome open (the quiz may still finish).
    if (!error.stillGenerating) unresolvedQuizGeneration = null;
    showQuizSheetError(error.message || "Assessment Agent could not generate a quiz.");
  } finally {
    setQuizSheetGenerating(false);
    setAssessmentLoading(false);
    finishPendingQuiz(pendingId);
  }
}

async function regenerateAssessmentQuiz(options = {}) {
  const inLibrary = Boolean(options?.inLibrary);   // also bound directly as a click handler (an Event)
  if (!quizDocumentSelect.value) {
    showToast("Choose an indexed document first");
    return;
  }
  try { await ensureSelectedModelReadyWithStatus(); }
  catch (error) { showToast(error.message || "Model could not be prepared."); return; }

  const generationRequest = selectedQuizGenerationRequest();
  const requestedQuizKey = quizGenerationRequestKey(generationRequest);
  const pendingId = registerPendingQuiz(generationRequest, inLibrary ? options.fallbackName || "" : currentQuiz?.title || "");
  if (inLibrary) {
    try {
      await requestQuizRegeneration(generationRequest.document_id, generationRequest);
      showToast("Quiz regenerated");
    } catch (error) {
      showToast(error.message || "Regenerate failed");
    } finally {
      await finishPendingQuiz(pendingId);
    }
    return;
  }
  setAssessmentLoading(true);
  quizList.innerHTML = "";
  assessmentTitle.textContent = "Regenerating assessment";

  try {
    const regeneratedQuiz = await requestQuizRegeneration(generationRequest.document_id, generationRequest);
    if (requestedQuizKey !== currentQuizKey()) return;
    currentQuiz = regeneratedQuiz;
    currentAttempt = null;
    quizAttemptSummary = null;
    quizAnswers = {};
    quizExplanations = {};
    quizQuestionIndex = 0;
    await loadQuizStatuses();
    updateDifficultyOptions();
    renderAssessmentQuiz();
    showToast("Quiz regenerated");
  } catch (error) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = error.message || "Assessment Agent could not regenerate a quiz.";
    quizList.innerHTML = "";
    quizList.appendChild(empty);
    showToast("Regenerate failed");
  } finally {
    setAssessmentLoading(false);
    updateAssessmentSummary();
    finishPendingQuiz(pendingId);
  }
}

// Quizzes whose delete request is in flight (card menu or open quiz): one request per quiz.
const deletingQuizzes = new Set();

async function deleteAssessmentQuiz() {
  const quizId = currentQuiz?.quiz_id;
  if (!quizId || deletingQuizzes.has(quizId)) return;
  const itemName = isPracticeQuiz(currentQuiz) ? "Practice" : "Quiz";
  if (!(await confirmAction({ title: `Delete this ${itemName.toLowerCase()}?`, message: "Its questions, attempts, and answers cannot be recovered.",
    confirmLabel: `Delete ${itemName.toLowerCase()}` }))) return;
  if (deletingQuizzes.has(quizId)) return;
  deletingQuizzes.add(quizId);
  try {
    await fetchJson(`${QUIZZES_API_URL}/${encodeURIComponent(quizId)}`, { method: "DELETE" });
    backToQuizzes();
    showToast(`${itemName} deleted`);
    await Promise.allSettled([loadQuizStatuses(), loadDashboard()]);   // a refresh failure is not a delete failure
  } catch (error) {
    showToast(error.message || "Could not delete quiz");
  } finally {
    deletingQuizzes.delete(quizId);
  }
}

// Opens the exact quiz artifact the user picked (Start/Resume/Regenerate-from-history) -- when
// attempt.quiz_id is given, that quiz_id is what gets loaded, never "whatever quiz is newest in
// this document/topic/difficulty slot" (several quizzes can share a slot).
async function selectHistoryQuizVariant(attempt) {
  quizDocumentSelect.value = attempt.document_id;
  quizDifficultySelect.value = attempt.difficulty || "easy";
  quizScopeSelect.value = "document";
  await loadSelectedQuiz(attempt.quiz_id);
  if (!currentQuiz?.questions?.length || (attempt.quiz_id && currentQuiz.quiz_id !== attempt.quiz_id)) {
    throw new Error("The saved quiz is no longer available. Regenerate it to create new questions.");
  }
}

// Retake opens the same saved questions in the focused Quiz Player, fresh from question 1.
async function startHistoryQuizRetake(attempt) {
  resetQuizAutosave();
  setQuizPlayerVisible(true);
  currentQuiz = null;
  currentAttempt = null;
  quizAnswers = {};
  quizExplanations = {};
  quizQuestionIndex = 0;
  renderAssessmentQuiz();
  try {
    const detail = await requestQuizForRetake(attempt.attempt_id);
    if (!quizPlayerOpen) return;
    if (!detail?.quiz?.questions?.length) throw new Error("The saved quiz is no longer available. Regenerate it to create new questions.");
    currentQuiz = detail.quiz;
    quizAttemptSummary = detail.attempt_summary || null;
    quizHistoryDetail.hidden = true;
    renderAssessmentQuiz();
    showToast("Retake started with the same saved questions");
  } catch (error) {
    closeQuizPlayerToLibrary();
    showToast(error.message || "Could not start this retake");
  }
}

// Regenerate from the Library never loads the old quiz into an inline view: the Library shows a
// "generating" card, then the new quiz's own card to Start from.
async function regenerateHistoryQuiz(attempt) {
  quizDocumentSelect.value = attempt.document_id;
  quizDifficultySelect.value = attempt.difficulty || "easy";
  quizScopeSelect.value = "document";
  quizHistoryDetail.hidden = true;
  await regenerateAssessmentQuiz({ inLibrary: true, fallbackName: (attempt.title || "").trim() });
}

function moveQuizQuestion(direction) {
  if (!currentQuiz?.questions?.length) {
    return;
  }
  const nextIndex = quizQuestionIndex + direction;
  if (nextIndex >= currentQuiz.questions.length) {
    showToast(currentAttempt?.completed
      ? `Quiz completed: ${currentAttempt.score}/${currentAttempt.total}`
      : "Answer every question to finish the quiz");
    return;
  }
  quizQuestionIndex = Math.max(0, nextIndex);
  renderAssessmentQuiz();
}

function createAssessmentReviewCard(question, result, index, total) {
  // A saved result knows its question type even when the question object was rebuilt without it.
  if (!question.question_type && result.question_type) question = { ...question, question_type: result.question_type };
  const card = document.createElement("article");
  card.className = `quiz-question-card quiz-review-card ${result.is_correct ? "correct" : "incorrect"}`;
  const heading = document.createElement("div");
  heading.className = "quiz-question-heading";
  const number = document.createElement("span");
  number.textContent = `Question ${index + 1}/${total}`;
  heading.appendChild(number);
  const questionText = document.createElement("h3");
  questionText.textContent = isMultiBlankQuestion(question) ? numberedBlankText(question.question)
    : (isMatchingQuestion(question) ? matchingParts(question).instruction : question.question);
  const options = document.createElement("div");
  options.className = "review-answer-list";
  if (isWrittenQuestion(question)) {
    options.append(...fillBlankReviewRows(result.selected_answer || "", result.correct_answers || [result.correct_answer], result.is_correct, "review-answer-option"));
  }
  if (isMultiBlankQuestion(question)) options.append(...multiBlankAnswerRows(result, question.blanks));
  if (isMatchingQuestion(question)) options.append(...matchingReviewRows(matchingReviewItem(question, result)));
  (isWrittenQuestion(question) || isMultiBlankQuestion(question) || isMatchingQuestion(question) ? [] : question.options).forEach((option) => {
    const letter = option.trim().charAt(0).toUpperCase();
    const row = document.createElement("div");
    row.className = "review-answer-option";
    const correctAnswers = result.correct_answers || [result.correct_answer];
    const selectedAnswers = result.selected_answers || [result.selected_answer];
    if (correctAnswers.includes(letter)) row.classList.add("correct");
    if (selectedAnswers.includes(letter)) row.classList.add("selected");
    if (selectedAnswers.includes(letter) && !correctAnswers.includes(letter)) row.classList.add("incorrect");
    row.textContent = option;
    options.appendChild(row);
  });
  card.append(heading, questionText, options);
  return card;
}

function reviewedAnswerText(question, answerLetter) {
  if (!answerLetter) return "no answer";
  const indexedOption = question.options[answerLetter.toUpperCase().charCodeAt(0) - 65];
  return question.options.find((option) => option.trim().charAt(0).toUpperCase() === answerLetter) || indexedOption || answerLetter;
}

function reviewedAnswersText(question, answerLetters) {
  const values = Array.isArray(answerLetters) ? answerLetters : [answerLetters];
  return values.filter(Boolean).map((letter) => reviewedAnswerText(question, letter)).join(", ") || "no answer";
}

async function explainReviewedQuestion(question, result, button) {
  if (quizExplanationPending || chatForm.classList.contains("is-sending")) return;
  quizExplanationPending = true;
  button.disabled = true;
  button.textContent = "Explaining...";
  tutorLayout.hidden = false;
  tutorLayout.classList.add("quiz-explanation-open");
  revealTutor({ focus: false });
  document.getElementById("session-tutor-toggle")?.setAttribute("aria-expanded", "true");
  if (window.matchMedia("(max-width: 1050px)").matches) {
    tutorLayout.scrollIntoView({ behavior: "smooth", block: "start" });
  }
  const correctAnswer = reviewedAnswersText(question, result.correct_answers || result.correct_answer);
  const selectedValues = result.selected_answers || result.selected_answer;
  const selectedContext = selectedValues ? ` I answered ${reviewedAnswersText(question, selectedValues)}.` : "";
  const message = `Explain why the correct answer is ${correctAnswer} for this question: ${question.question}.${selectedContext} Give a concise explanation grounded in the current document.`;
  try {
    await sendTutorMessage(message);
  } finally {
    quizExplanationPending = false;
    if (button.isConnected) {
      button.disabled = false;
      button.textContent = "Explain Answer";
    }
  }
}

function renderCompletedQuizReview(container, attempt, questions, callbacks) {
  const results = attempt.question_results || [];
  const total = questions.length;
  quizQuestionIndex = Math.max(0, Math.min(quizQuestionIndex, total - 1));
  const correctCount = results.filter((result) => result.is_correct).length;
  const score = Number.isFinite(Number(attempt.score)) ? Number(attempt.score) : correctCount;
  const percentage = Number.isFinite(Number(attempt.percentage))
    ? Math.round(Number(attempt.percentage))
    : Math.round((score / Math.max(total, 1)) * 100);

  container.innerHTML = "";
  const summary = document.createElement("section");
  summary.className = "quiz-review-summary";
  const metrics = document.createElement("div");
  metrics.className = "quiz-review-summary-metrics";
  metrics.innerHTML = `<strong>${score}/${total}</strong><span>${percentage}%</span><span>${correctCount} correct</span><span>${total - correctCount} incorrect</span>`;
  const actions = document.createElement("div");
  actions.className = "quiz-review-summary-actions";
  // Practice is never regenerated from here: "Regenerate Quiz" would generate a normal quiz instead.
  [
    ["← Back to Quizzes", "text-button", callbacks.back],
    [callbacks.practice ? "Retake Practice" : "Retake Quiz", "primary-button", callbacks.retake],
    ...(callbacks.practice ? [] : [["Regenerate Quiz", "text-button", callbacks.regenerate]]),
    [callbacks.practice ? "Delete Practice" : "Delete Quiz", "text-button danger-button", callbacks.remove],
  ].forEach(([label, className, handler]) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = className;
    button.textContent = label;
    button.addEventListener("click", handler);
    actions.appendChild(button);
  });
  summary.append(metrics, actions);

  const navigator = document.createElement("nav");
  navigator.className = "quiz-review-navigator";
  navigator.setAttribute("aria-label", "Reviewed questions");
  questions.forEach((question, index) => {
    const result = results.find((item) => Number(item.question_id) === Number(question.id));
    const button = document.createElement("button");
    button.type = "button";
    button.className = `quiz-review-nav-button ${result?.is_correct ? "correct" : "incorrect"}`;
    button.classList.toggle("current", index === quizQuestionIndex);
    button.textContent = String(index + 1);
    button.setAttribute("aria-label", `Question ${index + 1}: ${result?.is_correct ? "correct" : "incorrect"}`);
    button.setAttribute("aria-current", index === quizQuestionIndex ? "true" : "false");
    button.addEventListener("click", () => {
      quizQuestionIndex = index;
      renderCompletedQuizReview(container, attempt, questions, callbacks);
    });
    navigator.appendChild(button);
  });

  const question = questions[quizQuestionIndex];
  const result = results.find((item) => Number(item.question_id) === Number(question?.id));
  const navigation = document.createElement("div");
  navigation.className = "quiz-review-controls";
  [["Previous", -1, quizQuestionIndex === 0]].forEach(([label, direction, disabled]) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "secondary-button quiz-nav-button";
    button.textContent = label;
    button.disabled = disabled;
    button.addEventListener("click", () => {
      quizQuestionIndex += direction;
      renderCompletedQuizReview(container, attempt, questions, callbacks);
    });
    navigation.appendChild(button);
  });
  const explain = document.createElement("button");
  explain.type = "button";
  explain.className = "primary-button quiz-explain-answer";
  explain.textContent = quizExplanationPending ? "Explaining..." : "Explain Answer";
  explain.disabled = quizExplanationPending || !question || !result;
  explain.addEventListener("click", () => explainReviewedQuestion(question, result, explain));
  navigation.appendChild(explain);
  [["Next", 1, quizQuestionIndex === total - 1]].forEach(([label, direction, disabled]) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "secondary-button quiz-nav-button";
    button.textContent = label;
    button.disabled = disabled;
    button.addEventListener("click", () => {
      quizQuestionIndex += direction;
      renderCompletedQuizReview(container, attempt, questions, callbacks);
    });
    navigation.appendChild(button);
  });
  container.append(summary, navigator);
  if (question && result) container.appendChild(createAssessmentReviewCard(question, result, quizQuestionIndex, total));
  container.appendChild(navigation);
}

function backToQuizzes() {
  currentQuiz = null;
  currentAttempt = null;
  quizAttemptSummary = null;
  quizAnswers = {};
  quizExplanations = {};
  quizQuestionIndex = 0;
  if (quizHistoryDetail) quizHistoryDetail.hidden = true;
  renderAssessmentQuiz();
  renderQuizHistory();
}

function renderAttemptSummary() {
  if (!quizAttemptSummary?.attempts) return null;
  const summary = document.createElement("div");
  summary.className = "quiz-attempt-summary";
  summary.innerHTML = `<strong>Attempts: ${quizAttemptSummary.attempts}</strong><span>Latest score: ${Math.round(quizAttemptSummary.latest_score)}%</span><span>Best score: ${Math.round(quizAttemptSummary.best_score)}%</span><span>Average score: ${Math.round(quizAttemptSummary.average_score)}%</span>`;
  return summary;
}

function quizTypeLabel(questionType) {
  return { single_choice: "Multiple Choice", true_false: "True/False", multi_select: "Multiple Select", fill_blank: "Fill in the Blank", multi_blank: "Fill in the Blanks", short_answer: "Short Answer", matching: "Matching" }[questionType]
    || questionType;
}

// Counted from the questions actually in the quiz (the plan's distribution is only a fallback): a
// mixed quiz must read as its real mix, never as a generic "Multiple Choice".
function documentQuizTypeBreakdown(quiz) {
  if (!quiz?.questions?.length) return quiz?.assessment_plan?.type_distribution || {};
  const counts = {};
  quiz.questions.forEach((question) => {
    const questionType = question.question_type || "single_choice";
    counts[questionType] = (counts[questionType] || 0) + 1;
  });
  return counts;
}

// "6 Multiple Choice · 3 True/False · 3 Fill in the Blank"; a single-type quiz reads as just its name.
function quizTypeSummary(questionTypes) {
  const counts = {};
  questionTypes.forEach((questionType) => {
    const key = questionType || "single_choice";
    counts[key] = (counts[key] || 0) + 1;
  });
  const order = ["single_choice", "true_false", "multi_select", "fill_blank", "multi_blank", "short_answer", "matching"];
  const types = [...order.filter((questionType) => counts[questionType]),
    ...Object.keys(counts).filter((questionType) => !order.includes(questionType))];
  if (types.length === 1) return quizTypeLabel(types[0]);
  return types.map((questionType) => `${counts[questionType]} ${quizTypeLabel(questionType)}`).join(" · ");
}

function quizPartialSuffix(quiz) {
  const plan = quiz?.assessment_plan;
  if (!plan?.partial) return "";
  const requested = plan.requested_count ?? plan.target_questions ?? quiz.questions.length;
  const actual = plan.actual_count ?? quiz.questions.length;
  return ` · ${actual}/${requested} questions generated`;
}

// "Generated by <model>": the name comes from the backend (the model that really ran the quiz) and is
// shown with the Study Session's label for it; it never follows the current selector. Quizzes saved
// before this field existed have none and show nothing.
function quizModelInfo(quiz) {
  return quiz?.generation_model || quiz?.assessment_plan?.generation_model || null;
}

function quizModelSuffix(quiz) {
  const info = quizModelInfo(quiz);
  const name = info ? modelLabel(info.model_id, info.name) : "";
  return name ? ` · Generated by ${name}` : "";
}

// A saved quiz belongs to the settings it was made with (model, number of questions). If the
// screen's current settings differ, say so: generating over it never silently relabels or replaces it.
function quizSettingsMismatch(quiz, request = selectedQuizGenerationRequest()) {
  const info = quizModelInfo(quiz);
  const requested = Number(quiz?.requested_count ?? quiz?.assessment_plan?.requested_count ?? 0);
  const modelDiffers = Boolean(info?.model_id && request.model_id && info.model_id !== request.model_id);
  const countDiffers = Boolean(requested && request.question_count && requested !== Number(request.question_count));
  if (!modelDiffers && !countDiffers) return "";
  const made = [info ? `generated by ${modelLabel(info.model_id, info.name)}` : "", requested ? `${requested} questions` : ""].filter(Boolean).join(", ");
  const count = request.question_count ? `${request.question_count} questions` : "AI Auto question count";
  return `This saved quiz was ${made}. Your current settings are ${modelLabel(request.model_id)}, ${count}. Use Regenerate Quiz to create a new one with them.`;
}

function assessmentTitleText(quiz) {
  if (!quiz?.questions?.length) return "Assessment Agent";
  const quizName = (quiz.title || "").trim() || "Untitled Quiz";
  const mismatch = quizSettingsMismatch(quiz);
  const partialSuffix = quizPartialSuffix(quiz) + quizModelSuffix(quiz)
    + (mismatch ? " · Current settings differ: press Regenerate Quiz to use them" : "");
  if (quiz.assessment_scope === "document") {
    const distribution = documentQuizTypeBreakdown(quiz);
    const parts = ["single_choice", "true_false", "multi_select", "fill_blank", "multi_blank", "short_answer", "matching"]
      .filter((questionType) => distribution[questionType])
      .map((questionType) => `${distribution[questionType]} ${quizTypeLabel(questionType)}`);
    return `${quizName} · ${quiz.questions.length} questions · ${parts.join(" · ")}` + partialSuffix;
  }
  return `${quizName} · ${quiz.questions.length} ${quiz.difficulty} questions from ${quiz.document_id}` + partialSuffix;
}

// ---- Quiz Player: open/close -------------------------------------------------------------------

// Opens the focused Quiz Player for the exact quiz_id behind a Start/Resume click -- reuses
// selectHistoryQuizVariant (document/difficulty/scope selection + loadSelectedQuiz(quiz_id), which
// never falls back to a different quiz) so Start/Resume keep the same "exact artifact" guarantee
// the Library already relies on elsewhere.
function setQuizPlayerVisible(open) {
  quizPlayerOpen = open;
  quizResultState = null;
  quizResultRequestSeq += 1;   // a still-loading Results request can no longer land
  document.querySelector('[data-session-pane="quiz"]')?.classList.toggle("quiz-player-open", open);
  document.getElementById("quiz-player").hidden = !open;
  showQuizPlayerView("question");
  document.getElementById("quiz-exit-confirm").hidden = true;
  document.getElementById("quiz-finish-confirm").hidden = true;
}

async function openQuizPlayer(target) {
  resetQuizAutosave();
  setQuizPlayerVisible(true);
  try {
    await selectHistoryQuizVariant(target);
  } catch (error) {
    closeQuizPlayerToLibrary();
    throw error;
  }
}

async function closeQuizPlayerToLibrary() {
  detachQuizAutosave();   // Exit after a failed save still keeps retrying the newest snapshot
  setQuizPlayerVisible(false);
  backToQuizzes();
  await loadQuizStatuses();
  updateDifficultyOptions();
  renderQuizHistory();
}

// ---- Quiz Player: rendering ---------------------------------------------------------------------

function renderQuizPlayer() {
  if (!currentQuiz?.questions?.length) {
    // loadSelectedQuiz resets state and renders once before its fetch resolves -- show a light
    // loading state rather than a blank/broken player in that brief window.
    if (quizResultState) { renderQuizResultState(); return; }
    showQuizPlayerView("question");
    document.getElementById("quiz-player-title").textContent = "Loading…";
    document.getElementById("quiz-player-question").textContent = "";
    document.getElementById("quiz-player-select-hint").hidden = true;
    document.getElementById("quiz-player-answers").innerHTML = "";
    document.getElementById("quiz-player-position").textContent = "";
    document.getElementById("quiz-player-answered-count").textContent = "";
    document.getElementById("quiz-player-nav").innerHTML = "";
    document.getElementById("quiz-player-difficulty").textContent = "";
    document.getElementById("quiz-player-model").hidden = true;
    document.getElementById("quiz-player-types").textContent = "";
    return;
  }
  if (quizResultState) { renderQuizResultState(); return; }
  // Start on a quiz whose latest attempt is already completed opens its Results, never the
  // question-taking view.
  if (currentAttempt?.completed) {
    showQuizResults(buildQuizResult(currentAttempt, currentQuiz));
    return;
  }
  renderQuizPlayerQuestion();
}

function renderQuizPlayerQuestion() {
  showQuizPlayerView("question");

  const total = currentQuiz.questions.length;
  quizQuestionIndex = Math.max(0, Math.min(quizQuestionIndex, total - 1));
  const question = currentQuiz.questions[quizQuestionIndex];
  const answeredCount = Object.keys(quizAnswers).length;

  document.getElementById("quiz-player-title").textContent = (currentQuiz.title || "").trim() || "Untitled Quiz";
  document.getElementById("quiz-player-difficulty").textContent = currentQuiz.difficulty || "";
  const modelInfo = quizModelInfo(currentQuiz);
  const modelEl = document.getElementById("quiz-player-model");
  modelEl.textContent = modelInfo ? `Generated by ${modelLabel(modelInfo.model_id, modelInfo.name)}` : "";
  modelEl.hidden = !modelInfo;
  document.getElementById("quiz-player-types").textContent = quizTypeSummary(currentQuiz.questions.map((item) => item.question_type));
  // Flashcard practice: one matching activity covers several cards ("Question 3 of 11 · covers 14 cards").
  const coveredCards = Number(currentQuiz.assessment_plan?.covered_cards) || 0;
  document.getElementById("quiz-player-position").textContent = `Question ${quizQuestionIndex + 1} of ${total}`
    + (coveredCards > total ? ` · covers ${coveredCards} cards` : "");
  document.getElementById("quiz-player-answered-count").textContent = `${answeredCount} answered`;
  document.getElementById("quiz-player-progress-bar").style.width = `${Math.round(((quizQuestionIndex + 1) / total) * 100)}%`;
  const isMatching = isMatchingQuestion(question);
  const isMultiBlank = isMultiBlankQuestion(question);
  // A multi_blank sentence is shown inside its board, with its blanks in place.
  document.getElementById("quiz-player-question").textContent = isMatching ? matchingParts(question).instruction
    : (isMultiBlank ? "Fill in the blanks." : question.question);
  renderQuizPlayerNav();

  const isMultiSelect = question.question_type === "multi_select";
  document.getElementById("quiz-player-select-hint").hidden = !isMultiSelect;
  const selected = quizAnswers[String(question.id)];
  const answersEl = document.getElementById("quiz-player-answers");
  answersEl.innerHTML = "";
  if (isWrittenQuestion(question)) answersEl.appendChild(createQuizPlayerFillBlank(question, selected));
  if (isMatching) answersEl.appendChild(createMatchingBoard(question, selected, () => { renderQuizPlayerQuestion(); scheduleQuizAutosave(); }));
  if (isMultiBlank) {
    answersEl.appendChild(createMultiBlankBoard(question, selected, {
      onAnswer: () => {
        document.getElementById("quiz-player-answered-count").textContent = `${Object.keys(quizAnswers).length} answered`;
        renderQuizPlayerNav();
        scheduleQuizAutosave();
      },
      onRender: renderQuizPlayerQuestion,
    }));
  }
  (isWrittenQuestion(question) || isMatching || isMultiBlank ? [] : question.options || []).forEach((option) => {
    const letter = option.trim().charAt(0).toUpperCase();
    const isSelected = Array.isArray(selected) ? selected.includes(letter) : selected === letter;
    const button = document.createElement("button");
    button.type = "button";
    button.className = `quiz-player-answer-card${isMultiSelect ? " is-multi" : ""}${isSelected ? " selected" : ""}`;
    button.setAttribute("role", isMultiSelect ? "checkbox" : "radio");
    button.setAttribute("aria-checked", String(isSelected));
    const indicator = document.createElement("span");
    indicator.className = "quiz-player-answer-indicator";
    indicator.setAttribute("aria-hidden", "true");
    const label = document.createElement("span");
    label.className = "quiz-player-answer-label";
    label.textContent = option;
    button.append(indicator, label);
    button.addEventListener("click", () => selectQuizPlayerAnswer(question, letter, isMultiSelect));
    answersEl.appendChild(button);
  });

  // Previous/Next never require an answer -- only Finish Quiz (the last question's Next) checks
  // for unanswered questions, and only as a dismissable confirmation (see handleQuizPlayerFinish).
  document.getElementById("quiz-player-previous").disabled = quizQuestionIndex === 0;
  const nextButton = document.getElementById("quiz-player-next");
  const isLast = quizQuestionIndex === total - 1;
  nextButton.textContent = isLast ? (quizSubmitInFlight ? "Submitting…" : "Finish Quiz") : "Next";
  nextButton.disabled = isLast && quizSubmitInFlight;
  nextButton.onclick = isLast ? handleQuizPlayerFinish : () => moveQuizPlayerQuestion(1);
}

// Compact question navigator: one button per question (current / answered / unanswered), built from
// the same local quizAnswers + quizQuestionIndex the rest of the player uses -- a jump is just
// navigation (like Previous/Next), never an answer or a submit.
function renderQuizPlayerNav() {
  const nav = document.getElementById("quiz-player-nav");
  const hadFocus = nav.contains(document.activeElement);
  nav.innerHTML = "";
  let currentButton = null;
  currentQuiz.questions.forEach((question, index) => {
    const answered = Boolean(quizAnswers[String(question.id)]);
    const isCurrent = index === quizQuestionIndex;
    const button = document.createElement("button");
    button.type = "button";
    button.className = `quiz-player-nav-item${answered ? " is-answered" : ""}${isCurrent ? " is-current" : ""}`;
    button.textContent = String(index + 1);
    button.dataset.index = String(index);
    button.setAttribute("aria-label", `Question ${index + 1}, ${answered ? "answered" : "unanswered"}`);
    if (isCurrent) { button.setAttribute("aria-current", "step"); currentButton = button; }
    button.addEventListener("click", () => jumpToQuizPlayerQuestion(index));
    nav.appendChild(button);
  });
  if (!currentButton) return;
  // Keep keyboard focus on the navigator across the re-render, and keep the current item visible when
  // the grid scrolls (long quizzes: the side panel / the compact grid) -- without scrolling the page.
  if (hadFocus) currentButton.focus({ preventScroll: true });
  const box = nav.getBoundingClientRect(), item = currentButton.getBoundingClientRect();
  if (item.top < box.top) nav.scrollTop -= box.top - item.top;
  else if (item.bottom > box.bottom) nav.scrollTop += item.bottom - box.bottom;
  if (item.left < box.left) nav.scrollLeft -= box.left - item.left;
  else if (item.right > box.right) nav.scrollLeft += item.right - box.right;
}

// ---- Quiz Results + Review Answers ------------------------------------------------------------------
// Built only from the persisted, server-graded attempt (question_results: is_correct, selected and
// correct answers) -- never re-graded client-side. The quiz, when available, only contributes
// display metadata (title, model, question order, concept names).

function showQuizPlayerView(view) {
  document.getElementById("quiz-player-question-view").hidden = view !== "question";
  document.getElementById("quiz-results-loading").hidden = view !== "loading";
  document.getElementById("quiz-results-view").hidden = view !== "results";
  document.getElementById("quiz-review-view").hidden = view !== "review";
}

function quizResultLetters(values) {
  return [...new Set((values || []).map((value) => String(value || "").trim().toUpperCase()).filter(Boolean))].sort();
}

function buildQuizResult(attempt, quiz, fallback = {}) {
  const questions = quiz?.questions || [];
  const questionsById = new Map(questions.map((question) => [String(question.id), question]));
  const order = questions.map((question) => String(question.id));
  const results = [...(attempt?.question_results || [])];
  if (order.length) {
    const position = (result) => { const index = order.indexOf(String(result.question_id)); return index < 0 ? order.length : index; };
    results.sort((left, right) => position(left) - position(right));
  }
  const selfCheckIds = new Set((quiz?.assessment_plan?.self_check_question_ids || quiz?.self_check_question_ids || []).map(Number));
  const items = results.map((result) => {
    const question = questionsById.get(String(result.question_id)) || {};
    const questionType = result.question_type || question.question_type || "single_choice";
    const fillBlank = isWrittenQuestionType(questionType);
    // Written (fill_blank / short_answer) answers are text, shown as written (never upper-cased or
    // sorted like option letters). Matching answers are one letter per prompt, kept in prompt order.
    const matching = isMatchingQuestionType(questionType);
    // multi_blank answers are one text per blank, in blank order ("" = left empty).
    const multiBlank = isMultiBlankQuestionType(questionType);
    const blankTexts = (values, joined) => (Array.isArray(values) && values.length ? values : String(joined || "").split(" | "))
      .map((value) => String(value || "").trim());
    const selected = multiBlank ? (blankTexts(result.selected_answers, result.selected_answer).some(Boolean)
      ? blankTexts(result.selected_answers, result.selected_answer) : [])
      : matching ? matchingResultLetters(result.selected_answers, result.selected_answer) : fillBlank
      ? [String((result.selected_answers?.length ? result.selected_answers[0] : result.selected_answer) || "").trim()].filter(Boolean)
      : quizResultLetters(result.selected_answers?.length ? result.selected_answers : [result.selected_answer]);
    const correct = multiBlank ? blankTexts(result.correct_answers, result.correct_answer)
      : matching ? matchingResultLetters(result.correct_answers, result.correct_answer) : fillBlank
      ? (result.correct_answers?.length ? result.correct_answers : [result.correct_answer]).map((value) => String(value || "").trim()).filter(Boolean)
      : quizResultLetters(result.correct_answers?.length ? result.correct_answers : [result.correct_answer]);
    const unanswered = !selected.some(Boolean);
    return {
      questionId: result.question_id,
      questionType,
      question: result.question || question.question || `Question ${result.question_id}`,
      options: result.options?.length ? result.options : (question.options || []),
      selected,
      correct,
      blanks: question.blanks || null,   // multi_blank: each blank's accepted answers
      unanswered,
      isCorrect: !unanswered && Boolean(result.is_correct),
      // Flashcard short answers too long for an exact match: the learner marks them after comparing.
      selfCheck: selfCheckIds.has(Number(result.question_id)),
      explanation: String(result.explanation || question.explanation || "").trim(),
      conceptName: result.concept_name || question.concept_name || "",
      sourceCount: (result.source_chunk_ids?.length ? result.source_chunk_ids : (question.source_chunk_ids || [])).length,
    };
  });
  const total = Number(attempt?.total) || items.length;
  const score = Number(attempt?.score) || 0;
  const correctCount = items.length ? items.filter((item) => item.isCorrect).length : score;
  const unansweredCount = items.filter((item) => item.unanswered).length;
  const plan = quiz?.assessment_plan || {};
  const partial = Boolean(quiz?.partial ?? plan.partial);
  const requested = quiz?.requested_count ?? plan.requested_count ?? plan.target_questions ?? null;
  const modelInfo = quizModelInfo(quiz);
  return {
    attemptId: attempt?.attempt_id,
    quizId: attempt?.quiz_id,
    title: (quiz?.title || fallback.title || "").trim() || "Untitled Quiz",
    difficulty: attempt?.difficulty || quiz?.difficulty || fallback.difficulty || "",
    model: modelInfo ? modelLabel(modelInfo.model_id, modelInfo.name) : "",
    score,
    total,
    percentage: Math.round(attempt?.percentage ?? (total ? (100 * score) / total : 0)),
    correctCount,
    unansweredCount,
    incorrectCount: Math.max(0, total - correctCount - unansweredCount),
    typeSummary: items.length ? quizTypeSummary(items.map((item) => item.questionType)) : "",
    partialNote: partial && requested && requested > total ? `This quiz has ${total} of the ${requested} requested questions.` : "",
    items,
  };
}

function showQuizResults(result) {
  quizResultState = { result, view: "results", reviewIndex: 0 };
  renderQuizResultState();
}

// Library "Review Answers" (and attempt-history rows): loads that exact completed attempt by its
// attempt_id -- whose quiz metadata the backend resolves by the attempt's own quiz_id -- and opens
// Results in the focused player. A mismatched quiz_id is an error, never a sibling fallback.
async function openQuizResults(summary) {
  resetQuizAutosave();
  setQuizPlayerVisible(true);
  quizResultState = { loading: true };
  const requestSeq = ++quizResultRequestSeq;
  renderQuizResultState();
  try {
    const attempt = await requestQuizHistoryDetail(summary.attempt_id);
    if (requestSeq !== quizResultRequestSeq || !quizPlayerOpen) return;
    if (!attempt?.completed || attempt.attempt_id !== summary.attempt_id || (summary.quiz_id && attempt.quiz_id !== summary.quiz_id)) {
      throw new Error("These results are no longer available.");
    }
    showQuizResults(buildQuizResult(attempt, attempt.quiz || null, summary));
  } catch (error) {
    if (requestSeq !== quizResultRequestSeq) return;
    closeQuizPlayerToLibrary();
    showToast(error.message || "Could not open these results");
  }
}

function renderQuizResultState() {
  if (!quizResultState) return;
  if (quizResultState.loading) { showQuizPlayerView("loading"); return; }
  if (quizResultState.view === "review") renderQuizReview();
  else renderQuizResults();
}

function renderQuizResults() {
  const { result } = quizResultState;
  showQuizPlayerView("results");
  document.getElementById("quiz-results-title").textContent = result.title;
  const difficulty = document.getElementById("quiz-results-difficulty");
  difficulty.textContent = result.difficulty;
  difficulty.hidden = !result.difficulty;
  const model = document.getElementById("quiz-results-model");
  model.textContent = result.model ? `Generated by ${result.model}` : "";
  model.hidden = !result.model;
  const types = document.getElementById("quiz-results-types");
  types.textContent = result.typeSummary;
  types.hidden = !result.typeSummary;
  document.getElementById("quiz-results-score").textContent = `${result.score} / ${result.total}`;
  document.getElementById("quiz-results-percentage").textContent = `${result.percentage}%`;
  document.getElementById("quiz-results-correct").textContent = String(result.correctCount);
  document.getElementById("quiz-results-incorrect").textContent = String(result.incorrectCount);
  document.getElementById("quiz-results-unanswered").textContent = String(result.unansweredCount);
  const note = document.getElementById("quiz-results-note");
  note.textContent = result.partialNote;
  note.hidden = !result.partialNote;
  document.getElementById("quiz-results-review").hidden = !result.items.length;
}

function openQuizReview(index = 0) {
  if (!quizResultState?.result?.items.length) return;
  quizResultState.view = "review";
  quizResultState.reviewIndex = Math.max(0, Math.min(index, quizResultState.result.items.length - 1));
  quizResultState.renderedReviewIndex = -1;   // entering the review collapses Explanation / Source again
  renderQuizReview();
}

function renderQuizReview() {
  const { result } = quizResultState;
  const total = result.items.length;
  const index = Math.max(0, Math.min(quizResultState.reviewIndex, total - 1));
  const item = result.items[index];
  showQuizPlayerView("review");
  document.getElementById("quiz-review-title").textContent = result.title;
  document.getElementById("quiz-review-position").textContent = `Question ${index + 1} of ${total}`;
  document.getElementById("quiz-review-progress-bar").style.width = `${Math.round(((index + 1) / total) * 100)}%`;
  const status = document.getElementById("quiz-review-status");
  const state = item.unanswered ? "unanswered" : (item.isCorrect ? "correct" : "incorrect");
  status.textContent = { correct: "Correct", incorrect: "Incorrect", unanswered: "Unanswered" }[state]
    + (item.selfCheck && !item.unanswered ? " · Self-check" : "");
  status.className = `quiz-review-status is-${state}`;
  const isMatching = isMatchingQuestionType(item.questionType);
  const isMultiBlank = isMultiBlankQuestionType(item.questionType);
  document.getElementById("quiz-review-question").textContent = isMatching ? matchingParts(item).instruction
    : (isMultiBlank ? numberedBlankText(item.question) : item.question);
  document.getElementById("quiz-review-unanswered-note").hidden = !item.unanswered;

  const options = document.getElementById("quiz-review-options");
  options.innerHTML = "";
  if (isWrittenQuestionType(item.questionType)) options.append(...fillBlankReviewRows(item.selected[0] || "", item.correct, item.isCorrect));
  if (isMatching) options.append(...matchingReviewRows(item));
  if (isMultiBlank) options.append(...multiBlankReviewRows(item));
  if (item.selfCheck && !item.unanswered) options.appendChild(createSelfCheckControls(item));
  const isMultiSelect = item.questionType === "multi_select";
  (isWrittenQuestionType(item.questionType) || isMatching || isMultiBlank ? [] : item.options).forEach((option, optionIndex) => {
    const letter = QUIZ_OPTION_LETTERS[optionIndex];
    const isSelected = item.selected.includes(letter);
    const isCorrect = item.correct.includes(letter);
    // Multiple select: a correct option the learner did not select is "missed" (shown apart from
    // the correct options they did select); a selected wrong option is marked as incorrect.
    const isMissed = isMultiSelect && isCorrect && !isSelected && !item.unanswered;
    const row = document.createElement("div");
    row.className = "quiz-review-option";
    row.dataset.letter = letter;
    if (isMultiSelect) row.classList.add("is-multi");
    if (isCorrect) row.classList.add("is-correct");
    if (isSelected) row.classList.add("is-selected");
    if (isSelected && !isCorrect) row.classList.add("is-wrong");
    if (isMissed) row.classList.add("is-missed");
    const indicator = document.createElement("span");
    indicator.className = "quiz-review-option-indicator";
    indicator.setAttribute("aria-hidden", "true");
    indicator.textContent = isCorrect ? "✓" : (isSelected ? "✕" : "");
    const label = document.createElement("span");
    label.className = "quiz-review-option-label";
    label.textContent = option;
    row.append(indicator, label);
    const tagText = isMultiSelect
      ? (isSelected && isCorrect ? "Your answer · Correct" : (isSelected ? "Your answer · Incorrect"
        : (isMissed ? "Correct answer · Missed" : (isCorrect ? "Correct answer" : ""))))
      : (isSelected && isCorrect ? "Your answer · Correct" : (isSelected ? "Your answer" : (isCorrect ? "Correct answer" : "")));
    if (tagText) {
      const tag = document.createElement("span");
      tag.className = "quiz-review-option-tag";
      tag.textContent = tagText;
      row.appendChild(tag);
    }
    options.appendChild(row);
  });

  const explanation = document.getElementById("quiz-review-explanation");
  explanation.textContent = item.explanation || "No explanation was saved for this question.";
  explanation.classList.toggle("is-missing", !item.explanation);
  const sourceParts = [
    item.conceptName ? `Concept: ${item.conceptName}` : "",
    item.sourceCount ? `Based on ${item.sourceCount} passage${item.sourceCount === 1 ? "" : "s"} from the document` : "",
  ].filter(Boolean);
  document.getElementById("quiz-review-source").hidden = !sourceParts.length;
  document.getElementById("quiz-review-source-text").textContent = sourceParts.join(" · ");
  // Explanation and Source start collapsed on every question; each opens on its own (native <details>).
  if (quizResultState.renderedReviewIndex !== index) {
    document.getElementById("quiz-review-explanation-details").open = false;
    document.getElementById("quiz-review-source").open = false;
    quizResultState.renderedReviewIndex = index;
  }

  document.getElementById("quiz-review-previous").disabled = index === 0;
  document.getElementById("quiz-review-next").textContent = index === total - 1 ? "Back to Results" : "Next";
  setReviewExplainMoreBusy(quizExplanationPending);
}

// ---- Review: "Explain more" -------------------------------------------------------------------
// Never automatic: only a click asks the existing (document-scoped) AI Tutor about this one
// question. The message carries just this question's context -- the tutor's own retrieval brings
// the relevant passages of the document, never the whole document.

function setReviewExplainMoreBusy(busy) {
  const button = document.getElementById("quiz-review-explain-more");
  if (!button) return;
  button.disabled = busy;
  button.textContent = busy ? "Explaining…" : "Explain more";
}

function reviewItemAnswerText(item, values) {
  if (!values.length) return "";
  if (isWrittenQuestionType(item.questionType)) return values.map((value) => `"${value}"`).join(" or ");
  if (isMultiBlankQuestionType(item.questionType)) return values.map((value, index) => `(${index + 1}) "${value || "empty"}"`).join("; ");
  return values.map((letter) => matchingOptionText(item.options, letter) || letter).join("; ");
}

function reviewItemMatchingLines(item, letters) {
  return matchingParts(item).prompts
    .map((prompt, index) => `  ${index + 1}. ${prompt} → ${matchingOptionText(item.options, letters[index]) || "not paired"}`);
}

function quizReviewExplainMessage(item, result) {
  const documentItem = indexedDocuments.find((entry) => entry.id === activeDocumentId);
  const documentName = documentItem ? `"${documentItem.title}" (${documentItem.id})` : `"${activeDocumentId}"`;
  const isMatching = isMatchingQuestionType(item.questionType);
  const isChoice = !isMatching && !isWrittenQuestionType(item.questionType) && !isMultiBlankQuestionType(item.questionType);
  const outcome = item.unanswered ? "I did not answer it" : (item.isCorrect ? "I answered it correctly" : "I answered it incorrectly");
  const lines = [
    `Explain more about this quiz question from the document ${documentName}.`,
    `Question type: ${quizTypeLabel(item.questionType)}`,
    `Question: ${isMatching ? matchingParts(item).instruction : (isMultiBlankQuestionType(item.questionType) ? numberedBlankText(item.question) : item.question)}`,
  ];
  if (isChoice && item.options.length) lines.push("Options:", ...item.options.map((option) => `  ${option}`));
  if (isMatching) {
    lines.push("My pairs:", ...(item.unanswered ? ["  (none)"] : reviewItemMatchingLines(item, item.selected)));
    lines.push("Correct pairs:", ...reviewItemMatchingLines(item, item.correct));
  } else {
    lines.push(`My answer: ${item.unanswered ? "(no answer)" : reviewItemAnswerText(item, item.selected)}`);
    lines.push(`Correct answer${item.correct.length > 1 && !isWrittenQuestionType(item.questionType) ? "s" : ""}: ${reviewItemAnswerText(item, item.correct)}`);
  }
  lines.push(`Result: ${outcome}.`);
  if (item.explanation) lines.push(`Saved explanation: ${item.explanation}`);
  const where = [item.conceptName ? `concept "${item.conceptName}"` : ""].filter(Boolean);
  if (where.length) lines.push(`Source in the document: ${where.join(", ")}.`);
  lines.push(
    "Please explain clearly, using only this document:",
    "1. Why the correct answer is correct.",
    item.isCorrect && !item.unanswered ? "2. (My answer was correct -- confirm what made it right.)" : "2. Why my answer is wrong or incomplete.",
    "3. The underlying concept.",
    "4. Optionally, a short simple example.",
  );
  return lines.join("\n");
}

async function explainReviewItemMore() {
  const result = quizResultState?.result;
  const item = result?.items?.[quizResultState.reviewIndex];
  if (!item || quizExplanationPending || chatForm.classList.contains("is-sending")) return;
  quizExplanationPending = true;
  setReviewExplainMoreBusy(true);
  revealTutor({ focus: false });   // reuse the existing Ask AI Tutor panel
  try {
    await sendTutorMessage(quizReviewExplainMessage(item, result));
  } finally {
    quizExplanationPending = false;
    setReviewExplainMoreBusy(false);
  }
}

function moveQuizReview(direction) {
  if (!quizResultState?.result) return;
  const lastIndex = quizResultState.result.items.length - 1;
  if (direction > 0 && quizResultState.reviewIndex >= lastIndex) {
    quizResultState.view = "results";
    renderQuizResultState();
    return;
  }
  quizResultState.reviewIndex = Math.max(0, Math.min(lastIndex, quizResultState.reviewIndex + direction));
  renderQuizReview();
}

// ---- Quiz Player: answering and navigation -------------------------------------------------------

function isPracticeQuiz(quiz) {
  return quiz?.assessment_plan?.planner_version === "flashcard_written_v1";
}

function isWrittenQuestionType(questionType) {
  return questionType === "fill_blank" || questionType === "short_answer";
}

function isWrittenQuestion(question) {
  return isWrittenQuestionType(question?.question_type);
}

// ---- Matching (flashcard practice) -----------------------------------------------------------------
// The question text is the instruction followed by one "N. prompt" line per card front; option j is a
// card back (shuffled). The answer is one option letter per prompt ("" = not paired yet), in prompt order.

let quizMatchingPick = null;   // {questionId, prompt} or {questionId, letter}: the half-made pair

function isMatchingQuestionType(questionType) {
  return questionType === "matching";
}

function isMatchingQuestion(question) {
  return isMatchingQuestionType(question?.question_type);
}

function matchingParts(question) {
  const [instruction, ...lines] = String(question?.question || "").split("\n");
  const count = (question?.options || []).length;
  const prompts = lines.map((line) => line.replace(/^\d+\.\s*/, ""));
  return { instruction, prompts: Array.from({ length: count }, (_, index) => prompts[index] || `Card ${index + 1}`) };
}

function matchingResultLetters(values, joined) {
  const letters = Array.isArray(values) && values.length ? values : String(joined || "").split(",");
  const normalized = letters.map((value) => String(value || "").trim().toUpperCase());
  return normalized.some(Boolean) ? normalized : [];
}

function matchingOptionText(options, letter) {
  const index = QUIZ_OPTION_LETTERS.indexOf(letter);
  return index >= 0 && options[index] ? options[index] : "";
}

// Click a card, then its answer (either order), or drag an answer onto a card. An answer used by
// another card moves to the new one; each pair can be cleared. `onChange` re-renders and autosaves.
function createMatchingBoard(question, value, onChange, { readOnly = false } = {}) {
  const key = String(question.id);
  const { prompts } = matchingParts(question);
  const options = question.options || [];
  const letters = Array.from({ length: prompts.length }, (_, index) => (Array.isArray(value) ? String(value[index] || "") : ""));
  const pick = quizMatchingPick?.questionId === key ? quizMatchingPick : null;
  const commit = (next) => {
    quizMatchingPick = null;
    if (next.some(Boolean)) quizAnswers[key] = next;
    else delete quizAnswers[key];
    onChange();
  };
  const pair = (promptIndex, letter) => commit(letters.map((current, index) => (index === promptIndex ? letter : (current === letter ? "" : current))));
  const choose = (choice) => {
    if (readOnly) return;
    if (choice.prompt !== undefined && pick?.letter) return pair(choice.prompt, pick.letter);
    if (choice.letter && pick?.prompt !== undefined) return pair(pick.prompt, choice.letter);
    const same = pick && pick.prompt === choice.prompt && pick.letter === choice.letter;
    quizMatchingPick = same ? null : { questionId: key, ...choice };
    onChange();
  };

  const board = document.createElement("div");
  board.className = "quiz-matching";
  const hint = document.createElement("p");
  hint.className = "quiz-matching-hint";
  hint.textContent = "Click a card, then its answer — or drag an answer onto a card.";
  const promptList = document.createElement("ol");
  promptList.className = "quiz-matching-prompts";
  prompts.forEach((prompt, index) => {
    const item = document.createElement("li");
    item.className = "quiz-matching-row";
    const button = document.createElement("button");
    button.type = "button";
    button.className = `quiz-matching-prompt${letters[index] ? " is-paired" : ""}${pick?.prompt === index ? " is-active" : ""}`;
    button.dataset.index = String(index);
    button.setAttribute("aria-pressed", String(pick?.prompt === index));
    const text = document.createElement("span");
    text.className = "quiz-matching-prompt-text";
    text.textContent = `${index + 1}. ${prompt}`;
    const slot = document.createElement("span");
    slot.className = "quiz-matching-slot";
    slot.textContent = letters[index] ? matchingOptionText(options, letters[index]) : "Choose an answer";
    button.append(text, slot);
    button.addEventListener("click", () => choose({ prompt: index }));
    button.addEventListener("dragover", (event) => { if (!readOnly) { event.preventDefault(); button.classList.add("is-drop-target"); } });
    button.addEventListener("dragleave", () => button.classList.remove("is-drop-target"));
    button.addEventListener("drop", (event) => {
      event.preventDefault();
      const letter = event.dataTransfer?.getData("text/plain") || "";
      if (!readOnly && QUIZ_OPTION_LETTERS.slice(0, options.length).includes(letter)) pair(index, letter);
    });
    item.appendChild(button);
    if (letters[index] && !readOnly) {
      const clear = document.createElement("button");
      clear.type = "button";
      clear.className = "text-button quiz-matching-clear";
      clear.textContent = "Clear";
      clear.setAttribute("aria-label", `Clear the answer for card ${index + 1}`);
      clear.addEventListener("click", () => commit(letters.map((current, position) => (position === index ? "" : current))));
      item.appendChild(clear);
    }
    promptList.appendChild(item);
  });
  const answerList = document.createElement("div");
  answerList.className = "quiz-matching-answers";
  options.forEach((option, optionIndex) => {
    const letter = QUIZ_OPTION_LETTERS[optionIndex];
    const button = document.createElement("button");
    button.type = "button";
    button.className = `quiz-matching-answer${letters.includes(letter) ? " is-used" : ""}${pick?.letter === letter ? " is-active" : ""}`;
    button.dataset.letter = letter;
    button.draggable = !readOnly;
    button.setAttribute("aria-pressed", String(pick?.letter === letter));
    button.textContent = option;
    button.addEventListener("click", () => choose({ letter }));
    button.addEventListener("dragstart", (event) => event.dataTransfer?.setData("text/plain", letter));
    answerList.appendChild(button);
  });
  const columns = document.createElement("div");
  columns.className = "quiz-matching-columns";
  columns.append(promptList, answerList);
  board.append(hint, columns);
  return board;
}

// Review rows for a matching result: one card per pair -- the card front, then the learner's answer
// and, when it is wrong or missing, the correct answer on its own labelled line (long card backs wrap
// inside the card instead of squeezing it). `item` needs question, options and the selected/correct
// letters in prompt order (matchingResultLetters), so saved attempts of any age render the same way.
function matchingReviewRows(item) {
  const { prompts } = matchingParts(item);
  const answerLine = (kind, caption, text) => {
    const line = document.createElement("div");
    line.className = `quiz-matching-review-line is-${kind}`;
    const label = document.createElement("span");
    label.className = "quiz-matching-review-caption";
    label.textContent = caption;
    const value = document.createElement("span");
    value.className = "quiz-matching-review-value";
    value.textContent = text;
    line.append(label, value);
    return line;
  };
  return prompts.map((prompt, index) => {
    const selected = item.selected[index] || "";
    const correct = item.correct[index] || "";
    const isCorrect = Boolean(selected) && selected === correct;
    const state = isCorrect ? "is-correct" : (selected ? "is-wrong" : "is-unpaired");
    const row = document.createElement("div");
    row.className = `quiz-review-option is-matching ${state}`;
    row.dataset.pair = String(index + 1);
    const indicator = document.createElement("span");
    indicator.className = "quiz-review-option-indicator";
    indicator.setAttribute("aria-hidden", "true");
    indicator.textContent = isCorrect ? "✓" : (selected ? "✕" : "");
    const body = document.createElement("div");
    body.className = "quiz-matching-review-body";
    const front = document.createElement("p");
    front.className = "quiz-matching-review-prompt";
    front.textContent = `${index + 1}. ${prompt}`;
    body.append(front, answerLine(isCorrect ? "correct" : (selected ? "wrong" : "unpaired"), "Your answer",
      selected ? (matchingOptionText(item.options, selected) || selected) : "Not paired"));
    if (!isCorrect && correct) body.appendChild(answerLine("expected", "Correct answer", matchingOptionText(item.options, correct) || correct));
    const tag = document.createElement("span");
    tag.className = "quiz-review-option-tag";
    tag.textContent = isCorrect ? "Correct" : (selected ? "Incorrect" : "Not paired");
    row.append(indicator, body, tag);
    return row;
  });
}

// A saved question result (attempt history, assessment review) as matchingReviewRows input.
function matchingReviewItem(question, result) {
  return {
    question: result.question || question?.question || "",
    options: result.options?.length ? result.options : (question?.options || []),
    selected: matchingResultLetters(result.selected_answers, result.selected_answer),
    correct: matchingResultLetters(result.correct_answers, result.correct_answer),
  };
}

// ---- Multi-blank fill-in-the-blank ---------------------------------------------------------------
// One sentence with 2-4 "____" blanks. The answer is one text per blank, in blank order ("" = still
// empty). New questions (answer_modes ["word_bank"], built from the flashcards) are answered from
// their Word Bank: clicking or dragging a word fills the chosen (or first empty) blank. Older saved
// questions (["type_answer", "word_bank"]) keep typing each blank. There is no mode switch: both
// save the same answer, graded the same.

const MULTI_BLANK_MARKER = "____";
let quizMultiBlankActive = null;  // {questionId, index}: the blank the next Word Bank word fills

function isMultiBlankQuestionType(questionType) {
  return questionType === "multi_blank";
}

function isMultiBlankQuestion(question) {
  return isMultiBlankQuestionType(question?.question_type);
}

function multiBlankCount(question) {
  return (question?.blanks || []).length || (question?.correct_answers || []).length;
}

function multiBlankValues(question, value) {
  return Array.from({ length: multiBlankCount(question) }, (_, index) => (Array.isArray(value) ? String(value[index] ?? "") : ""));
}

// "A ____ guards ____." -> "A (1) ____ guards (2) ____." for review text.
function numberedBlankText(text) {
  let number = 0;
  return String(text || "").split(MULTI_BLANK_MARKER).reduce((joined, part, index) => (index ? `${joined}(${++number}) ${MULTI_BLANK_MARKER}${part}` : part), "");
}

// `onAnswer` runs after every change of the answer (autosave, counts); `onRender` re-renders the
// question (Word Bank moves). Typing never re-renders, so focus and caret stay put.
function multiBlankMode(question) {
  return question.answer_modes?.[0] === "word_bank" ? "word_bank" : "type_answer";
}

function createMultiBlankBoard(question, value, { onAnswer = () => {}, onRender = () => {}, readOnly = false } = {}) {
  const key = String(question.id);
  const values = multiBlankValues(question, value);
  const mode = multiBlankMode(question);
  const active = quizMultiBlankActive?.questionId === key ? quizMultiBlankActive.index : null;
  const commit = (next) => {
    if (next.some((item) => item.trim())) quizAnswers[key] = next;
    else delete quizAnswers[key];
    onAnswer();
  };

  const board = document.createElement("div");
  board.className = "quiz-multi-blank";
  board.dataset.mode = mode;
  const place = (index, word) => {
    const next = values.map((current, position) => (position === index ? word : (current === word ? "" : current)));
    const empty = next.findIndex((item, position) => position > index && !item);
    quizMultiBlankActive = empty >= 0 ? { questionId: key, index: empty } : null;
    commit(next);
    onRender();
  };
  const sentence = document.createElement("p");
  sentence.className = "quiz-multi-blank-sentence";
  String(question.question || "").split(MULTI_BLANK_MARKER).forEach((part, index) => {
    if (index) {
      const blankIndex = index - 1;
      if (mode === "type_answer" || readOnly) {
        const input = document.createElement("input");
        input.type = "text";
        input.className = "quiz-multi-blank-input";
        input.dataset.index = String(blankIndex);
        input.maxLength = 200;
        input.autocomplete = "off";
        input.spellcheck = false;
        input.placeholder = `Blank ${blankIndex + 1}`;
        input.setAttribute("aria-label", `Blank ${blankIndex + 1}`);
        input.value = values[blankIndex];
        input.disabled = readOnly;
        input.addEventListener("input", () => {
          values[blankIndex] = input.value;
          commit([...values]);
        });
        sentence.appendChild(input);
      } else {
        const slot = document.createElement("button");
        slot.type = "button";
        slot.className = `quiz-multi-blank-slot${values[blankIndex] ? " is-filled" : ""}${active === blankIndex ? " is-active" : ""}`;
        slot.dataset.index = String(blankIndex);
        slot.textContent = values[blankIndex] || `Blank ${blankIndex + 1}`;
        slot.setAttribute("aria-label", values[blankIndex] ? `Blank ${blankIndex + 1}: ${values[blankIndex]} (click to clear)` : `Blank ${blankIndex + 1}, empty`);
        slot.setAttribute("aria-pressed", String(active === blankIndex));
        // Clicking a filled blank empties it; either way it becomes the blank the next word fills.
        slot.addEventListener("click", () => {
          quizMultiBlankActive = { questionId: key, index: blankIndex };
          if (values[blankIndex]) commit(values.map((current, position) => (position === blankIndex ? "" : current)));
          onRender();
        });
        slot.addEventListener("dragover", (event) => { event.preventDefault(); slot.classList.add("is-drop-target"); });
        slot.addEventListener("dragleave", () => slot.classList.remove("is-drop-target"));
        slot.addEventListener("drop", (event) => {
          event.preventDefault();
          const word = event.dataTransfer?.getData("text/plain") || "";
          if ((question.word_bank || []).includes(word)) place(blankIndex, word);
        });
        sentence.appendChild(slot);
      }
    }
    sentence.appendChild(document.createTextNode(part));
  });
  board.appendChild(sentence);

  if (mode === "word_bank" && !readOnly) {
    const hint = document.createElement("p");
    hint.className = "quiz-multi-blank-hint";
    hint.textContent = "Click a word to fill the next blank, or drag it onto a blank. Click a filled blank to clear it.";
    const bank = document.createElement("div");
    bank.className = "quiz-word-bank";
    (question.word_bank || []).forEach((word) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = `quiz-word-bank-chip${values.includes(word) ? " is-used" : ""}`;
      chip.textContent = word;
      chip.draggable = true;
      chip.addEventListener("click", () => {
        const target = active !== null ? active : values.findIndex((item) => !item);
        if (target >= 0) place(target, word);
      });
      chip.addEventListener("dragstart", (event) => event.dataTransfer?.setData("text/plain", word));
      bank.appendChild(chip);
    });
    board.append(hint, bank);
  }
  return board;
}

function normalizeBlankAnswer(value) {
  return String(value || "").normalize("NFKC").toLowerCase().replace(/\s+/g, " ").trim()
    .replace(/^[\s.,;:!?"'`“”‘’«»()[\]{}<>…]+|[\s.,;:!?"'`“”‘’«»()[\]{}<>…]+$/g, "");
}

// Review rows for a multi_blank result: one row per blank with the learner's text, marked right or
// wrong against that blank's accepted answers, and the correct answer when it was missed.
function multiBlankReviewRows(item) {
  return item.correct.map((correct, index) => {
    const selected = item.selected[index] || "";
    const accepted = (item.blanks?.[index]?.accepted_answers || [correct]).map(normalizeBlankAnswer);
    const isCorrect = Boolean(selected) && accepted.includes(normalizeBlankAnswer(selected));
    const row = document.createElement("div");
    row.className = `quiz-review-option is-multi-blank ${isCorrect ? "is-correct" : (selected ? "is-wrong" : "is-unpaired")}`;
    const indicator = document.createElement("span");
    indicator.className = "quiz-review-option-indicator";
    indicator.setAttribute("aria-hidden", "true");
    indicator.textContent = isCorrect ? "✓" : (selected ? "✕" : "");
    const label = document.createElement("span");
    label.className = "quiz-review-option-label";
    label.textContent = `(${index + 1}) ${selected || "No answer"}`;
    const tag = document.createElement("span");
    tag.className = "quiz-review-option-tag";
    tag.textContent = isCorrect ? "Correct" : `Correct: ${correct}`;
    row.append(indicator, label, tag);
    return row;
  });
}

// The older review lists (attempt history detail, inline review card): per blank, the learner's
// text and that blank's accepted answers, in the fill_blank row style.
function multiBlankAnswerRows(result, blanks = null) {
  const selected = result.selected_answers || [];
  return (result.correct_answers || []).flatMap((answer, index) => {
    const accepted = blanks?.[index]?.accepted_answers || [answer];
    const text = String(selected[index] || "").trim();
    const isCorrect = Boolean(text) && accepted.map(normalizeBlankAnswer).includes(normalizeBlankAnswer(text));
    return fillBlankReviewRows(text, accepted, isCorrect, "review-answer-option");
  });
}

// Written answers (fill_blank / short_answer): a plain text field. Typing only updates local state, the answered count and the
// navigator (no full re-render, so focus and caret stay put) and autosaves like any other answer;
// a blank/whitespace-only field counts as unanswered.
function createQuizPlayerFillBlank(question, value) {
  const wrapper = document.createElement("label");
  wrapper.className = "quiz-player-fill-blank";
  const caption = document.createElement("span");
  caption.className = "quiz-player-fill-caption";
  const shortAnswer = question.question_type === "short_answer";
  caption.textContent = shortAnswer ? "Type your answer" : "Fill in the blank";
  const input = document.createElement("input");
  input.type = "text";
  input.id = "quiz-player-fill-input";
  input.className = "quiz-player-fill-input";
  input.maxLength = shortAnswer ? 1000 : 200;
  input.autocomplete = "off";
  input.spellcheck = false;
  input.placeholder = "Type your answer";
  input.value = typeof value === "string" ? value : "";
  input.addEventListener("input", () => updateQuizPlayerFillBlank(question, input.value));
  wrapper.append(caption, input);
  return wrapper;
}

function updateQuizPlayerFillBlank(question, value) {
  const key = String(question.id);
  if (value.trim()) quizAnswers[key] = value;
  else delete quizAnswers[key];
  document.getElementById("quiz-player-answered-count").textContent = `${Object.keys(quizAnswers).length} answered`;
  renderQuizPlayerNav();
  scheduleQuizAutosave();
}

// Review rows for a fill_blank result: the learner's text and the stored accepted answer(s).
function fillBlankReviewRows(selectedText, correctAnswers, isCorrect, rowClass = "quiz-review-option") {
  const rows = [];
  const row = (label, text, classes) => {
    const element = document.createElement("div");
    element.className = [rowClass, "is-fill-blank", ...classes].join(" ");
    const tag = document.createElement("span");
    tag.className = `${rowClass}-tag`;
    tag.textContent = label;
    const body = document.createElement("span");
    body.className = `${rowClass}-label`;
    body.textContent = text;
    element.append(tag, body);
    rows.push(element);
  };
  row("Your answer", selectedText || "No answer", selectedText ? ["is-selected", isCorrect ? "is-correct" : "is-wrong"] : []);
  const [canonical, ...alternatives] = correctAnswers;
  row("Correct answer", alternatives.length ? `${canonical} (also accepted: ${alternatives.join(", ")})` : (canonical || ""), ["is-correct"]);
  return rows;
}

// Self-check (flashcard short answers too long for an exact match): after comparing their answer with
// the flashcard answer, the learner marks it; the backend updates the saved attempt and its score.
function createSelfCheckControls(item) {
  const wrapper = document.createElement("div");
  wrapper.className = "quiz-review-self-check";
  const note = document.createElement("span");
  note.textContent = "Compare with the flashcard answer and mark your own result:";
  wrapper.appendChild(note);
  [["I got it right", true], ["I missed it", false]].forEach(([label, value]) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `secondary-button quiz-self-check-${value ? "right" : "missed"}`;
    button.textContent = label;
    button.disabled = item.isCorrect === value;
    button.addEventListener("click", () => markSelfCheckAnswer(item, value));
    wrapper.appendChild(button);
  });
  return wrapper;
}

async function markSelfCheckAnswer(item, isCorrect) {
  const state = quizResultState;
  if (!state?.result?.attemptId) return;
  try {
    const attempt = await fetchJson(`${QUIZ_HISTORY_API_URL}/${encodeURIComponent(state.result.attemptId)}/self-check`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question_id: Number(item.questionId), is_correct: isCorrect }),
    });
    if (quizResultState !== state) return;
    const quiz = currentQuiz?.quiz_id === attempt.quiz_id ? currentQuiz : (attempt.quiz || null);
    if (currentAttempt?.attempt_id === attempt.attempt_id) currentAttempt = attempt;
    state.result = buildQuizResult(attempt, quiz, { title: state.result.title, difficulty: state.result.difficulty });
    renderQuizReview();
  } catch (error) {
    showToast(error.message || "Could not save your self-check");
  }
}

function selectQuizPlayerAnswer(question, letter, isMultiSelect) {
  const key = String(question.id);
  if (isMultiSelect) {
    const selected = new Set(Array.isArray(quizAnswers[key]) ? quizAnswers[key] : []);
    selected.has(letter) ? selected.delete(letter) : selected.add(letter);
    if (selected.size) quizAnswers[key] = [...selected].sort();
    else delete quizAnswers[key];
  } else {
    quizAnswers[key] = letter;
  }
  renderQuizPlayerQuestion();
  scheduleQuizAutosave();
}

function moveQuizPlayerQuestion(direction) {
  if (!currentQuiz?.questions?.length) return;
  const total = currentQuiz.questions.length;
  quizQuestionIndex = Math.max(0, Math.min(total - 1, quizQuestionIndex + direction));
  renderQuizPlayerQuestion();
  scheduleQuizAutosave();
}

function jumpToQuizPlayerQuestion(index) {
  if (!currentQuiz?.questions?.length || index === quizQuestionIndex) return;
  quizQuestionIndex = Math.max(0, Math.min(currentQuiz.questions.length - 1, index));
  renderQuizPlayerQuestion();
  scheduleQuizAutosave();
}

// ---- Quiz Player: exit ---------------------------------------------------------------------------

// Flushes any pending autosave first so "Your progress is saved" is actually true; if that save
// fails the dialog says so, and Continue Quiz keeps the unsaved local answers intact.
async function handleQuizPlayerExit() {
  if (!currentQuiz?.questions?.length || currentAttempt?.completed) {
    closeQuizPlayerToLibrary();
    return;
  }
  let saveFailed = false;
  try { await flushQuizAutosave(); } catch (error) { saveFailed = true; }
  const answeredCount = Object.keys(quizAnswers).length;
  // Saved progress needs no confirmation: leave at once and say what was kept. Only an unsaved
  // state asks first, so local answers are never lost silently.
  if (!saveFailed) {
    const total = currentQuiz.questions.length;
    closeQuizPlayerToLibrary();
    if (answeredCount) showToast(`Progress saved · ${answeredCount} of ${total} answered`);
    return;
  }
  document.getElementById("quiz-exit-confirm-title").textContent = "Your latest answers are not saved yet";
  document.getElementById("quiz-exit-confirm-detail").textContent =
    `${answeredCount} of ${currentQuiz.questions.length} answered`;
  document.getElementById("quiz-exit-confirm").hidden = false;
}

// ---- Quiz Player: finish ---------------------------------------------------------------------------

function handleQuizPlayerFinish() {
  if (quizSubmitInFlight) return;
  const total = currentQuiz.questions.length;
  const unanswered = total - Object.keys(quizAnswers).length;
  if (unanswered <= 0) {
    submitQuizPlayer();
    return;
  }
  document.getElementById("quiz-finish-confirm-title").textContent =
    `${unanswered} question${unanswered === 1 ? "" : "s"} unanswered`;
  document.getElementById("quiz-finish-confirm").hidden = false;
}

async function submitQuizPlayer() {
  if (quizSubmitInFlight) return;   // no duplicate submissions
  quizSubmitInFlight = true;
  setQuizPlayerFinishBusy(true);
  try {
    // The submission itself carries every local answer, so a pending autosave is dropped and an
    // in-flight one is waited out -- it must not land on the attempt after it is completed.
    if (quizAutosaveTimer) { clearTimeout(quizAutosaveTimer); quizAutosaveTimer = null; }
    quizAutosaveDirty = false;
    if (quizAutosaveInFlight) { try { await quizAutosaveInFlight; } catch (error) { /* submit covers it */ } }
    currentAttempt = await requestQuizSubmission({ allowUnanswered: true });
  } catch (error) {
    // Local answers are untouched -- the learner can simply press Finish Quiz again.
    showToast(error.message || "Could not submit quiz");
    quizSubmitInFlight = false;
    setQuizPlayerFinishBusy(false);
    return;
  }
  // Submitted. Everything below is follow-up work: a failure there never reports the submission as
  // failed and never hides the results.
  try {
    resetQuizAutosave();
    quizQuestionIndex = 0;
    quizAttemptSummary = currentAttempt.attempt_summary;
    // The score is in the submission response: show it at once, then refresh the Library, history
    // and Home figures together (independent reads) behind the results.
    showQuizResults(buildQuizResult(currentAttempt, currentQuiz));
  } catch (error) {
    console.error("Quiz results could not be shown", error);
    showToast("Quiz submitted. Its results are in the Quiz Library.");
  } finally {
    quizSubmitInFlight = false;
    setQuizPlayerFinishBusy(false);
  }
  await Promise.allSettled([loadQuizStatuses().then(updateDifficultyOptions), loadQuizHistory(), loadDashboard()]);
  try { renderQuizHistory(); } catch (error) { console.error("Quiz Library refresh failed after a submission", error); }
  try {
    await plannerAfterQuizSubmission(currentAttempt.planner_completion);
    // Flashcard written practice is not an assessment: it never re-shapes the plan.
    if (!isPracticeQuiz(currentQuiz)) plannerAdaptAfterQuiz(currentQuiz.document_id, currentQuiz);
  } catch (error) {
    console.error("Study plan update failed after a quiz submission", error);
  }
}

function setQuizPlayerFinishBusy(busy) {
  const submitAnyway = document.getElementById("quiz-finish-submit-anyway");
  if (submitAnyway) submitAnyway.disabled = busy;
  const nextButton = document.getElementById("quiz-player-next");
  if (!nextButton || !currentQuiz?.questions?.length || currentAttempt?.completed) return;
  if (quizQuestionIndex !== currentQuiz.questions.length - 1) return;
  nextButton.disabled = busy;
  nextButton.textContent = busy ? "Submitting…" : "Finish Quiz";
}

function renderAssessmentQuiz() {
  if (quizPlayerOpen) {
    renderQuizPlayer();
    return;
  }
  const quizPane = document.querySelector('[data-session-pane="quiz"]');
  const hasQuiz = Boolean(currentQuiz?.questions?.length);
  quizPane?.classList.toggle("quiz-active", hasQuiz);
  quizPane?.classList.toggle("quiz-landing", !hasQuiz);
  updateQuizLandingLayout();
  quizList.innerHTML = "";
  assessmentTitle.textContent = assessmentTitleText(currentQuiz);
  if (!hasQuiz) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "Choose a document, then generate or start its saved quiz.";
    quizList.appendChild(empty);
    updateAssessmentSummary();
    return;
  }

  if (currentAttempt?.completed) {
    renderCompletedQuizReview(quizList, currentAttempt, currentQuiz.questions, {
      back: backToQuizzes,
      retake: resetAssessmentQuiz,
      regenerate: regenerateAssessmentQuiz,
      remove: deleteAssessmentQuiz,
      practice: isPracticeQuiz(currentQuiz),
    });
    updateAssessmentSummary();
    return;
  }

  const attemptSummary = renderAttemptSummary();
  if (attemptSummary) quizList.appendChild(attemptSummary);
  if (currentAttempt?.completed) {
    const reviewHeading = document.createElement("div");
    reviewHeading.className = "quiz-review-heading";
    reviewHeading.innerHTML = `<h3>Review · Attempt ${currentAttempt.attempt_number}</h3><strong>${currentAttempt.score}/${currentAttempt.total} · ${Math.round(currentAttempt.percentage)}%</strong>`;
    const retake = document.createElement("button");
    retake.className = "primary-button";
    retake.type = "button";
    retake.textContent = "Retake Quiz";
    retake.addEventListener("click", resetAssessmentQuiz);
    reviewHeading.appendChild(retake);
    quizList.appendChild(reviewHeading);
    currentQuiz.questions.forEach((question, index) => {
      const result = currentAttempt.question_results.find((item) => Number(item.question_id) === Number(question.id));
      if (result) quizList.appendChild(createAssessmentReviewCard(question, result, index));
    });
    updateAssessmentSummary();
    return;
  }

  quizQuestionIndex = Math.max(0, Math.min(quizQuestionIndex, currentQuiz.questions.length - 1));
  const question = currentQuiz.questions[quizQuestionIndex];
  const card = document.createElement("article");
  card.className = "quiz-question-card";
  const heading = document.createElement("div");
  heading.className = "quiz-question-heading";
  const number = document.createElement("span");
  number.textContent = `Question ${quizQuestionIndex + 1} of ${currentQuiz.questions.length}`;
  const count = document.createElement("small");
  count.textContent = `${Object.keys(quizAnswers).length} answered`;
  heading.append(number, count);
  const questionText = document.createElement("h3");
  questionText.textContent = question.question;
  const isMultiSelect = question.question_type === "multi_select";
  let multiSelectHelper = null;
  if (isMultiSelect) {
    multiSelectHelper = document.createElement("p");
    multiSelectHelper.className = "quiz-multiselect-helper";
    multiSelectHelper.textContent = "Select all that apply.";
  }
  const options = document.createElement("div");
  options.className = "answer-list";
  if (isWrittenQuestion(question)) {
    // Older inline view: a plain text field committed on change (the focused player autosaves per keystroke).
    const field = document.createElement("input");
    field.type = "text";
    field.className = "quiz-player-fill-input";
    field.maxLength = question.question_type === "short_answer" ? 1000 : 200;
    field.placeholder = "Type your answer";
    field.setAttribute("aria-label", "Your answer");
    field.value = typeof quizAnswers[String(question.id)] === "string" ? quizAnswers[String(question.id)] : "";
    field.addEventListener("change", () => {
      if (currentAttempt?.completed) return;
      if (field.value.trim()) quizAnswers[String(question.id)] = field.value.trim();
      else delete quizAnswers[String(question.id)];
      renderAssessmentQuiz();
    });
    options.appendChild(field);
  }
  if (isMatchingQuestion(question)) {
    questionText.textContent = matchingParts(question).instruction;
    options.appendChild(createMatchingBoard(question, quizAnswers[String(question.id)], renderAssessmentQuiz, { readOnly: Boolean(currentAttempt?.completed) }));
  }
  if (isMultiBlankQuestion(question)) {
    questionText.textContent = "Fill in the blanks.";
    options.appendChild(createMultiBlankBoard(question, quizAnswers[String(question.id)], {
      onRender: renderAssessmentQuiz, readOnly: Boolean(currentAttempt?.completed),
    }));
  }
  (isWrittenQuestion(question) || isMatchingQuestion(question) || isMultiBlankQuestion(question) ? [] : question.options).forEach((option) => {
    const button = document.createElement("button");
    button.className = `answer-option ${isMultiSelect ? "answer-option--checkbox" : "answer-option--radio"}`;
    button.type = "button";
    button.setAttribute("role", isMultiSelect ? "checkbox" : "radio");
    const indicator = document.createElement("span");
    indicator.className = "answer-option-indicator";
    indicator.setAttribute("aria-hidden", "true");
    const label = document.createElement("span");
    label.className = "answer-option-label";
    label.textContent = option;
    button.append(indicator, label);
    const letter = option.trim().charAt(0).toUpperCase();
    const selected = quizAnswers[String(question.id)];
    const isSelected = Array.isArray(selected) ? selected.includes(letter) : selected === letter;
    button.classList.toggle("selected", isSelected);
    button.setAttribute("aria-checked", String(isSelected));
    button.addEventListener("click", () => selectAssessmentAnswer(question, option));
    options.appendChild(button);
  });
  const navigator = document.createElement("div");
  navigator.className = "quiz-question-navigator";
  currentQuiz.questions.forEach((item, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = String(index + 1);
    button.className = "quiz-navigator-button";
    button.classList.toggle("current", index === quizQuestionIndex);
    button.classList.toggle("answered", Boolean(quizAnswers[String(item.id)]));
    button.addEventListener("click", () => { quizQuestionIndex = index; renderAssessmentQuiz(); });
    navigator.appendChild(button);
  });
  const navigation = document.createElement("div");
  navigation.className = "quiz-navigation";
  const previous = document.createElement("button");
  previous.className = "secondary-button quiz-nav-button";
  previous.type = "button";
  previous.textContent = "Previous";
  previous.disabled = quizQuestionIndex === 0;
  previous.addEventListener("click", () => moveQuizQuestion(-1));
  const next = document.createElement("button");
  next.className = "secondary-button quiz-nav-button";
  next.type = "button";
  next.textContent = "Next";
  next.disabled = quizQuestionIndex === currentQuiz.questions.length - 1;
  next.addEventListener("click", () => moveQuizQuestion(1));
  const check = document.createElement("button");
  check.className = "primary-button quiz-check-button";
  check.type = "button";
  check.textContent = "Check Answers";
  check.disabled = Object.keys(quizAnswers).length !== currentQuiz.questions.length;
  check.addEventListener("click", submitAssessmentQuiz);
  navigation.append(previous, next, check);
  card.append(heading, questionText, ...(multiSelectHelper ? [multiSelectHelper] : []), options, navigator, navigation);
  quizList.appendChild(card);
  updateAssessmentSummary();
}

function selectAssessmentAnswer(question, option) {
  if (currentAttempt?.completed) return;
  const key = String(question.id);
  const letter = option.trim().charAt(0).toUpperCase();
  if (question.question_type === "multi_select") {
    const selected = new Set(Array.isArray(quizAnswers[key]) ? quizAnswers[key] : []);
    selected.has(letter) ? selected.delete(letter) : selected.add(letter);
    if (selected.size) quizAnswers[key] = [...selected].sort();
    else delete quizAnswers[key];
  } else {
    quizAnswers[key] = letter;
  }
  renderAssessmentQuiz();
}

async function submitAssessmentQuiz(event) {
  const button = event?.currentTarget;
  if (Object.keys(quizAnswers).length !== currentQuiz.questions.length) return;
  if (button) { button.disabled = true; button.textContent = "Checking..."; }
  try {
    currentAttempt = await requestQuizSubmission();
    quizQuestionIndex = 0;
    quizAttemptSummary = currentAttempt.attempt_summary;
    await loadQuizHistory();
    await loadDashboard();
    renderAssessmentQuiz();
    showToast(`Attempt ${currentAttempt.attempt_number}: ${currentAttempt.score}/${currentAttempt.total}`);
    await plannerAfterQuizSubmission(currentAttempt.planner_completion);
    if (!isPracticeQuiz(currentQuiz)) plannerAdaptAfterQuiz(currentQuiz.document_id, currentQuiz);
  } catch (error) {
    renderAssessmentQuiz();
    showToast(error.message || "Could not submit quiz");
  }
}

// Retake: the same questions from a clean attempt, locally AND on the server. Any earlier save of
// this quiz (debounced, in flight, or detached on exit) settles first so it can never land after
// the reset; then this exact quiz_id's in-progress attempt is cleared server-side (completed
// attempts/history are kept). Local state is reset only once the server reset succeeded.
async function resetAssessmentQuiz() {
  if (!currentQuiz?.questions?.length) return;
  if (quizAutosaveTimer || quizAutosaveDirty) {
    try { await flushQuizAutosave(); } catch (error) { /* the reset below discards it anyway */ }
  }
  if (quizDetachedSave) await quizDetachedSave;
  while (quizAutosaveInFlight) {
    try { await quizAutosaveInFlight; } catch (error) { /* the reset below discards it anyway */ }
  }
  try {
    await requestQuizProgressReset();
  } catch (error) {
    showToast(error.message || "Could not reset quiz progress");
    return;
  }
  resetQuizAutosave();
  currentAttempt = null;
  quizAnswers = {};
  quizExplanations = {};
  quizQuestionIndex = 0;
  renderAssessmentQuiz();
  showToast("Retake started with the same questions");
}

function updateQuizLandingLayout() {
  const pane = document.querySelector('[data-session-pane="quiz"]');
  if (!pane) return;
  ensureQuizQuestionCountSelect();
  let header = pane.querySelector(".quiz-landing-header");
  if (!header) {
    header = document.createElement("div");
    header.className = "quiz-landing-header";
    header.innerHTML = '<div><h2>Quiz</h2><p>Test your knowledge and track your progress</p></div>';
    const create = document.createElement("button");
    create.className = "primary-button";
    create.type = "button";
    create.textContent = "+ New Quiz";
    // Temporary: reuses the existing creation dialog/flow. A dedicated New Quiz modal is a
    // separate, later piece of work.
    create.addEventListener("click", openQuizCreateDialog);
    header.appendChild(create);
    pane.insertBefore(header, pane.firstChild);
  }
  header.hidden = Boolean(currentQuiz?.questions?.length);
  const historyTitle = pane.querySelector(".quiz-history-panel h2");
  if (historyTitle) historyTitle.textContent = "Quiz Library";
  const createDialogOpen = Boolean(quizCreateDialog?.classList.contains("open"));
  if (assessmentControl) {
    assessmentControl.hidden = !currentQuiz?.questions?.length && !createDialogOpen;
  }
}

// The question-count select is part of the quiz form whenever it is shown (also next to a saved
// quiz, where "Regenerate Quiz" reads it), so it is built once with the screen, not with the dialog.
function ensureQuizQuestionCountSelect() {
  if (quizQuestionCountSelect || !generateQuizButton) return;
  const label = document.createElement("label");
  label.id = "quiz-question-count-field";
  const caption = document.createElement("span");
  caption.textContent = "Number of questions";
  // "auto" (default): the backend sizes the quiz from the document and its flashcards. "custom": the
  // learner's TOTAL number of questions across every type (#quiz-question-count-input).
  quizQuestionCountSelect = document.createElement("select");
  quizQuestionCountSelect.id = "quiz-question-count-select";
  quizQuestionCountSelect.className = "visually-hidden";
  [["auto", "AI Auto"], ["custom", "Custom"]].forEach(([value, text]) => {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = text;
    option.selected = value === "auto";
    quizQuestionCountSelect.appendChild(option);
  });
  const segmented = document.createElement("div");
  segmented.className = "quiz-segmented";
  segmented.id = "quiz-count-segmented";
  segmented.setAttribute("role", "radiogroup");
  segmented.setAttribute("aria-label", "Number of questions");
  quizQuestionCountInput = document.createElement("input");
  quizQuestionCountInput.type = "number";
  quizQuestionCountInput.id = "quiz-question-count-input";
  quizQuestionCountInput.className = "quiz-question-count-input";
  quizQuestionCountInput.min = String(QUIZ_CUSTOM_MIN_QUESTIONS);
  quizQuestionCountInput.max = String(QUIZ_CUSTOM_MAX_QUESTIONS);
  quizQuestionCountInput.step = "1";
  quizQuestionCountInput.value = "20";
  quizQuestionCountInput.setAttribute("aria-label", "Total number of questions");
  const hint = document.createElement("small");
  hint.id = "quiz-question-count-hint";
  hint.className = "quiz-question-count-hint";
  // Changing the settings never changes a saved quiz: only the "saved" marks and the hint update.
  const settingsChanged = () => {
    updateDifficultyOptions();
    renderQuizCountSegments();
    if (currentQuiz?.questions?.length) assessmentTitle.textContent = assessmentTitleText(currentQuiz);
  };
  quizQuestionCountSelect.addEventListener("change", settingsChanged);
  quizQuestionCountInput.addEventListener("change", () => {
    quizQuestionCountInput.value = String(selectedQuestionCount() ?? QUIZ_CUSTOM_MIN_QUESTIONS);   // clamp what was typed
    settingsChanged();
  });
  label.append(caption, quizQuestionCountSelect, segmented, quizQuestionCountInput, hint);
  generateQuizButton.before(label);
  quizQuestionCountField = label;
  renderQuizCountSegments();
}

// The Create Quiz sheet's visible Question count control: AI Auto / Custom buttons mirroring the
// real (visually hidden) #quiz-question-count-select, and the total field shown for Custom only.
function renderQuizCountSegments() {
  const container = document.getElementById("quiz-count-segmented");
  if (!container || !quizQuestionCountSelect) return;
  container.innerHTML = "";
  const custom = quizQuestionCountSelect.value === "custom";
  if (quizQuestionCountInput) quizQuestionCountInput.hidden = !custom;
  const hint = document.getElementById("quiz-question-count-hint");
  if (hint) {
    hint.textContent = custom
      ? `Total questions (${QUIZ_CUSTOM_MIN_QUESTIONS}–${QUIZ_CUSTOM_MAX_QUESTIONS}) across Multiple Choice, Fill in the Blanks and Matching. A matching activity counts as one question.`
      : "The quiz size is chosen from the document’s content and flashcards.";
  }
  Array.from(quizQuestionCountSelect.options).forEach((option) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "quiz-segmented-option";
    button.dataset.value = option.value;
    button.textContent = option.textContent;
    button.setAttribute("role", "radio");
    const selected = option.value === quizQuestionCountSelect.value;
    button.setAttribute("aria-checked", String(selected));
    button.classList.toggle("active", selected);
    button.addEventListener("click", () => {
      if (quizQuestionCountSelect.value === option.value) return;
      quizQuestionCountSelect.value = option.value;
      renderQuizCountSegments();
      quizQuestionCountSelect.dispatchEvent(new Event("change", { bubbles: true }));
    });
    container.appendChild(button);
  });
}

// Keeps the friendly failure text as the only thing shown by default; whatever the backend sent is
// still reachable through the collapsed "Technical details" toggle, never as the primary line.
function showQuizSheetError(message) {
  const container = document.getElementById("quiz-sheet-error");
  if (!container) return;
  const messageElement = document.getElementById("quiz-sheet-error-message");
  const technicalElement = document.getElementById("quiz-sheet-error-technical");
  if (messageElement) messageElement.textContent = "Couldn't create the quiz. Please try again or switch models.";
  if (technicalElement) technicalElement.textContent = message || "Unknown error.";
  container.hidden = false;
}

function hideQuizSheetError() {
  const container = document.getElementById("quiz-sheet-error");
  if (container) container.hidden = true;
}

// isGenerating toggles the in-sheet "Generating…" indicator, disables Cancel (so a mid-generation
// click can never discard the request), and gates duplicate-submission/close-while-generating via
// quizGenerationInFlight.
function setQuizSheetGenerating(isGenerating) {
  quizGenerationInFlight = isGenerating;
  const generating = document.getElementById("quiz-sheet-generating");
  if (generating) generating.hidden = !isGenerating;
  const cancelButton = quizCreateDialog?.querySelector(".quiz-dialog-cancel");
  if (cancelButton) cancelButton.disabled = isGenerating;
}

function openQuizCreateDialog() {
  if (!assessmentControl) return;
  if (quizNameInput) quizNameInput.value = "";
  hideQuizSheetError();
  setQuizSheetGenerating(false);
  ensureQuizQuestionCountSelect();
  renderQuizDifficultySegments();
  renderQuizCountSegments();
  renderQuizSheetModelSummary();
  renderQuizFlashcardRequirement();
  // Flashcards may have been generated since the statuses were read: check again.
  loadQuizStatuses().then(renderQuizFlashcardRequirement);
  if (!quizCreateDialog) {
    quizCreateDialog = document.createElement("div");
    quizCreateDialog.className = "quiz-create-dialog";
    quizCreateDialog.innerHTML = '<div class="quiz-create-dialog-card" role="dialog" aria-modal="true" aria-labelledby="quiz-create-title"><div class="quiz-dialog-heading"><div><h2 id="quiz-create-title">Create a Quiz</h2><p>Each quiz covers the whole document and mixes Multiple Choice, Fill in the Blanks and Matching questions.</p></div><button class="text-button quiz-dialog-cancel" type="button">Cancel</button></div><div class="quiz-dialog-fields"></div></div>';
    quizCreateDialog.querySelector(".quiz-dialog-cancel").addEventListener("click", () => closeQuizCreateDialog());
    quizCreateDialog.addEventListener("click", (event) => { if (event.target === quizCreateDialog) closeQuizCreateDialog(); });
    document.body.appendChild(quizCreateDialog);
  }
  quizCreateDialog.classList.add("open");
  quizCreateDialog.querySelector(".quiz-dialog-fields").appendChild(assessmentControl);
  assessmentControl.hidden = false;
}

// Cancel / backdrop click / Escape all funnel through here: while a generation is in flight this is
// a safe no-op (never interrupts the request); otherwise it closes with no side effects -- nothing
// is sent, nothing already entered is discarded beyond the dialog simply closing.
function closeQuizCreateDialog(options = {}) {
  const force = Boolean(options && options.force);
  if (quizGenerationInFlight && !force) return;
  if (!quizCreateDialog || !assessmentControl) return;
  const shell = document.querySelector('[data-session-pane="quiz"] .assessment-shell');
  shell?.insertBefore(assessmentControl, shell.firstChild);
  assessmentControl.hidden = true;
  quizCreateDialog.classList.remove("open");
}
