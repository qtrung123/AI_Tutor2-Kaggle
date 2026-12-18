"""Real-browser tests for the Create Quiz sheet/modal (frontend/app.js in headless Chrome against a
mocked API). Covers only the Create Quiz sheet UX: entry points, fields, the Study Session model
summary (never a second model picker), safe dismissal, duplicate-submission blocking, in-sheet
generating/error states, and that success never auto-starts the Quiz Player. Does not touch the
quiz player itself or Flashcards/Summary/Overview/Sidebar.

Skipped when Chrome is not installed (set CHROME_PATH to point at it). No backend, no Ollama, no
network.
"""

import html
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

FRONTEND = Path(__file__).parents[1] / "frontend"


def find_chrome():
    candidates = [os.environ.get("CHROME_PATH"), shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chrome"),
                  r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                  r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"]
    return next((path for path in candidates if path and Path(path).exists()), None)


MOCK = r"""
window.APP_CONFIG = { API_BASE_URL: "" };
window.__calls = [];
window.__prepareHold = null;      // when set, /api/models/*/prepare waits for it
window.__generateHold = null;     // when set, POST /api/quiz/generate waits for it
window.__generateStatus = "complete";   // "complete" | "partial" | "fail" | "lost" | "network"
window.__lostOutcome = "completed";     // with "lost": what the backend's generation record ends as
window.__generationRecords = {};        // client_request_id -> {polls, final}, read by GET /api/quiz/generation/{id}
window.__statusPolls = 0;
window.__libraryVariants = [];    // stateful: reflects what "success closes sheet, refreshes Library,
                                   // new quiz appears at the top" actually needs to observe
const json = (data, status = 200) => new Response(JSON.stringify(data), {status, headers: {"Content-Type": "application/json"}});
window.fetch = async (input, init = {}) => {
  const url = typeof input === "string" ? input : input.url;
  const method = (init.method || "GET").toUpperCase();
  window.__calls.push(method + " " + url);
  const u = new URL(url, "http://x");
  const p = u.pathname;
  if (p === "/api/auth/me") return json({id: "u1", display_name: "Tester", email: "t@example.com", role: "user"});
  if (p === "/api/models") return json({models: [
    {id: "qwen-2.5-7b", label: "Qwen 2.5 7B", default: true, ready: false},
    {id: "gemma3-12b", label: "Gemma 3 12B", default: false, ready: true}]});
  if (p.startsWith("/api/models/") && p.endsWith("/prepare")) {
    if (window.__prepareHold) await window.__prepareHold;
    return json({status: "ready", ready: true});
  }
  if (p === "/api/documents") return json([{id: "lecture.pdf", title: "Lecture", chunks: 12}]);
  if (p === "/api/quizzes") {
    // flashcard_count is the requested model's own (window.__flashcardsByModel overrides per model).
    const model = u.searchParams.get("model_id");
    (window.__quizzesModelIds = window.__quizzesModelIds || []).push(model);
    const count = (window.__flashcardsByModel || {})[model] ?? window.__flashcardCount ?? 10;
    return json([{document_id: "lecture.pdf", title: "Lecture", chunks: 12, has_quiz: window.__libraryVariants.length > 0,
      flashcard_count: count, variants: window.__libraryVariants}]);
  }
  if (p === "/api/quiz-history") return json([]);
  if (p === "/api/quiz/lecture.pdf" && method === "GET") return json({document_id: "lecture.pdf", difficulty: u.searchParams.get("difficulty"), topic_id: u.searchParams.get("topic_id"), quiz: null, latest_attempt: null, attempt_summary: null});
  if (p.startsWith("/api/quiz/generation/") && method === "GET") {
    const id = decodeURIComponent(p.split("/").pop());
    const record = window.__generationRecords[id];
    window.__statusPolls += 1;
    if (!record) return json({client_request_id: id, status: "unknown"});
    if (record.polls++ === 0) return json({client_request_id: id, status: "running"});   // still generating at first
    return json({client_request_id: id, ...record.final});
  }
  if (p === "/api/quiz/generate" && method === "POST") {
    if (window.__generateHold) await window.__generateHold;
    const body = JSON.parse(init.body);
    window.__lastGenerateBody = body;
    if (window.__generateStatus === "fail") {
      return json({detail: "prediction aborted, token repeat limit reached (raw ollama text)"}, 500);
    }
    if (window.__generateStatus === "network") throw new TypeError("Failed to fetch");   // never reached the backend
    if (window.__generateStatus === "lost" && window.__lostOutcome === "failed") {
      // The backend failed for real after Cloudflare had already given up on the request.
      window.__generationRecords[body.client_request_id] = {polls: 0, final: {status: "failed", status_code: 422,
        detail: {code: "quiz_v2_generation_failed", message: "Only 3 grounded questions could be written."}}};
      return new Response("<html>error code: 524</html>", {status: 524, headers: {"Content-Type": "text/html"}});
    }
    const total = window.__generateStatus === "partial" ? 8 : (body.question_count ?? 18);   // null = AI Auto
    const quizId = "q-" + window.__calls.length;
    window.__libraryVariants.unshift({
      quiz_id: quizId, title: body.quiz_name, topic_id: "document", topic_name: "", difficulty: body.difficulty,
      question_count: total, requested_count: body.question_count,
      status: window.__generateStatus === "partial" ? "partial" : "complete",
      model_id: body.model_id, model_name: body.model_id, assessment_scope: body.assessment_scope,
      created_at: "2026-01-01T00:00:00Z", updated_at: "2026-01-01T00:00:00Z",
      progress_status: "not_started", answered: 0, total: total, score: null, percentage: null,
    });
    const saved = {
      document_id: body.document_id, quiz_id: quizId, document_hash: "h", title: body.quiz_name,
      question_count: total, requested_count: body.question_count, actual_count: total,
      status: window.__generateStatus === "partial" ? "partial" : "complete",
      difficulty: body.difficulty, topic_id: "document", topic_name: "", assessment_scope: body.assessment_scope,
      assessment_plan: {}, generation_model: {model_id: body.model_id, name: body.model_id, quantization: "Q4_K_M"},
      created_at: "2026-01-01T00:00:00Z",
      questions: Array.from({length: total}, (_, i) => ({id: i + 1, question: "Q" + (i + 1), options: ["A. a", "B. b", "C. c", "D. d"],
        correct_answer: "A", question_type: "single_choice", topic_id: "document", topic_name: "", difficulty: body.difficulty,
        explanation: "e", source_chunk_ids: []})),
    };
    if (window.__generateStatus === "lost") {
      // Saved by the backend, but Cloudflare ended the proxied request first (HTTP 524, HTML body).
      window.__generationRecords[body.client_request_id] = {polls: 0, final: {status: "completed", quiz: saved}};
      return new Response("<html>error code: 524</html>", {status: 524, headers: {"Content-Type": "text/html"}});
    }
    return json(saved);
  }
  if (p.startsWith("/api/summary/lecture.pdf")) return json({status: "not_generated"});
  if (p.startsWith("/api/flashcards/lecture.pdf")) return json({status: "not_generated", cards: []});
  if (p === "/api/conversations" && method === "POST") return json({id: "c1", title: "New conversation", document_id: "lecture.pdf", document_ids: ["lecture.pdf"], messages: []});
  if (p.startsWith("/api/conversations/")) return json({id: "c1", title: "t", document_id: "lecture.pdf", document_ids: ["lecture.pdf"], messages: []});
  if (p === "/api/conversations") return json([]);
  if (p === "/api/dashboard") return json({materials: [], summary: {}});
  if (p === "/api/sources") return json([]);
  return json([]);
};
"""

DRIVER = r"""
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const out = {errors: []};
window.addEventListener("error", (e) => out.errors.push(String(e.message)));
window.addEventListener("unhandledrejection", (e) => out.errors.push("rejection: " + String(e.reason && e.reason.message || e.reason)));
const dialogOpen = () => Boolean(document.querySelector(".quiz-create-dialog")?.classList.contains("open"));
const generateCalls = () => window.__calls.filter((c) => c.startsWith("POST /api/quiz/generate"));
(async () => {
  await sleep(1500);
  await openStudySession("lecture.pdf", "quiz");
  await sleep(300);

  // 1) Quiz Library remains the default view; the sheet is closed.
  out.landing = {
    dialogOpen: dialogOpen(), headerVisible: !document.querySelector(".quiz-landing-header")?.hidden,
    isLanding: document.querySelector('[data-session-pane="quiz"]').classList.contains("quiz-landing"),
    emptyCreateButton: Boolean(document.querySelector(".quiz-empty-create-button")),
    // Once the models are known the statuses are (re-)read for the selected model.
    statusModelAfterStartup: (window.__quizzesModelIds || []).slice(-1)[0],
  };

  // 2) "+ New Quiz" opens the sheet with the expected fields.
  document.querySelector(".quiz-landing-header button").click();
  await sleep(200);
  out.opened = {
    dialogOpen: dialogOpen(),
    hasNameInput: Boolean(quizNameInput), nameValue: quizNameInput.value,
    scopeDisabled: document.getElementById("quiz-scope-select").disabled,
    scopeText: document.getElementById("quiz-scope-select").options[0].text,
    difficultyOptions: [...document.querySelectorAll("#quiz-difficulty-segmented .quiz-segmented-option")].map((b) => b.textContent),
    countOptions: [...document.querySelectorAll("#quiz-count-segmented .quiz-segmented-option")].map((b) => b.textContent),
    countDefault: document.querySelector("#quiz-count-segmented .quiz-segmented-option.active")?.textContent,
    customInputHidden: document.getElementById("quiz-question-count-input")?.hidden,
    flashcardsRequiredHidden: document.getElementById("quiz-flashcards-required")?.hidden,
    noSecondModelSelect: document.querySelectorAll(".quiz-dialog-fields select:not(.visually-hidden):not(#quiz-scope-select)").length,
    modelName: document.querySelector(".quiz-sheet-model-name")?.textContent,
    modelHint: document.querySelector(".quiz-sheet-model-hint")?.textContent,
  };

  // 3) Cancel closes the sheet with no side effects.
  const callsBeforeCancel = window.__calls.length;
  document.querySelector(".quiz-dialog-cancel").click();
  await sleep(100);
  out.afterCancel = { dialogOpen: dialogOpen(), newCalls: window.__calls.length - callsBeforeCancel };

  // 4) Reopen; Generate is disabled while the model is preparing, and the model badge says so.
  document.querySelector(".quiz-landing-header button").click();
  await sleep(100);
  quizNameInput.value = "Midterm";
  // Pick non-default Difficulty/Question count via the segmented buttons, to prove the sheet
  // submits what was actually selected, not just the defaults.
  [...document.querySelectorAll("#quiz-difficulty-segmented .quiz-segmented-option")].find((b) => b.textContent === "Medium").click();
  [...document.querySelectorAll("#quiz-count-segmented .quiz-segmented-option")].find((b) => b.textContent === "Custom").click();
  out.customInputVisible = !document.getElementById("quiz-question-count-input").hidden;
  document.getElementById("quiz-question-count-input").value = "15";
  document.getElementById("quiz-question-count-input").dispatchEvent(new Event("change", {bubbles: true}));
  // The bootstrap's own silent "prime the selected model" call already marked it ready before
  // __prepareHold existed, so force it back to not-ready to make this prepare call actually hit
  // the network (same technique as the Flashcards/Summary generation-state tests).
  const qwenModel = generationModels.find((m) => m.id === "qwen-2.5-7b");
  if (qwenModel) qwenModel.ready = false;
  let releasePrepare; window.__prepareHold = new Promise((resolve) => { releasePrepare = resolve; });
  let releaseGenerate; window.__generateHold = new Promise((resolve) => { releaseGenerate = resolve; });
  const genButton = document.getElementById("generate-quiz-button");
  // Call the handler directly (exactly what a real click invokes) so the duplicate-submission
  // guard below is exercised regardless of whether the disabled attribute alone would also have
  // blocked a second real click.
  const firstCall = generateAssessmentQuiz();
  await sleep(150);
  out.preparing = {
    generateDisabled: genButton.disabled, badgeText: document.getElementById("quiz-sheet-model-badge").textContent,
    badgeHidden: document.getElementById("quiz-sheet-model-badge").hidden,
    generatingIndicatorHiddenDuringPrepare: document.getElementById("quiz-sheet-generating").hidden,
  };

  // 5) A duplicate invocation while preparing/generating (what a rapid double-click would trigger)
  // must not send a second request.
  const duplicateCall = generateAssessmentQuiz();
  releasePrepare();
  await sleep(150);
  out.generating = {
    generateDisabled: genButton.disabled, cancelDisabled: document.querySelector(".quiz-dialog-cancel").disabled,
    generatingIndicatorVisible: !document.getElementById("quiz-sheet-generating").hidden,
    generateCallsWhileHeld: generateCalls().length,
  };
  // Cancel/backdrop/Escape must be a no-op while generating.
  document.querySelector(".quiz-dialog-cancel").click();
  document.dispatchEvent(new KeyboardEvent("keydown", {key: "Escape"}));
  await sleep(50);
  out.blockedWhileGenerating = { dialogOpen: dialogOpen() };

  releaseGenerate(); await Promise.all([firstCall, duplicateCall]); await sleep(300);
  out.afterSuccess = {
    dialogOpen: dialogOpen(), generateCalls: generateCalls().length,
    requestBody: window.__lastGenerateBody,
    isLanding: document.querySelector('[data-session-pane="quiz"]').classList.contains("quiz-landing"),
    playerHasQuiz: Boolean(currentQuiz), toast: document.getElementById("toast").textContent,
    libraryCardCount: document.querySelectorAll("#quiz-history-list .quiz-history-card").length,
  };

  // 6) Partial generation is treated as success (sheet closes, subtle message, no error state).
  window.__generateStatus = "partial";
  document.querySelector(".quiz-landing-header button").click(); await sleep(100);
  quizNameInput.value = "Partial Quiz";
  document.getElementById("generate-quiz-button").click();
  await sleep(300);
  out.afterPartial = {
    dialogOpen: dialogOpen(), toast: document.getElementById("toast").textContent,
    errorVisible: !document.getElementById("quiz-sheet-error").hidden,
  };

  // 7) A generation failure shows a friendly, retryable, in-sheet error -- never the raw text as
  // the primary message -- and the sheet stays open.
  window.__generateStatus = "fail";
  document.querySelector(".quiz-landing-header button").click(); await sleep(100);
  quizNameInput.value = "Failing Quiz";
  document.getElementById("generate-quiz-button").click();
  await sleep(300);
  out.afterFailure = {
    dialogOpen: dialogOpen(), errorVisible: !document.getElementById("quiz-sheet-error").hidden,
    message: document.getElementById("quiz-sheet-error-message").textContent,
    technical: document.getElementById("quiz-sheet-error-technical").textContent,
    hasRetryButton: Boolean(document.getElementById("quiz-sheet-retry-button")),
  };

  // Retry (now succeeding) recovers and closes the sheet.
  window.__generateStatus = "complete";
  const callsBeforeRetry = generateCalls().length;
  document.getElementById("quiz-sheet-retry-button").click();
  await sleep(300);
  out.afterRetry = { dialogOpen: dialogOpen(), newGenerateCalls: generateCalls().length - callsBeforeRetry };

  // 8) AI Auto sends no count (the backend sizes the quiz); a Custom total is clamped to 5-40.
  document.querySelector(".quiz-landing-header button").click(); await sleep(100);
  const countInput = document.getElementById("quiz-question-count-input");
  countInput.value = "99"; countInput.dispatchEvent(new Event("change", {bubbles: true}));
  out.clamped = countInput.value;
  [...document.querySelectorAll("#quiz-count-segmented .quiz-segmented-option")].find((b) => b.textContent === "AI Auto").click();
  quizNameInput.value = "Auto Quiz";
  document.getElementById("generate-quiz-button").click();
  await sleep(300);
  out.autoRequest = { questionCount: window.__lastGenerateBody.question_count, toast: document.getElementById("toast").textContent };

  // 10) A lost response (Cloudflare 524 after ~100 s) while the backend keeps generating and saves the
  // quiz: the sheet stays in its Generating state, asks the backend for the outcome, and then succeeds
  // exactly as a normal response would -- one POST, never a duplicate, never an error. Gemma here.
  await setSelectedModel("gemma3-12b"); await sleep(200);
  window.__generateStatus = "lost"; window.__lostOutcome = "completed";
  document.querySelector(".quiz-landing-header button").click(); await sleep(100);
  quizNameInput.value = "Gemma Quiz";
  const callsBeforeLost = generateCalls().length;
  const variantsBeforeLost = window.__libraryVariants.length;
  const pollsBeforeLost = window.__statusPolls;
  document.getElementById("generate-quiz-button").click();
  await sleep(300);
  out.lostPending = {
    dialogOpen: dialogOpen(), generatingVisible: !document.getElementById("quiz-sheet-generating").hidden,
    errorVisible: !document.getElementById("quiz-sheet-error").hidden, polls: window.__statusPolls - pollsBeforeLost,
  };
  await sleep(6000);
  out.lostRecovered = {
    dialogOpen: dialogOpen(), errorVisible: !document.getElementById("quiz-sheet-error").hidden,
    toast: document.getElementById("toast").textContent, modelId: window.__lastGenerateBody.model_id,
    clientRequestId: window.__lastGenerateBody.client_request_id,
    newGenerateCalls: generateCalls().length - callsBeforeLost,
    newSavedQuizzes: window.__libraryVariants.length - variantsBeforeLost,
    generatingVisible: !document.getElementById("quiz-sheet-generating").hidden,
  };

  // 11) Lost response, but the backend's generation then failed for real: its own message is shown.
  window.__lostOutcome = "failed";
  document.querySelector(".quiz-landing-header button").click(); await sleep(100);
  quizNameInput.value = "Lost Failing Quiz";
  document.getElementById("generate-quiz-button").click();
  await sleep(6500);
  out.lostFailed = {
    dialogOpen: dialogOpen(), errorVisible: !document.getElementById("quiz-sheet-error").hidden,
    message: document.getElementById("quiz-sheet-error-message").textContent,
    technical: document.getElementById("quiz-sheet-error-technical").textContent,
  };

  // 12) A network error the backend never saw (its record is unknown) is a failure; Retry sends a new request.
  window.__generateStatus = "network";
  const callsBeforeNetwork = generateCalls().length;
  document.getElementById("quiz-sheet-retry-button").click();
  await sleep(500);
  out.networkFailure = {
    dialogOpen: dialogOpen(), errorVisible: !document.getElementById("quiz-sheet-error").hidden,
    technical: document.getElementById("quiz-sheet-error-technical").textContent,
    newGenerateCalls: generateCalls().length - callsBeforeNetwork,
  };
  window.__generateStatus = "complete";
  document.getElementById("quiz-sheet-retry-button").click();
  await sleep(300);
  out.networkRetry = { dialogOpen: dialogOpen(), newGenerateCalls: generateCalls().length - callsBeforeNetwork };
  await setSelectedModel("qwen-2.5-7b"); await sleep(200);

  // 13) Flashcards are per model: Qwen has some, Gemma has none. With Gemma selected the sheet asks
  // for Gemma's own flashcards and sends nothing; switching back to Qwen unlocks Generate again.
  window.__flashcardsByModel = {"gemma3-12b": 0};
  await setSelectedModel("gemma3-12b"); await sleep(300);
  const callsBeforeGemma = generateCalls().length;
  document.querySelector(".quiz-landing-header button").click(); await sleep(300);
  quizNameInput.value = "Gemma Without Cards";
  await generateAssessmentQuiz();
  out.gemmaWithoutCards = {
    panelVisible: !document.getElementById("quiz-flashcards-required").hidden,
    text: document.getElementById("quiz-flashcards-required").textContent,
    generateDisabled: document.getElementById("generate-quiz-button").disabled,
    newGenerateCalls: generateCalls().length - callsBeforeGemma,
    lastStatusModel: window.__quizzesModelIds[window.__quizzesModelIds.length - 1],
  };
  await setSelectedModel("qwen-2.5-7b"); await sleep(300);
  out.backToQwen = {
    panelVisible: !document.getElementById("quiz-flashcards-required").hidden,
    generateDisabled: document.getElementById("generate-quiz-button").disabled,
    lastStatusModel: window.__quizzesModelIds[window.__quizzesModelIds.length - 1],
  };
  document.querySelector(".quiz-dialog-cancel").click(); await sleep(100);
  window.__flashcardsByModel = {};

  // 9) No flashcards: "Create Flashcards first", Generate disabled, nothing sent; the button opens Flashcards.
  window.__flashcardCount = 0;
  const callsBeforeNoCards = generateCalls().length;
  document.querySelector(".quiz-landing-header button").click(); await sleep(200);
  quizNameInput.value = "No Cards";
  await generateAssessmentQuiz();
  out.noFlashcards = {
    panelVisible: !document.getElementById("quiz-flashcards-required").hidden,
    text: document.getElementById("quiz-flashcards-required").textContent,
    generateDisabled: document.getElementById("generate-quiz-button").disabled,
    newGenerateCalls: generateCalls().length - callsBeforeNoCards,
  };
  document.getElementById("quiz-go-to-flashcards").click(); await sleep(200);
  out.wentToFlashcards = { dialogOpen: dialogOpen(), flashcardsPaneVisible: !document.querySelector('[data-session-pane="flashcards"]').hidden };

  const pre = document.createElement("pre"); pre.id = "harness-out"; pre.textContent = JSON.stringify(out); document.body.appendChild(pre);
})().catch((error) => { out.fatal = String(error && error.stack || error); const pre = document.createElement("pre"); pre.id = "harness-out"; pre.textContent = JSON.stringify(out); document.body.appendChild(pre); });
"""


@unittest.skipUnless(find_chrome(), "Chrome is not installed")
class CreateQuizSheetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = Path(tempfile.mkdtemp(prefix="create_quiz_sheet_"))
        cls.addClassCleanup(shutil.rmtree, work, ignore_errors=True)
        for name in ("index.html", "styles.css", "app.js"):
            shutil.copy(FRONTEND / name, work / name)
        shutil.copytree(FRONTEND / "js", work / "js")   # app.js's classic-script modules
        (work / "app-config.js").write_text(MOCK, encoding="utf-8")
        (work / "driver.js").write_text(DRIVER, encoding="utf-8")
        page = (work / "index.html").read_text(encoding="utf-8").replace(
            '<script src="app.js"></script>', '<script src="app.js"></script><script src="driver.js"></script>')
        (work / "index.html").write_text(page, encoding="utf-8")
        result = subprocess.run(
            [find_chrome(), "--headless=new", "--disable-gpu", "--no-sandbox", "--virtual-time-budget=80000", "--dump-dom",
             f"--user-data-dir={work / 'profile'}", (work / "index.html").as_uri()],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
        )
        match = re.search(r'<pre id="harness-out">(.*?)</pre>', result.stdout, re.S)
        if not match:
            raise AssertionError("the page produced no result: " + result.stderr[-1500:])
        cls.out = json.loads(html.unescape(match.group(1)))

    def test_the_app_runs_without_script_errors(self):
        self.assertNotIn("fatal", self.out)
        self.assertEqual(self.out["errors"], [])

    def test_quiz_library_is_the_default_view_with_the_sheet_closed(self):
        landing = self.out["landing"]
        self.assertFalse(landing["dialogOpen"])
        self.assertTrue(landing["headerVisible"])
        self.assertTrue(landing["isLanding"])
        self.assertTrue(landing["emptyCreateButton"])   # empty state also offers a Create Quiz button

    def test_new_quiz_opens_the_sheet_with_the_expected_fields_and_no_second_model_picker(self):
        opened = self.out["opened"]
        self.assertTrue(opened["dialogOpen"])
        self.assertTrue(opened["hasNameInput"])
        self.assertEqual(opened["nameValue"], "")
        self.assertTrue(opened["scopeDisabled"])
        self.assertEqual(opened["scopeText"], "Entire document")
        self.assertEqual(opened["difficultyOptions"], ["Easy", "Medium", "Difficult"])
        self.assertEqual(opened["countOptions"], ["AI Auto", "Custom"])
        self.assertEqual(opened["countDefault"], "AI Auto")
        self.assertTrue(opened["customInputHidden"])
        self.assertTrue(opened["flashcardsRequiredHidden"])
        self.assertTrue(self.out["customInputVisible"])
        self.assertEqual(opened["noSecondModelSelect"], 0)
        self.assertEqual(opened["modelName"], "Qwen 2.5 7B")
        self.assertIn("Study Session selector", opened["modelHint"])

    def test_cancel_closes_the_sheet_with_no_side_effects(self):
        after_cancel = self.out["afterCancel"]
        self.assertFalse(after_cancel["dialogOpen"])
        self.assertEqual(after_cancel["newCalls"], 0)

    def test_generate_is_disabled_and_model_shows_preparing_while_the_model_prepares(self):
        preparing = self.out["preparing"]
        self.assertTrue(preparing["generateDisabled"])
        self.assertIn("Preparing", preparing["badgeText"])
        self.assertFalse(preparing["badgeHidden"])

    def test_duplicate_clicks_never_send_more_than_one_generate_request(self):
        generating = self.out["generating"]
        self.assertTrue(generating["generateDisabled"])
        self.assertTrue(generating["cancelDisabled"])
        self.assertTrue(generating["generatingIndicatorVisible"])
        self.assertEqual(generating["generateCallsWhileHeld"], 1)   # the one real request, still held -- never a second
        blocked = self.out["blockedWhileGenerating"]
        self.assertTrue(blocked["dialogOpen"])   # Cancel/Escape were both no-ops while generating

        after_success = self.out["afterSuccess"]
        self.assertEqual(after_success["generateCalls"], 1)   # exactly one POST despite two overlapping invocations

    def test_generate_submits_the_selected_name_difficulty_count_scope_and_model(self):
        body = self.out["afterSuccess"]["requestBody"]
        self.assertEqual(body["quiz_name"], "Midterm")
        self.assertEqual(body["difficulty"], "medium")
        self.assertEqual(body["question_count"], 15)
        self.assertEqual(body["assessment_scope"], "document")
        self.assertEqual(body["model_id"], "qwen-2.5-7b")
        self.assertTrue(body["regenerate"])   # explicit Generate always creates a new artifact

    def test_success_closes_the_sheet_refreshes_the_library_and_never_auto_starts_the_player(self):
        after_success = self.out["afterSuccess"]
        self.assertFalse(after_success["dialogOpen"])
        self.assertTrue(after_success["isLanding"])
        self.assertFalse(after_success["playerHasQuiz"])
        self.assertEqual(after_success["toast"], "Quiz created with 15 questions")
        self.assertEqual(after_success["libraryCardCount"], 1)

    def test_partial_generation_is_treated_as_success_with_a_subtle_message(self):
        after_partial = self.out["afterPartial"]
        self.assertFalse(after_partial["dialogOpen"])
        self.assertFalse(after_partial["errorVisible"])
        self.assertIn("8 questions", after_partial["toast"])
        self.assertIn("Grounded quality was prioritized", after_partial["toast"])

    def test_failure_shows_a_friendly_retryable_error_never_the_raw_text_as_the_primary_message(self):
        after_failure = self.out["afterFailure"]
        self.assertTrue(after_failure["dialogOpen"])   # the sheet stays open so the user can retry
        self.assertTrue(after_failure["errorVisible"])
        self.assertTrue(after_failure["hasRetryButton"])
        self.assertNotIn("ollama", after_failure["message"].lower())
        self.assertNotIn("token repeat limit", after_failure["message"])
        self.assertIn("try again or switch models", after_failure["message"].lower())
        self.assertIn("token repeat limit", after_failure["technical"])   # still reachable, just not primary

    def test_ai_auto_sends_no_count_and_custom_is_clamped(self):
        self.assertEqual(self.out["clamped"], "40")
        self.assertIsNone(self.out["autoRequest"]["questionCount"])
        self.assertEqual(self.out["autoRequest"]["toast"], "Quiz created with 18 questions")

    def test_without_flashcards_the_sheet_asks_to_create_them_first(self):
        no_cards = self.out["noFlashcards"]
        self.assertTrue(no_cards["panelVisible"])
        self.assertIn("Create Flashcards first", no_cards["text"])
        self.assertTrue(no_cards["generateDisabled"])
        self.assertEqual(no_cards["newGenerateCalls"], 0)
        self.assertEqual(self.out["wentToFlashcards"], {"dialogOpen": False, "flashcardsPaneVisible": True})

    def test_every_generate_request_carries_a_client_request_id(self):
        self.assertRegex(self.out["afterSuccess"]["requestBody"]["client_request_id"], r"^[A-Za-z0-9_-]{8,64}$")

    def test_a_lost_response_keeps_generating_then_shows_the_saved_quiz_without_a_duplicate(self):
        pending = self.out["lostPending"]
        self.assertTrue(pending["dialogOpen"])
        self.assertTrue(pending["generatingVisible"])   # still the progress state, never the error
        self.assertFalse(pending["errorVisible"])
        self.assertGreaterEqual(pending["polls"], 1)
        recovered = self.out["lostRecovered"]
        self.assertFalse(recovered["dialogOpen"])
        self.assertFalse(recovered["errorVisible"])
        self.assertFalse(recovered["generatingVisible"])
        self.assertEqual(recovered["toast"], "Quiz created with 18 questions")
        self.assertEqual(recovered["modelId"], "gemma3-12b")
        self.assertEqual(recovered["newGenerateCalls"], 1)   # reconciled by polling, never re-POSTed
        self.assertEqual(recovered["newSavedQuizzes"], 1)

    def test_a_lost_response_whose_generation_really_failed_shows_that_failure(self):
        failed = self.out["lostFailed"]
        self.assertTrue(failed["dialogOpen"])
        self.assertTrue(failed["errorVisible"])
        self.assertIn("try again or switch models", failed["message"].lower())
        self.assertEqual(failed["technical"], "Only 3 grounded questions could be written.")

    def test_a_request_the_backend_never_saw_is_a_failure_and_retry_sends_a_new_one(self):
        network = self.out["networkFailure"]
        self.assertTrue(network["dialogOpen"])
        self.assertTrue(network["errorVisible"])
        self.assertIn("Failed to fetch", network["technical"])
        self.assertEqual(network["newGenerateCalls"], 1)
        self.assertEqual(self.out["networkRetry"], {"dialogOpen": False, "newGenerateCalls": 2})

    def test_a_quiz_needs_the_selected_models_own_flashcards(self):
        gemma = self.out["gemmaWithoutCards"]
        self.assertTrue(gemma["panelVisible"])
        self.assertIn("Create Flashcards first", gemma["text"])
        self.assertIn("Gemma 3 12B", gemma["text"])
        self.assertTrue(gemma["generateDisabled"])
        self.assertEqual(gemma["newGenerateCalls"], 0)
        self.assertEqual(gemma["lastStatusModel"], "gemma3-12b")
        qwen = self.out["backToQwen"]
        self.assertFalse(qwen["panelVisible"])
        self.assertFalse(qwen["generateDisabled"])
        self.assertEqual(qwen["lastStatusModel"], "qwen-2.5-7b")
        self.assertEqual(self.out["landing"]["statusModelAfterStartup"], "qwen-2.5-7b")

    def test_retry_recovers_and_closes_the_sheet(self):
        after_retry = self.out["afterRetry"]
        self.assertFalse(after_retry["dialogOpen"])
        self.assertEqual(after_retry["newGenerateCalls"], 1)


if __name__ == "__main__":
    unittest.main()
