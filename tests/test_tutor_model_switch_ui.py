"""Real-browser test (headless Chrome) of model-scoped AI Tutor chats: the mock backend keeps chats per
model like the real one (GET /api/conversations?model_id=, POST with model_id, 409 for another model).
Switching Qwen -> Gemma shows an empty chat, Gemma's first question creates a Gemma chat and sends
model_id=gemma3-12b, switching back restores Qwen's own chat and history, and "New chat" carries the
selected model. Skipped when Chrome is not installed."""

import html
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.test_quiz_player_ui import FRONTEND, MOCK, find_chrome

SCOPED_MOCK = MOCK + r"""
window.__convs = [
  {id: "c-qwen", title: "Qwen unit 2", document_id: "lecture.pdf", document_ids: ["lecture.pdf"], model_id: "qwen-2.5-7b",
   updated_at: "2026-12-20T09:00:00Z", messages: [
     {role: "user", content: "Qwen question 1"},
     {role: "assistant", content: "Qwen answer 1", grounding_status: "supported", model_id: "qwen-2.5-7b", citations: []}]},
];
window.__requests = [];
window.__newId = 0;
const summary = (c) => { const {messages, ...rest} = c; return rest; };
const baseFetch = window.fetch;
window.fetch = async (input, init = {}) => {
  const url = typeof input === "string" ? input : input.url;
  const method = (init.method || "GET").toUpperCase();
  const u = new URL(url, "http://x");
  const p = u.pathname;
  const body = init.body ? JSON.parse(init.body) : null;
  if (!p.startsWith("/api/conversations")) {
    if (p === "/api/sources") return json([{sourceId: 1, title: "lecture.pdf", chunks: 3}]);
    return baseFetch(input, init);
  }
  window.__requests.push({method, path: p, query: u.search, body});
  if (p === "/api/conversations" && method === "GET") {
    const model = u.searchParams.get("model_id");
    return json(window.__convs.filter((c) => !model || c.model_id === model).map(summary));
  }
  if (p === "/api/conversations" && method === "POST") {
    const doc = body.document_ids[0], model = body.model_id;
    const existing = window.__convs.find((c) => c.document_id === doc && c.model_id === model);
    if (existing && !body.new_conversation) return json(existing);
    const created = {id: "c-new-" + (++window.__newId), title: body.title, document_id: doc, document_ids: [doc],
      model_id: model, updated_at: new Date(Date.parse("2026-12-21T00:00:00Z") + window.__newId * 60000).toISOString(), messages: []};
    window.__convs.push(created);
    return json(created);
  }
  const match = p.match(/^\/api\/conversations\/([^/]+)(\/messages)?$/);
  const conv = match && window.__convs.find((c) => c.id === match[1]);
  if (!conv) return json({detail: "Conversation not found."}, 404);
  if (match[2] === "/messages") {
    if (body.model_id !== conv.model_id) return json({detail: "This conversation belongs to another model."}, 409);
    const answer = `${body.model_id} answer to: ${body.message}`;
    if (conv.title === "New conversation") conv.title = body.message;
    const user = {role: "user", content: body.message, conversation_id: conv.id};
    const assistant = {role: "assistant", content: answer, grounding_status: "supported", conversation_id: conv.id,
      model_id: body.model_id, citations: []};
    conv.messages.push(user, assistant);
    return json({answer, grounding_status: "supported", citations: [], model_id: body.model_id, user_message: user, assistant_message: assistant});
  }
  return json(conv);
};
"""

DRIVER = r"""
{
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const out = {errors: []};
const publish = () => { const pre = document.createElement("pre"); pre.id = "harness-out"; pre.textContent = JSON.stringify(out); document.body.appendChild(pre); };
window.addEventListener("error", (e) => out.errors.push(String(e.message) + " @ " + e.filename + ":" + e.lineno));
window.addEventListener("unhandledrejection", (e) => out.errors.push("rejection: " + String(e.reason && e.reason.message || e.reason)));
const $ = (id) => document.getElementById(id);
const titles = () => [...document.querySelectorAll("#conversation-list .conversation-item strong")].map((el) => el.textContent);
const messages = () => [...$("message-list").querySelectorAll(".message-body")].map((el) => el.textContent);
const state = () => ({titles: titles(), messages: messages(), header: $("chat-conversation-title").textContent,
  activeId: activeConversation?.id || null, activeModel: activeConversation?.model_id || null});
const req = (method, part) => window.__requests.filter((r) => r.method === method && r.path.includes(part));
(async () => {
  localStorage.removeItem("aiTutorModelId");
  await sleep(1500);
  await openStudySession("lecture.pdf", "material");
  await sleep(500);
  out.qwen = state();

  await setSelectedModel("gemma3-12b"); await sleep(500);
  out.gemmaEmpty = state();

  await sendTutorMessage("What does Gemma say about paging?"); await sleep(300);
  out.gemmaAsked = {...state(), creates: req("POST", "/api/conversations").filter((r) => r.path === "/api/conversations").map((r) => r.body),
    sends: req("POST", "/messages").map((r) => [r.path, r.body.model_id])};

  await setSelectedModel("qwen-2.5-7b"); await sleep(500);
  out.qwenBack = state();

  await sendTutorMessage("Qwen follow-up"); await sleep(300);
  out.qwenFollowUp = {...state(), lastSend: req("POST", "/messages").map((r) => [r.path, r.body.model_id]).pop()};

  $("new-conversation-button").click(); await sleep(400);
  out.qwenNewChat = {...state(), lastCreate: req("POST", "/api/conversations").filter((r) => r.path === "/api/conversations").map((r) => r.body).pop()};

  await setSelectedModel("gemma3-12b"); await sleep(500);
  out.gemmaBack = state();

  out.listQueries = [...new Set(req("GET", "/api/conversations").filter((r) => r.path === "/api/conversations").map((r) => r.query))];
  out.conflicts = window.__requests.filter((r) => r.path.endsWith("/messages")).length;
  publish();
})().catch((error) => { out.fatal = String(error && error.stack || error); publish(); });
}
"""


def run_page():
    work = Path(tempfile.mkdtemp(prefix="tutor_model_switch_"))
    try:
        for name in ("index.html", "styles.css", "app.js"):
            shutil.copy(FRONTEND / name, work / name)
        shutil.copytree(FRONTEND / "js", work / "js")
        (work / "app-config.js").write_text(SCOPED_MOCK, encoding="utf-8")
        (work / "driver.js").write_text(DRIVER, encoding="utf-8")
        page = (work / "index.html").read_text(encoding="utf-8").replace(
            '<script src="app.js"></script>', '<script src="app.js"></script><script src="driver.js"></script>')
        (work / "index.html").write_text(page, encoding="utf-8")
        result = subprocess.run(
            [find_chrome(), "--headless=new", "--disable-gpu", "--no-sandbox", "--virtual-time-budget=45000", "--dump-dom",
             "--window-size=1440,900", f"--user-data-dir={work / 'profile'}", (work / "index.html").as_uri()],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)
    match = re.search(r'<pre id="harness-out">(.*?)</pre>', result.stdout, re.S)
    if not match:
        raise AssertionError("the page produced no result: " + result.stderr[-1500:])
    return json.loads(html.unescape(match.group(1)))


@unittest.skipUnless(find_chrome(), "Chrome is not installed")
class TutorModelSwitchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = run_page()

    def test_no_script_errors(self):
        self.assertNotIn("fatal", self.out)
        self.assertEqual(self.out["errors"], [])

    def test_qwen_chat_is_shown_for_qwen(self):
        qwen = self.out["qwen"]
        self.assertEqual((qwen["titles"], qwen["activeId"]), (["Qwen unit 2"], "c-qwen"))
        self.assertEqual(qwen["messages"], ["Qwen question 1", "Qwen answer 1"])

    def test_switching_to_gemma_shows_an_empty_chat(self):
        gemma = self.out["gemmaEmpty"]
        self.assertEqual((gemma["titles"], gemma["activeId"], gemma["header"]), ([], None, "New chat"))
        self.assertNotIn("Qwen answer 1", gemma["messages"])
        self.assertEqual(len(gemma["messages"]), 1)   # only the empty-chat hint

    def test_gemmas_first_question_creates_and_uses_a_gemma_chat(self):
        asked = self.out["gemmaAsked"]
        self.assertEqual(asked["creates"][-1]["model_id"], "gemma3-12b")
        self.assertEqual(asked["sends"][-1][1], "gemma3-12b")
        self.assertEqual(asked["activeModel"], "gemma3-12b")
        self.assertEqual(asked["messages"], ["What does Gemma say about paging?",
                                             "gemma3-12b answer to: What does Gemma say about paging?"])
        self.assertEqual(asked["titles"], ["What does Gemma say about paging?"])

    def test_switching_back_restores_qwens_own_history(self):
        back = self.out["qwenBack"]
        self.assertEqual((back["titles"], back["activeId"]), (["Qwen unit 2"], "c-qwen"))
        self.assertEqual(back["messages"], ["Qwen question 1", "Qwen answer 1"])
        follow = self.out["qwenFollowUp"]
        self.assertEqual(follow["lastSend"], ["/api/conversations/c-qwen/messages", "qwen-2.5-7b"])
        self.assertNotIn("What does Gemma say about paging?", follow["messages"])

    def test_new_chat_carries_the_selected_model_and_gemma_keeps_its_chat(self):
        new_chat = self.out["qwenNewChat"]
        self.assertEqual((new_chat["lastCreate"]["model_id"], new_chat["lastCreate"]["new_conversation"]), ("qwen-2.5-7b", True))
        self.assertEqual(new_chat["activeModel"], "qwen-2.5-7b")
        self.assertEqual(len(new_chat["titles"]), 2)
        gemma = self.out["gemmaBack"]
        self.assertEqual(gemma["titles"], ["What does Gemma say about paging?"])
        self.assertEqual(gemma["activeModel"], "gemma3-12b")
        self.assertIn("gemma3-12b answer to: What does Gemma say about paging?", gemma["messages"])

    def test_lists_are_always_requested_per_model(self):
        self.assertTrue(self.out["listQueries"])
        self.assertTrue(all(query.startswith("?model_id=") for query in self.out["listQueries"]))


if __name__ == "__main__":
    unittest.main()
