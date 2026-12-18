"""Real-browser test (headless Chrome, mocked v2 API): a study plan saved before plans recorded a
model ("legacy", model_id null) in the desktop Study Planner.

Its confirmed sessions stay on the calendar, but nothing plans or adapts it automatically (that would
mix every model's results): no preview, no live candidates, no adaptation, and its progress is read
for one model only. The planner says so, and replacing it is the learner's explicit choice ("Start a
new plan": the old plan is archived, never deleted; the new plan records the selected model).

Skipped when Chrome is not installed.
"""

import unittest

from tests.test_quiz_player_ui import find_chrome
from tests.test_study_planner_calendar_ui import run_at_width
from tests.test_study_planner_v2_ui import MOCK as PLANNER_MOCK

MOCK = PLANNER_MOCK + r"""
{
  const P = window.__planner;
  P.plans.push({plan_id: "plan-old", title: "Exams", status: "active", model_id: null});
  P.materials.push({material_id: "m-mkt.pdf", plan_id: "plan-old", document_id: "mkt.pdf", deadline: null, goal_type: "flexible",
    target_date: null, familiarity: null, learning_state: "new"});
  P.availability.push({availability_id: "a0", is_recurring: true, day_of_week: 0, start_at: "18:00", end_at: "21:00", date: null});
  P.sessions.push({session_id: "s0", plan_id: "plan-old", document_id: "mkt.pdf", document_title: "Marketing", activity_type: "summary",
    scheduled_start: "2026-09-29T18:00:00", scheduled_end: "2026-09-29T18:35:00", duration_minutes: 35, status: "scheduled",
    reason: {code: "new_material", message: "New material to learn"}, artifact_id: null, started_at: null,
    completed_at: null, rescheduled_from: null, manual_edit: false, steps: [], current_step: null});
}
"""

DRIVER = r"""
{
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const out = {errors: []};
const publish = () => {
  const pre = document.createElement("pre"); pre.id = "harness-out"; pre.textContent = JSON.stringify(out); document.body.appendChild(pre);
};
window.addEventListener("error", (e) => out.errors.push(String(e.message) + " @ " + e.filename + ":" + e.lineno));
window.addEventListener("unhandledrejection", (e) => out.errors.push("rejection: " + String(e.reason && e.reason.message || e.reason)));
const $ = (id) => document.getElementById(id);
const P = window.__planner;
const calls = (pattern) => P.calls.filter((call) => pattern.test(call));
(async () => {
  await sleep(1500);
  plannerNow = () => new Date(2026, 8, 28, 9, 0, 0);
  setPage("planner"); await sleep(1500);
  out.open = {
    note: $("planner-plan-model")?.textContent || null,
    newPlanVisible: !$("pcal-new-plan").hidden,
    session: !!document.querySelector('#pcal-body .pcal-event[data-session-id="s0"]'),
    previews: calls(/\/preview$/).length, candidates: calls(/\/candidates$/).length,
    progress: calls(/\/progress$/).length,
  };
  // Automatic triggers never adapt it.
  const before = calls(/\/adaptation\//).length;
  await plannerAdapt("plan-old", {kind: "availability_changed"});
  await plannerAdaptAfterQuiz("mkt.pdf", {quiz_id: "q1", document_id: "mkt.pdf", model_id: "qwen-2.5-7b"});
  await sleep(300);
  out.adaptationCalls = calls(/\/adaptation\//).length - before;
  // Its progress reads name one model (the selected one, for a plan without its own).
  const progressUrls = [];
  const mockedFetch = window.fetch;
  window.fetch = (input, init) => {
    const url = typeof input === "string" ? input : input.url;
    if (url.includes("/progress")) progressUrls.push(url);
    return mockedFetch(input, init);
  };
  plannerDocStates = new Map();
  await plannerLoadDocStates(); await sleep(200);
  window.fetch = mockedFetch;
  out.progressUrls = progressUrls;
  // Switching models changes nothing in the planner.
  const writes = () => P.calls.filter((call) => !call.startsWith("GET ")).length;
  const writesBefore = writes();
  setSelectedModel("gemma3-12b"); await sleep(300);
  setSelectedModel("qwen-2.5-7b"); await sleep(300);
  out.switchWrites = writes() - writesBefore;
  // The learner chooses to replace it: the old plan is archived (kept), its session untouched.
  $("pcal-new-plan").click(); await sleep(600);
  out.replaced = {
    archived: P.plans.find((plan) => plan.plan_id === "plan-old").status,
    sessionKept: P.sessions.some((s) => s.session_id === "s0" && s.status === "scheduled"),
    deletes: P.calls.filter((call) => call.startsWith("DELETE ")).length,
  };
  // The next plan records the selected model.
  const plan = await plannerEnsurePlan();
  out.newPlanModel = plan.model_id;
  publish();
})().catch((error) => { out.fatal = String(error && error.stack || error); publish(); });
}
"""


@unittest.skipUnless(find_chrome(), "Chrome is not installed")
class LegacyPlanUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = run_at_width(1280, 900, mock=MOCK, driver=DRIVER)

    def test_no_script_errors(self):
        self.assertNotIn("fatal", self.out, self.out.get("fatal"))
        self.assertEqual(self.out["errors"], [])

    def test_its_confirmed_sessions_are_kept_and_it_says_why_it_is_not_adjusted(self):
        opened = self.out["open"]
        self.assertTrue(opened["session"])
        self.assertIn("Older plan without a model", opened["note"])
        self.assertTrue(opened["newPlanVisible"])

    def test_nothing_plans_or_adapts_it_automatically(self):
        self.assertEqual((self.out["open"]["previews"], self.out["open"]["candidates"]), (0, 0))
        self.assertEqual(self.out["adaptationCalls"], 0)
        self.assertEqual(self.out["switchWrites"], 0)

    def test_its_progress_is_read_for_one_model(self):
        self.assertTrue(self.out["progressUrls"])
        self.assertTrue(all("model_id=qwen-2.5-7b" in url for url in self.out["progressUrls"]), self.out["progressUrls"])

    def test_replacing_it_is_explicit_and_keeps_its_sessions(self):
        self.assertEqual(self.out["replaced"], {"archived": "archived", "sessionKept": True, "deletes": 0})
        self.assertEqual(self.out["newPlanModel"], "qwen-2.5-7b")


if __name__ == "__main__":
    unittest.main()
