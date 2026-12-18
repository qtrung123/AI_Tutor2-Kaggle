"""Real-browser tests: the deadline choice in the desktop Study Planner (headless Chrome, mocked API).

- Two choices only, "Has deadline" and "No deadline"; the date input shows only for Has deadline;
  there is no target completion date setting;
- materials saved before goals existed show as they are ("Due Oct 1" / "No deadline"); opening the
  planner writes nothing for them, and a target date saved earlier stays valid (not shown) until
  that material's deadline is next saved, which clears it;
- Add materials starts on "No deadline"; "Has deadline" needs a date;
- the Materials panel edits and switches a deadline inline; a draft survives a re-render;
- after a reload the saved choices come back;
- on an accepted plan a deadline change only brings a proposal to review: nothing is applied and
  the accepted sessions stay; a save that keeps the deadline asks for nothing at all.
"Now" is pinned to Thu 2026-09-24 12:00. Runs at 1280px and 1100px. Skipped without Chrome.
"""

import unittest

from tests.test_quiz_player_ui import find_chrome
from tests.test_study_planner_calendar_drag_ui import MOCK as DRAG_MOCK
from tests.test_study_planner_calendar_ui import run_at_width

# Records every material write and answers the adaptation endpoints: preview proposes moving the
# first scheduled session (one change); apply must never be called by a goal edit.
MOCK = DRAG_MOCK + r"""
window.__goalWrites = [];
window.__adaptCalls = [];
const goalBaseFetch = window.fetch;
window.fetch = async (input, init = {}) => {
  const P = window.__planner;
  const p = new URL(typeof input === "string" ? input : input.url, "http://x").pathname;
  const method = (init.method || "GET").toUpperCase();
  const body = init.body ? JSON.parse(init.body) : null;
  if (/\/materials(\/[^/]+)?$/.test(p) && method !== "GET") window.__goalWrites.push({method, body});
  const m = p.match(/^\/api\/planner\/plans\/([^/]+)\/adaptation\/(preview|apply)$/);
  if (m) {
    window.__adaptCalls.push({kind: m[2], trigger: body.trigger, confirm: Boolean(body.confirm)});
    if (m[2] === "apply") return json({plan_id: m[1], applied: false, requires_confirmation: false, change_count: 0,
      added: [], moved: [], cancelled: [], warnings: [], reasons: [], sessions: []});
    const s = P.sessions.find((x) => x.status === "scheduled");
    const to = s.scheduled_start.slice(0, 11) + "20:00:00";
    return json({plan_id: m[1], persisted: false, trigger: body.trigger, added: [], cancelled: [],
      moved: [{session_id: s.session_id, document_id: s.document_id, activity_type: s.activity_type, from_start: s.scheduled_start,
               from_end: s.scheduled_end, to_start: to, to_end: s.scheduled_start.slice(0, 11) + "20:30:00", message: "Fits the new deadline."}],
      unchanged_count: P.sessions.length - 1, change_count: 1, warnings: [], significance: "small", reasons: ["x"]});
  }
  return goalBaseFetch(input, init);
};
"""

DRIVER = r"""
{
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const out = {errors: [], width: window.innerWidth, overflow: {}};
const publish = () => {
  if (window.parent !== window) { window.parent.postMessage(JSON.stringify(out), "*"); return; }
  const pre = document.createElement("pre"); pre.id = "harness-out"; pre.textContent = JSON.stringify(out); document.body.appendChild(pre);
};
window.addEventListener("error", (e) => out.errors.push(String(e.message) + " @ " + e.filename + ":" + e.lineno));
window.addEventListener("unhandledrejection", (e) => out.errors.push("rejection: " + String(e.reason && e.reason.message || e.reason)));
const $ = (id) => document.getElementById(id);
const P = window.__planner;
const noOverflow = () => document.documentElement.scrollWidth <= window.innerWidth + 1
  && [...document.querySelectorAll(".pcal-material, .pcal-sheet-row")].every((el) => el.scrollWidth <= el.clientWidth + 1);
const material = (id) => document.querySelector(`.pcal-material[data-document-id="${id}"]`);
const sheetRow = (id) => document.querySelector(`.pcal-sheet-row[data-document-id="${id}"]`);
const rail = () => [...document.querySelectorAll(".pcal-material")].map((m) => ({title: m.querySelector(".pcal-material-title").textContent,
  goal: [...m.querySelector(".pcal-goal").classList].find((c) => c.startsWith("pcal-goal--")),
  text: m.querySelector(".pcal-goal").textContent, edit: m.querySelector(".pcal-goal-edit").textContent}));
const form = (root) => ({choices: [...root.querySelectorAll(".planner-goal-choice")].map((c) => c.textContent),
  checked: root.querySelector(".planner-goal-choice input:checked")?.value || null,
  deadlineShown: !root.querySelector(".planner-goal-deadline").hidden, deadline: root.querySelector(".planner-goal-deadline input").value,
  dateInputs: root.querySelectorAll('input[type="date"]').length, hasTarget: Boolean(root.querySelector(".planner-goal-target")),
  error: root.querySelector(".planner-goal-error").hidden ? null : root.querySelector(".planner-goal-error").textContent});
const choose = (root, goal) => { const r = root.querySelector(`.planner-goal-choice input[value="${goal}"]`); r.checked = true; r.dispatchEvent(new Event("change", {bubbles: true})); };
const setDate = (root, value) => { const i = root.querySelector(".planner-goal-deadline input"); i.value = value; i.dispatchEvent(new Event("change", {bubbles: true})); };
const writes = () => window.__goalWrites.length;
const sessionsSnapshot = () => JSON.stringify(P.sessions.map((s) => [s.session_id, s.status, s.scheduled_start, s.scheduled_end]));
(async () => {
  await sleep(1500);
  const noMotion = document.createElement("style"); noMotion.textContent = "*,*::before,*::after{transition:none!important;animation:none!important}"; document.head.appendChild(noMotion);
  plannerNow = () => new Date(2026, 8, 24, 12, 0, 0);
  P.plans = [{plan_id: "plan-1", title: "Exams", status: "active"}];
  // Marketing: a deadline and a target date saved before Task 8. Statistics: saved before goals existed.
  P.materials = [{material_id: "m-mkt", plan_id: "plan-1", document_id: "mkt.pdf", deadline: "2026-10-01", goal_type: "deadline",
                  target_date: "2026-09-29", learning_state: "new"},
                 {material_id: "m-stats", plan_id: "plan-1", document_id: "stats.pdf", deadline: null, learning_state: "new"}];
  P.availability = [0, 1, 2, 3, 4].map((day) => ({availability_id: "a" + day, start_at: "18:00", end_at: "22:00", is_recurring: true, day_of_week: day, date: null}));
  setPage("planner"); await sleep(900);
  $("pcal-materials-toggle").click(); await sleep(100);
  out.dates = Object.fromEntries(["2026-10-01", "2026-10-03", "2026-10-08"].map((key) => [key, plannerShortDate(key)]));

  // 1. Existing materials, untouched.
  out.legacy = {rail: rail(), writes: writes(), targetKept: P.materials[0].target_date};
  out.overflow.legacy = noOverflow();

  // 2. Add materials: the deadline choice is made while adding.
  $("pcal-add-materials").click(); await sleep(150);
  const pbi = () => sheetRow("pbi.pdf");
  out.sheetDefault = form(pbi());
  out.overflow.sheet = noOverflow();
  choose(pbi(), "deadline");
  out.sheetDeadlineShown = form(pbi()).deadlineShown;
  pbi().querySelector(".pcal-sheet-add").click(); await sleep(100);
  out.sheetMissingDeadline = {error: form(pbi()).error, writes: writes()};
  setDate(pbi(), "2026-10-08");
  pcalRenderSheet();   // a re-render keeps the draft
  out.sheetDraftKept = form(pbi());
  pbi().querySelector(".pcal-sheet-add").click(); await sleep(400);
  out.added = window.__goalWrites.at(-1);
  document.dispatchEvent(new KeyboardEvent("keydown", {key: "Escape"})); await sleep(600);
  $("pcal-materials-toggle").click(); await sleep(100);
  out.afterAdd = rail();

  // 3. An unconfigured material: the editor starts on "No deadline"; saving stores it.
  material("stats.pdf").querySelector(".pcal-goal-edit").click(); await sleep(50);
  const statsEditor = () => material("stats.pdf").querySelector(".pcal-goal-editor");
  out.statsEditorOpen = {...form(statsEditor()), removeShown: Boolean(statsEditor().querySelector(".pcal-goal-remove"))};
  out.overflow.editor = noOverflow();
  statsEditor().querySelector(".pcal-goal-save").click(); await sleep(400);
  out.statsSaved = {write: window.__goalWrites.at(-1), editorClosed: !material("stats.pdf").querySelector(".pcal-goal-editor")};

  // 4. Change a deadline: the editor starts from the saved state; a draft survives a re-render;
  // saving clears the old target date.
  material("mkt.pdf").querySelector(".pcal-goal-edit").click(); await sleep(50);
  const mktEditor = () => material("mkt.pdf").querySelector(".pcal-goal-editor");
  out.mktEditorOpen = form(mktEditor());
  setDate(mktEditor(), "2026-10-03");
  renderPlannerWorkspace(); await sleep(50);
  out.mktDraftKept = form(mktEditor());
  mktEditor().querySelector(".pcal-goal-save").click(); await sleep(400);
  out.mktSaved = window.__goalWrites.at(-1);

  // 5. Cancel discards a draft; switching to "No deadline" clears the date.
  material("pbi.pdf").querySelector(".pcal-goal-edit").click(); await sleep(50);
  const pbiEditor = () => material("pbi.pdf").querySelector(".pcal-goal-editor");
  choose(pbiEditor(), "flexible");
  pbiEditor().querySelector(".pcal-goal-cancel").click(); await sleep(50);
  out.cancelled = {writes: writes(), rail: rail().find((r) => r.title === "PowerBI")};
  material("pbi.pdf").querySelector(".pcal-goal-edit").click(); await sleep(50);
  choose(pbiEditor(), "flexible");
  out.pbiNoDeadline = form(pbiEditor());
  pbiEditor().querySelector(".pcal-goal-save").click(); await sleep(400);
  out.switched = window.__goalWrites.at(-1);
  out.beforeReload = rail();
  out.writesBeforeReload = writes();

  // 6. Reload: the saved choices come back from the server.
  await loadPlannerData(); await sleep(600);
  $("pcal-materials-toggle").click(); await sleep(100);
  if (!document.querySelector(".pcal-material")) { $("pcal-materials-toggle").click(); await sleep(100); }
  out.afterReload = rail();
  out.savedMaterials = P.materials.map((m) => [m.document_id, m.goal_type ?? null, m.deadline ?? null, m.target_date ?? null]);

  // 7. Accept the plan, then change deadlines: nothing accepted moves without the learner's say.
  await sleep(900);
  $("pcal-accept").click(); await sleep(800);
  out.confirmed = P.sessions.filter((s) => s.status === "scheduled").length;
  const accepted = sessionsSnapshot();
  material("mkt.pdf").querySelector(".pcal-goal-edit").click(); await sleep(50);
  mktEditor().querySelector(".pcal-goal-save").click(); await sleep(500);
  out.sameDeadline = {write: window.__goalWrites.at(-1), adapt: window.__adaptCalls.length, unchanged: sessionsSnapshot() === accepted};
  material("stats.pdf").querySelector(".pcal-goal-edit").click(); await sleep(50);
  choose(statsEditor(), "deadline");
  setDate(statsEditor(), "2026-10-25");
  statsEditor().querySelector(".pcal-goal-save").click(); await sleep(600);
  out.deadlineOnLivePlan = {write: window.__goalWrites.at(-1), adapt: window.__adaptCalls.map((c) => [c.kind, c.trigger.kind, c.trigger.document_id || null]),
    review: document.querySelector(".pcal-review-count")?.textContent || null, unchanged: sessionsSnapshot() === accepted};
  $("pcal-review-keep")?.click(); await sleep(300);
  out.kept = {adapt: window.__adaptCalls.map((c) => c.kind), unchanged: sessionsSnapshot() === accepted,
    reviewGone: !document.querySelector(".pcal-review-count")};
  publish();
})().catch((error) => { out.fatal = String(error && error.stack || error); publish(); });
}
"""


class GoalAssertions:
    CHOICES = ["Has deadline", "No deadline"]

    def test_no_script_errors(self):
        self.assertNotIn("fatal", self.out)
        self.assertEqual(self.out["errors"], [])

    def test_existing_materials_stay_valid(self):
        legacy = self.out["legacy"]
        self.assertEqual(legacy["writes"], 0)   # nothing is invented or saved just by opening the planner
        self.assertEqual(legacy["targetKept"], "2026-09-29")   # an earlier target date is kept as it is
        mkt, stats = legacy["rail"]
        self.assertEqual(mkt, {"title": "Marketing", "goal": "pcal-goal--deadline", "text": f"Due {self.out['dates']['2026-10-01']}", "edit": "Edit"})
        self.assertEqual(stats, {"title": "Statistics", "goal": "pcal-goal--none", "text": "No deadline", "edit": "Edit"})

    def test_add_material_with_a_deadline(self):
        self.assertEqual(self.out["sheetDefault"], {"choices": self.CHOICES, "checked": "flexible", "deadlineShown": False, "deadline": "",
                                                    "dateInputs": 1, "hasTarget": False, "error": None})
        self.assertTrue(self.out["sheetDeadlineShown"])
        self.assertEqual(self.out["sheetMissingDeadline"], {"error": "Pick the deadline date.", "writes": 0})
        self.assertEqual(self.out["sheetDraftKept"], {"choices": self.CHOICES, "checked": "deadline", "deadlineShown": True,
                                                      "deadline": "2026-10-08", "dateInputs": 1, "hasTarget": False, "error": None})
        self.assertEqual(self.out["added"], {"method": "POST", "body": {"document_id": "pbi.pdf", "goal_type": "deadline", "deadline": "2026-10-08"}})
        added = self.out["afterAdd"][2]
        self.assertEqual(added, {"title": "PowerBI", "goal": "pcal-goal--deadline", "text": f"Due {self.out['dates']['2026-10-08']}", "edit": "Edit"})

    def test_unconfigured_material_starts_on_no_deadline(self):
        self.assertEqual(self.out["statsEditorOpen"], {"choices": self.CHOICES, "checked": "flexible", "deadlineShown": False, "deadline": "",
                                                       "dateInputs": 1, "hasTarget": False, "error": None, "removeShown": False})
        self.assertEqual(self.out["statsSaved"], {"write": {"method": "PATCH", "body": {"goal_type": "flexible", "deadline": None,
                                                                                         "target_date": None}}, "editorClosed": True})

    def test_change_deadline_with_a_draft_that_survives_rerender(self):
        self.assertEqual(self.out["mktEditorOpen"], {"choices": self.CHOICES, "checked": "deadline", "deadlineShown": True,
                                                     "deadline": "2026-10-01", "dateInputs": 1, "hasTarget": False, "error": None})
        self.assertEqual(self.out["mktDraftKept"]["deadline"], "2026-10-03")
        # The old target date is cleared with the save, so it can never conflict with a new deadline.
        self.assertEqual(self.out["mktSaved"], {"method": "PATCH", "body": {"goal_type": "deadline", "deadline": "2026-10-03", "target_date": None}})

    def test_cancel_and_switch_to_no_deadline(self):
        self.assertEqual(self.out["cancelled"]["writes"], 3)
        self.assertEqual(self.out["cancelled"]["rail"]["goal"], "pcal-goal--deadline")
        self.assertFalse(self.out["pbiNoDeadline"]["deadlineShown"])
        self.assertEqual(self.out["switched"], {"method": "PATCH", "body": {"goal_type": "flexible", "deadline": None, "target_date": None}})

    def test_choices_are_restored_after_reload(self):
        self.assertEqual(self.out["afterReload"], self.out["beforeReload"])
        by_title = {row["title"]: row for row in self.out["afterReload"]}
        self.assertEqual((by_title["Statistics"]["goal"], by_title["Statistics"]["text"]), ("pcal-goal--flexible", "No deadline"))
        self.assertEqual((by_title["PowerBI"]["goal"], by_title["PowerBI"]["text"]), ("pcal-goal--flexible", "No deadline"))
        self.assertEqual(self.out["savedMaterials"], [["mkt.pdf", "deadline", "2026-10-03", None],
                                                      ["stats.pdf", "flexible", None, None],
                                                      ["pbi.pdf", "flexible", None, None]])

    def test_accepted_sessions_are_never_changed_by_a_deadline_edit(self):
        self.assertGreater(self.out["confirmed"], 0)
        same = self.out["sameDeadline"]
        self.assertEqual(same["write"]["body"], {"goal_type": "deadline", "deadline": "2026-10-03", "target_date": None})
        self.assertEqual(same["adapt"], 0)   # no deadline change: nothing to re-check
        self.assertTrue(same["unchanged"])
        live = self.out["deadlineOnLivePlan"]
        self.assertEqual(live["write"]["body"], {"goal_type": "deadline", "deadline": "2026-10-25", "target_date": None})
        self.assertEqual(live["adapt"], [["preview", "deadline_changed", "stats.pdf"]])   # a proposal, never an apply
        self.assertEqual(live["review"], "1 schedule change suggested")
        self.assertTrue(live["unchanged"])
        self.assertEqual(self.out["kept"], {"adapt": ["preview"], "unchanged": True, "reviewGone": True})

    def test_no_page_overflow(self):
        self.assertTrue(all(self.out["overflow"].values()), self.out["overflow"])


@unittest.skipUnless(find_chrome(), "Chrome is not installed")
class GoalsDesktopTests(GoalAssertions, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = run_at_width(1280, 900, MOCK, DRIVER)


@unittest.skipUnless(find_chrome(), "Chrome is not installed")
class GoalsNarrowDesktopTests(GoalAssertions, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = run_at_width(1100, 800, MOCK, DRIVER)


if __name__ == "__main__":
    unittest.main()
