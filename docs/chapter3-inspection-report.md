# Báo cáo inspect repository AI Tutor — tư liệu cho Chapter 3

Phạm vi: chỉ mô tả những gì đã triển khai trong code hiện tại (branch `main`, working tree). Không sửa source code. Mỗi mục ghi đường dẫn file và tên hàm làm bằng chứng. Phần không tìm thấy hoặc chưa chắc chắn được ghi rõ ở cuối mỗi mục và ở mục 7.

Quy ước: `file.py:123` là số dòng tại thời điểm inspect.

---

## 1. STUDY PLANNER

### 1.0 Tổng quan luồng và phạm vi

- Frontend chỉ dùng **Planner v2** (lấy tài liệu làm trung tâm):
  - Route: `backend/api/planner_v2.py`
  - Điều phối API: `backend/study_plan_api_service.py`
  - Thuật toán: `backend/study_scheduler.py` (thuần, xác định, không gọi LLM — docstring đầu file: "Pure and LLM-free. Same input, same output.")
  - Contracts: `backend/study_scheduler_contracts.py`
  - Preferences: `backend/study_preferences.py`
  - Combined session: `backend/study_combined_sessions.py`
  - Interval thời gian: `backend/study_time.py`
  - Adaptation: `backend/study_adaptation.py`
  - Lưu trữ: `backend/study_planner_store.py`
- Planner cũ theo task/block vẫn còn trong code nhưng frontend không gọi:
  - Route `backend/api/planner_legacy.py` (`/api/planner/tasks`, `/api/planner/blocks`, ...)
  - Logic `backend/study_planner_service.py`: `compute_schedule()`, `allocate_blocks()`, `ensure_study_plan_items()`, `_topic_workload_score()`, `allocate_topic_minutes()`
  - Ngoại lệ: `/api/planner/availability` (trong `planner_legacy.py`) được Planner v2 dùng chung.
  - Bằng chứng frontend không gọi: grep `planner/tasks|planner/blocks` trong `frontend/` không có kết quả; `frontend/js/planner.js` chỉ gọi `plannerPlanUrl("/preview")`, `plannerPlanUrl("/confirm")`, `.../adaptation/preview`, `.../adaptation/apply`.

### 1.1 Input thực tế

#### a) Theo tài liệu trong plan (bảng `study_plan_materials`)

Nguồn: `study_planner_store.py` (CREATE TABLE `study_plan_materials` khoảng dòng 145 + các migration `_add_column_if_missing`), request model `PlanMaterialCreateRequest` trong `api/planner_v2.py:32`.

- `document_id` — một tài liệu đã index (không thêm cả môn học cùng lúc).
- `deadline` — ngày ISO, tùy chọn; là ràng buộc cứng (không xếp session sau deadline).
- `goal_type` — `deadline` | `flexible` | null.
- `target_date` — ngày hoàn thành mong muốn (mềm), chỉ làm tăng urgency, không phải ràng buộc (`study_scheduler.target_date()` dòng 635: target đã qua hoặc sai định dạng thì bị bỏ qua).
- `familiarity` — `new_to_me | somewhat_familiar | reviewing`; được lưu và có API, **nhưng scheduler không đọc** (grep `familiarity` trong `backend/*.py` ngoài store chỉ thấy truyền qua `study_plan_api_service.add_plan_material` → `study_planner_service.add_plan_material`).
- `learning_state` — mặc định `'new'`; giá trị `completed` được dùng như "người học tự đánh dấu hoàn thành".

#### b) Trạng thái học của từng tài liệu — `DocumentStudyState`

Nguồn: `backend/document_study_state.py`, hàm `get_document_study_state()` (dòng 237). Dựng hoàn toàn từ dữ liệu đã lưu, không gọi LLM:

- `summary` (SummaryState): có summary tương thích hay không (`get_latest_summary_info`).
- `flashcards` (FlashcardState): có set không, `card_count` (`get_latest_flashcard_set_info`). Docstring ghi rõ: dữ liệu ôn flashcard (review/mastery) **chưa được lưu**, nên `review_data_available=False`.
- `quiz` (QuizState, `_quiz_state()` dòng 147): `quiz_count`, `latest_quiz_id`, `latest_quiz_status` (`not_started | in_progress | completed`), `in_progress_count`, `latest_completed` (attempt hoàn thành gần nhất: score, total, percentage, completed_at). Attempt có `total = 0` bị bỏ qua.
- `completed_activities`: các activity của session planner đã hoàn thành (session đơn hoàn thành + từng step đã hoàn thành của combined session) — `_completed_activities()` dòng 230.
- Không còn dữ liệu theo topic (Topic Extractor/Topic Mastery đã bị gỡ): trạng thái chỉ ở mức tài liệu.
- `chunk_count`: có trong state nhưng **không** được dùng để tính thời lượng.

`derive_learning_state()` (dòng 187) — quy tắc dừng ở điều kiện khớp đầu tiên, sinh `state_reason.code`:

1. Material được đánh dấu `completed` → `marked_completed`.
2. Có quiz hoàn thành:
   - percentage < 60 (`NEEDS_REVIEW_BELOW_PERCENT`) → `low_quiz_score`
   - percentage ≥ 80 (`ON_TRACK_FROM_PERCENT`) → `strong_quiz_score`
   - còn lại → `moderate_quiz_score`
   - (Mốc 80% chỉ dùng để hiển thị và trọng số ưu tiên; khi lập lịch, `moderate` và `strong` được xử lý như nhau — "đạt ≥ 60%", xem 1.3.)
3. Có quiz đang làm → `quiz_in_progress`.
4. Có summary / flashcards / quiz / session đã hoàn thành → `study_started`.
5. Không có gì → `no_study_activity`.

#### c) Thời gian rảnh (availability)

- Bảng `availability_slots`; dạng lặp theo thứ (`is_recurring`, `day_of_week`, `start_at`, `end_at`) hoặc theo ngày cụ thể (`date`).
- Google Calendar (nếu kết nối): `google_calendar_sync.planner_availability()` thêm các dòng `busy=True`; gọi qua `study_plan_api_service._effective_availability()` (dòng 83). Google lỗi → dùng availability đã lưu kèm warning không chặn.
- Slot ngày cụ thể không được bắt đầu trong quá khứ: `check_availability_not_past()` (dòng 194).

#### d) Study Preferences — `backend/study_preferences.py`

Bảng `study_preferences` (một dòng/user, tạo khi lưu lần đầu). Chưa lưu = dùng mặc định = `PLANNER_CONFIG`.

- `daily_target_minutes` ∈ `DAILY_TARGET_OPTIONS = (60, 90, 120, 180)`, mặc định 90.
- `break_minutes` ∈ `BREAK_OPTIONS = (5, 10, 15, 20, 30)`, mặc định 20.
- `durations`: thời lượng theo activity; kiểm tra trong `validate()`:
  - số nguyên, ≥ `MIN_SESSION_MINUTES` (20, `study_session_duration.py`),
  - ≤ `MAX_SESSION_MINUTES` (180), bội của 5,
  - không vượt `daily_target_minutes`.
- **Không còn lựa chọn chiến lược lập lịch.** Planner luôn dùng một chiến lược duy nhất là **Balanced** (rải đều session trên các ngày rảnh). Finish Early và Deadline Priority đã bị gỡ khỏi giao diện và backend:
  - GET/PUT `/api/planner/preferences` không còn trả về/kiểm tra `strategy`; một request cũ vẫn gửi `strategy` được chấp nhận nhưng bỏ qua.
  - Cột `study_preferences.strategy` (NOT NULL) được giữ để không cần migration; luôn ghi `"balanced"` (`STORED_STRATEGY`). Giá trị cũ (`finish_early`, `deadline_priority`) trong DB bị bỏ qua khi đọc → user đó tự động dùng Balanced.
- `config_from()` (dòng 115) chuyển preferences thành `SchedulerConfig`: `daily_target_minutes`, `session_gap_minutes = heavy_gap_minutes = break_minutes`, `durations` (chỉ các khóa trong `DURATION_KEYS`; giá trị cũ như `light_review` bị bỏ).
- `scheduler_config(owner_id)` (dòng 123): chưa lưu → `PLANNER_CONFIG = replace(DEFAULT_CONFIG, combine_sessions=True)`.
- Lưu preferences không đổi session hiện có (docstring `save_preferences()`); chỉ ảnh hưởng lần Auto Plan/adaptation sau.
- API: `GET/PUT/DELETE /api/planner/preferences` (`api/planner_v2.py:291-312`).

#### e) Thời lượng session

`SchedulerConfig.durations` (`study_scheduler.py:97`), phút:

- summary 45
- flashcards 20
- quiz 35
- quiz_retry 30
- review 30
- written_quiz 20 (không còn được lên lịch mới)
- final_review 45

(`light_review` đã bị bỏ cùng với các mức điểm cũ.)

`estimate_duration()` (dòng 197) trả về hằng số theo loại activity (hoặc `final_review`), nâng lên tối thiểu 20 bằng `at_least_minimum()`. Docstring: "The same for every document: `state` is accepted for callers' convenience."

### 1.2 `build_scheduling_context()` — `backend/study_planner_service.py:404`

```python
def build_scheduling_context(owner_id, plan_id, now=None, utc_offset=None, availability=None) -> SchedulingContext:
    if not study_planner_store.get_plan(owner_id, plan_id):
        raise ValueError("Study plan not found.")
    now = now or datetime.now()
    materials = []
    for material in study_planner_store.list_materials(owner_id, plan_id):
        state = get_document_study_state(owner_id, material["document_id"], plan_id=plan_id)
        if state is not None:
            materials.append(MaterialContext(material=material, state=state))
    return SchedulingContext(
        owner_id=owner_id, plan_id=plan_id, now=now, utc_offset=utc_offset, materials=tuple(materials),
        availability=tuple(study_planner_store.list_availability(owner_id) if availability is None else availability),
        busy_sessions=tuple(study_planner_store.list_busy_sessions(owner_id, start_from=now.date().isoformat())),
    )
```

Dữ liệu lấy:

- `materials`: mỗi dòng `study_plan_materials` + `DocumentStudyState`; tài liệu đã bị xóa thì bỏ qua.
- `availability`: availability của user, hoặc danh sách được truyền vào (đã kèm Google busy).
- `busy_sessions`: session của **mọi plan** đang chiếm thời gian từ hôm nay (`list_busy_sessions`); session đã bấm giờ của plan bị archive không còn chặn.
- `now`: giờ địa phương naive của learner; `utc_offset`: lệch UTC của learner. Không bao giờ suy ra múi giờ từ server (docstring). `_parse_local_now()` (`study_plan_api_service.py:175`) tính `now = UTC hiện tại + utc_offset_minutes`; `utc_offset_minutes` được kiểm tra trong `_validate_utc_offset()` (−720..840, bước 15).
- Hàm không ra quyết định lập lịch nào.

### 1.3 Chuỗi activity theo learning state — `_build_steps()` (`study_scheduler.py:236`)

Mỗi step có: `activity_type`, `reason_code`, `message`, `duration`, `kind` (`learn | finish | review | final`), `earliest`, `latest`, `gap_days` (khoảng cách tối thiểu với step trước của cùng tài liệu), `artifact_id`, `metadata` (có thể chứa `preparation`).

Ràng buộc chung:

- Deadline đã qua → trả `[]`.
- `latest` = deadline − 1 ngày (hoặc hết horizon nếu không deadline).
- `final_start` = deadline − `final_review_window_days` (2).
- Summary/flashcards đã được tạo nhưng chưa có session planner hoàn thành vẫn là một step học (docstring).
- Thiếu tài nguyên → step "chuẩn bị" (`preparation`): `generate_summary`, `create_flashcards`, `create_quiz`. Planner không tự tạo gì; session mở công cụ tương ứng (`study_plan_api_service._session_tool()` dòng 405).
- Recall practice chỉ có khi có flashcard set (`has_cards`).

Chuỗi theo state (điều kiện khớp đầu tiên):

1. `marked_completed`: chỉ final review (nếu có deadline).
2. `quiz_in_progress`: một step `quiz`, kind `finish`, reason `quiz_in_progress`, artifact là quiz đang làm; tiếp theo là review sau quiz (gap 2) nếu không có deadline.
3. `no_study_activity`/`study_started` **và đã có quiz chưa làm** (`latest_quiz_status == "not_started"`):
   - summary (hoặc generate_summary) nếu chưa học,
   - flashcards nếu có thẻ và chưa học (không yêu cầu tạo flashcards mới vì quiz đã tồn tại),
   - quiz đó (gap `quiz_gap_after_learning_days` = 1 nếu trước đó có step học),
   - review sau quiz (gap 2) — chỉ khi **không** có deadline (`review_after_quiz()`).
4. `no_study_activity`/`study_started` **và chưa có quiz**:
   - summary (hoặc generate_summary),
   - flashcards (hoặc create_flashcards — quiz mới cần flashcards),
   - quiz với `preparation = "create_quiz"` ("create a first quiz in the Quiz tab and take it"), gap 1,
   - review sau quiz (gap 2), chỉ khi không có deadline.
5. **Đã có điểm quiz** (quiz được làm **trước** khi lập plan) — chỉ còn hai trường hợp, chia ở mốc 60%:
   - **< 60%** (`low_quiz_score`, stage `low_score`): Review (ôn câu sai) → Flashcards (recall practice nếu có thẻ; nếu chưa có thẻ thì step `create_flashcards`) → Quiz Retry (gap `low_score_retry_gap_days` = 1, artifact là quiz đó).
   - **≥ 60%** (`moderate_quiz_score` hoặc `strong_quiz_score`, stage `passed_score`): Review (ôn ý chính) → Flashcards. Không có Quiz Retry.
   - Không còn các mức cũ (< 40%, 60–79%, ≥ 80%), không còn `light_review`, review lần hai hay ngày ôn theo khoảng cách lặp lại.
   - Plan có điểm **không** thêm final review (hàm trả về ngay sau chuỗi trên).
6. Không có điểm và có deadline: thêm **final review** ở cuối (xem mục 7).

Điểm quiz **sau** khi plan đã được tạo không tạo lại chuỗi này cho plan đó — xem quy tắc "sau quiz" ở 1.11.

7. Final review (chỉ cho chuỗi chưa có điểm, khi có deadline): thêm ở cuối (kind `final`, reason `final_review`, 45 phút, earliest = `final_start`, latest = deadline − 1).

Reason code đã lưu (`study_scheduler_contracts.py`): `new_material`, `deadline_approaching` (step học khi deadline ≤ `deadline_approaching_days` = 3), `review_due`, `low_quiz_score`, `flashcard_review_due`, `final_review`, `quiz_in_progress`, `rescheduled`, `retrieval_practice`. Nhãn hiển thị trong `REASON_LABELS`.

#### Combined session — `_combine_steps()` (`study_scheduler.py:450`) + `backend/study_combined_sessions.py`

Bật trong `PLANNER_CONFIG` (`combine_sessions=True`).

- Cặp được phép (`COMBINED_PAIRS`): (summary, flashcards), (summary, quiz), (flashcards, quiz); `quiz_retry` tính như `quiz` (`pair_kind()`).
- Chia phút mặc định 35 (`COMBINED_SPLITS`): summary+flashcards 20+15, summary+quiz 15+20, flashcards+quiz 15+20.
- `combined_minutes()`: quiz gần nhất < 60% → phần đầu +5 (40 phút); daily target ≤ 60 hoặc quiz ≥ 80% → phần đầu −5 (30 phút).
- Khi nào gộp (`combine_pairs()`, `_pairable()`):
  - luôn gộp cặp liền nhau không có gap ngày,
  - cặp có gap ngày chỉ gộp khi thiếu thời gian: `under_time_pressure()` — deadline gần (≤ 3 ngày) hoặc số ngày / số step còn lại < 1.5 (`COMBINED_TIGHT_DAYS_PER_STEP`),
  - không bao giờ gộp step kind `finish` hoặc `final`, cặp không thuộc 3 cặp trên (vd review), hoặc cặp `create_flashcards` + `create_quiz`,
  - tham lam từ step đầu, các cặp không chồng nhau → combined xen kẽ với session đơn.
- Lưu: một dòng `study_sessions` với `activity_type` = step đầu và `steps_json` chứa 2 step (mỗi step có phút, `status` pending/completed); `validate_steps()` kiểm tra tổng phút = thời lượng session.

### 1.4 `plan_schedule()` — thuật toán và thứ tự bước (`study_scheduler.py:770`)

```python
def plan_schedule(context, config=DEFAULT_CONFIG) -> ScheduleResult:
    if not config.spread_sessions:
        return _allocate(context, config, spread=False)
    paced = _allocate(context, config, spread=True)
    if paced.capacity.shortfall_minutes:
        packed = _allocate(context, config, spread=False)
        if packed.capacity.shortfall_minutes < paced.capacity.shortfall_minutes:
            return packed
    return paced
```

(Trích nguyên văn `study_scheduler.py:770-781`, bỏ docstring. Logic: chạy bản có pacing; nếu còn thiếu phút thì chạy thêm bản xếp sớm nhất; chọn bản thiếu ít hơn.)

Các bước trong `_allocate()` (dòng 784):

1. **Đồng hồ:** `resolve_clock(context.now, context.utc_offset)` → `today`.
2. **Horizon** — `_horizon_end()` (dòng 494): deadline xa nhất − 1 ngày; nếu có tài liệu không deadline thì ít nhất `today + default_horizon_days (14)`; không quá `today + max_horizon_days (42)`.
3. **Step theo tài liệu:** `_build_steps()` cho mỗi material; tạo `_DocumentPlan` (gồm deadline, target).
4. **Thời gian rảnh** — `_free_by_date()` (dòng 594) dựa trên `study_time.free_minutes_by_date()` (dòng 77):
   - gộp slot theo ngày + slot lặp theo thứ,
   - trừ Google busy (`busy=True`),
   - trừ phần đã qua của hôm nay (làm tròn lên lưới 30 phút, `GRID_ALIGNMENT_MINUTES`),
   - trừ mỗi busy session cộng đệm `session_gap_minutes` trước và sau.
5. **Capacity ngày:** `daily_capacity[day] = min(daily_target_minutes, tổng phút rảnh)`. Ngày **usable** = capacity ≥ 20 (`MIN_SESSION_MINUTES`).
6. **Dời cửa sổ final rỗng** — `_widen_empty_final_windows()` (dòng 646): nếu cửa sổ final review không có ngày usable, earliest dời về ngày usable cuối cùng trước đó, không sớm hơn deadline − `final_review_fallback_days (4)`, không bao giờ vào/sau deadline.
7. **Pacing** (chỉ khi `spread=True`) — `_pace_days()` (dòng 680), xem 1.6.
8. **Duyệt từng ngày** `today → end`:
   - Step có `latest < day` mà chưa đặt → vào `unscheduled` (trừ final đã được quiz trong cửa sổ đáp ứng — `final_satisfied_by_retrieval()`).
   - Lặp đặt session cho đến khi không đặt thêm được:
     - `ready` = tài liệu có step hiện tại, `ready_date() <= day` (earliest và gap; final review không cùng ngày ngay sau quiz), và số session của tài liệu trong ngày < `max_sessions_per_document_per_day (2)`.
     - Khi spread: giữ tài liệu nếu (không được pace) hoặc `_short_of_time()` hoặc (đã tới ngày pace **và** `_spread_allows()`).
     - Tính `_priority()` cho mỗi tài liệu ready; sắp xếp giảm dần, hòa thì theo deadline gần hơn rồi `document_id`.
     - Duyệt theo thứ tự, lấy step đầu tiên thỏa:
       - `used + duration ≤ daily_target_minutes`,
       - session heavy (`summary`, `quiz`, `quiz_retry`) chỉ khi số heavy trong ngày < `max_heavy_sessions_per_day (2)`,
       - break: `heavy_gap_minutes (30)` nếu heavy liền heavy, ngược lại `session_gap_minutes (20)` (khi learner đã lưu preference: cả hai = `break_minutes`),
       - `_find_slot()` tìm chỗ đủ dài sau cursor, căn lưới `slot_alignment_minutes (5)`.
     - Tạo `ProposedSession` (có `priority_snapshot = round(score, 4)` và `steps` nếu combined); cập nhật cursor, phút đã dùng, `sessions_by_day`, `last_date`, `last_activity`, chuyển sang step tiếp theo.
9. Hết horizon: step còn lại → `unscheduled`.
10. **CapacityReport** (`study_scheduler_contracts.py:154`): `required_minutes`, `scheduled_minutes`, `shortfall_minutes`, `schedulable_minutes` (tổng capacity đã giới hạn bởi daily target), `available_minutes` (phút rảnh thô), `status` = `on_track` nếu shortfall = 0, ngược lại `at_risk`, và danh sách `unscheduled`.

### 1.5 Quy tắc ưu tiên — `_priority()` (dòng 560), `base_priority()` (525), `_guardrails()` (533)

Base score (trọng số mặc định trong `SchedulerConfig`):

```
base = 0.35 * deadline_urgency
     + 0.35 * review_urgency
     + 0.20 * performance_need
     + 0.10 * workload
```

- `deadline_urgency = clamp(1 − (deadline − day).days / urgency_horizon_days(14), 0, 1)`; không deadline = 0.
- Có `target_date`: `deadline_urgency = max(deadline_urgency, 0.5 × target_urgency)` (`target_urgency_weight = 0.5`).
- `review_urgency` theo kind: learn 0.3, finish 0.9, review 0.7, final 1.0; step `review` cộng thêm 0.1 cho mỗi ngày quá `earliest`, tối đa 1.0.
- `performance_need` theo `state_reason.code`: low_quiz_score 1.0, moderate_quiz_score 0.6, quiz_in_progress 0.5, study_started 0.5, no_study_activity 0.5, strong_quiz_score 0.2, marked_completed 0.1.
- `workload = remaining_minutes của tài liệu / max remaining_minutes của mọi tài liệu`.

Guardrails cộng thêm (không thay thế base):

- Công bằng:
  - −0.15 (`same_day_penalty`) × số session tài liệu đã có trong ngày,
  - +0.15 (`starvation_boost`) nếu tài liệu chưa được xếp lần nào hoặc đã ≥ 3 ngày (`starvation_days`) không có session.
- Khả thi (chỉ tài liệu có deadline):
  - +0.5 (`pressure_boost`) nếu phút còn cần / capacity còn lại đến `latest` ≥ 0.5 (`pressure_threshold`), hoặc không còn capacity,
  - +1.0 (`critical_boost`) nếu số ngày còn capacity ≤ số ngày cần (1 + tổng gap của các step sau),
  - +1.0 (`last_chance_boost`) nếu không ngày nào sau hôm nay (đến `latest`) còn đủ chỗ cho step (`_last_chance()`).

### 1.6 Pacing, phân bổ thời gian và break

- `_pace_days()` (dòng 680):
  - Sắp tài liệu theo (deadline, target, document_id) → `rank`.
  - `spread_end()` (dòng 661): deadline cứng → ngày trước cửa sổ final; có target sớm hơn → target; flexible → `today + flexible_spread_days(7) − 1`.
  - Chỉ pace step kind `learn` và `review` (`_PACED_KINDS`); `finish` và `final` giữ ngày riêng.
  - Tài liệu flexible ít ngày usable: kéo dài đến khi đủ một ngày/step trong horizon.
  - Step thứ i trong k step nhận ngày usable ở vị trí `int(i * N/k + offset + 0.5)` trong N ngày usable; `offset = min(rank / số_tài_liệu × interval, rank)`; tài liệu đã có điểm quiz (step đầu là review) thì offset 0.
  - Ngày pace không sớm hơn `earliest` của step.
- Mọi tài liệu (có hay không có deadline) đều được pace — đây là chiến lược Balanced, chiến lược duy nhất. (`spread_sessions=False` chỉ còn là công tắc nội bộ của engine, dùng làm bản xếp sớm nhất dự phòng trong `plan_schedule()` và trong test; người học không chọn được.)
- `_short_of_time()` (dòng 705): bỏ pacing khi phút cần / capacity còn lại ≥ 0.5 hoặc số ngày còn lại < số ngày cần (một ngày/step + gap dư).
- `_spread_allows()` (dòng 721): ưu tiên tối đa một session/tài liệu/ngày; cho phép session thứ hai trong ngày chỉ khi số ngày usable còn lại trong spread window < số step còn lại.
- Phân bổ ngày: "availability là sự cho phép, không phải nghĩa vụ" — tối đa `daily_target_minutes` (mặc định 90)/ngày dù rảnh nhiều hơn.
- Break: 20 phút giữa hai session, 30 phút giữa hai heavy session (mặc định engine); với preference đã lưu, cả hai bằng `break_minutes`. Đệm cũng áp dụng quanh session đã có.

### 1.7 Khoảng cách giữa các bước

- Không còn spaced repetition theo điểm: `review_intervals`, `review_interval_days()`, review lần hai và `light_review` đã bị gỡ.
- Quiz đầu tiên cách bước học trước ít nhất 1 ngày (`quiz_gap_after_learning_days`).
- Review sau quiz (plan chưa có điểm, không deadline): 2 ngày sau quiz (`post_quiz_review_gap_days`).
- Quiz Retry (điểm < 60%): ít nhất 1 ngày sau bước trước (`low_score_retry_gap_days`).
- Final review trong 2 ngày trước deadline; không cùng ngày ngay sau quiz (`ready_date()`); nếu quiz/quiz_retry đã nằm trong cửa sổ final thì final review được xem là đã đáp ứng (`retrieval_activities`).
- Mốc thời gian quiz (`completed_at`) đổi sang lịch địa phương bằng `local_date()`; không biết offset thì dùng ngày UTC.

### 1.8 Thiếu giờ rảnh, lịch chồng lấn, deadline không khả thi

- Chồng lấn:
  - session của mọi plan + Google busy bị trừ khỏi thời gian rảnh, có đệm break;
  - khi đổi lịch, store kiểm tra lại overlap trong transaction (`study_planner_store.reschedule_session`, mã lỗi `slot_taken` trong `SessionTransitionError`).
- Deadline đã qua (theo ngày địa phương của learner): `_schedule_plan()` (`study_plan_api_service.py:210`) báo 400 `deadline_passed` kèm danh sách tài liệu; deadline = hôm nay vẫn hợp lệ.
- Không có tài liệu: 400 `no_materials`.
- Không có availability: warning `no_availability`.
- Tài liệu bị xóa: warning `document_missing`.
- Không đủ thời gian: **không nhồi thêm**:
  - phần không xếp được nằm trong `capacity.unscheduled`, `status = at_risk`;
  - `deadline_risks()` (`study_scheduler.py:748`) tạo warning `deadline_at_risk` cho từng tài liệu: `unscheduled_count`, `shortfall_minutes`, `final_review_missing`, `activities`, `scheduled_count`, `last_scheduled_start`;
  - có thể confirm plan một phần; nếu không xếp được session nào → 400 `nothing_to_schedule`.
- `plan_schedule()` dùng bản xếp sớm nhất nếu bản pacing thiếu nhiều hơn → pacing không làm mất session.
- Reschedule thủ công (`reschedule_session()`, `study_plan_api_service.py:560`): tìm slot đầu tiên trước deadline (`find_next_slot()`); chỉ khi không còn chỗ (hoặc deadline đã qua) mới đặt sau deadline trong horizon, trả `after_deadline=true`; không có chỗ → 409 `no_available_slot`. Có `target_start`/`duration_minutes` (kéo trên lịch / form Edit) → kiểm tra bằng `study_placement.validate_window()`, đánh dấu `manual_edit`.

### 1.9 Preview và Confirm

Route (`api/planner_v2.py`):

- `POST /api/planner/plans/{plan_id}/preview` → `study_plan_api_service.preview_plan()` (dòng 304).
- `POST /api/planner/plans/{plan_id}/confirm` → `confirm_plan()` (dòng 342).
- Body chung `PlanScheduleRequest`: `utc_offset_minutes` (bắt buộc), `local_now` (tùy chọn), `placements` (tối đa 100: `candidate_key` + `scheduled_start`); `extra="forbid"` nên client không gửi được session.

Preview:

- `_schedule_plan()` → `build_scheduling_context()` → `plan_schedule(context, study_preferences.scheduler_config(owner))` → `study_placement.apply_placements()` (áp các chỗ learner đã kéo, cái nào không hợp lệ vào `placements.rejected`).
- **Không lưu gì**; response `persisted: false`, `sessions` (mỗi session có `candidate_key`, `placed`), `capacity`, `placements`, `warnings`.

Confirm — **có tính lại lịch**:

- Plan đã có session active → 409 "This plan is already confirmed." (`count_active_plan_sessions`).
- Server chạy lại `_schedule_plan()` từ dữ liệu của server; placement không còn hợp lệ → 409 `placement_rejected`, không lưu gì.
- Kiểm tra mọi session mới ≥ 20 phút (`_require_new_session_lengths`).
- `study_planner_store.confirm_plan_sessions()` (dòng 1097): `BEGIN IMMEDIATE`, kiểm tra lại không có session active, `executemany` vào `study_sessions`, chèn một dòng `schedule_runs` (reason `confirm`), commit — tất cả hoặc không gì; hai lần confirm đồng thời không thể cùng thành công (`PlanAlreadyConfirmedError`).
- Dữ liệu lưu mỗi session (`ProposedSession.to_session_record()` + schema `study_sessions`): `session_id`, `owner_id`, `plan_id`, `document_id`, `activity_type`, `artifact_id`, `scheduled_start`, `scheduled_end`, `duration_minutes`, `status` (`scheduled`), `reason` (chỉ mã), `priority_snapshot`, `steps_json` (combined), `rescheduled_from`, `manual_edit`, `started_at`, `completed_at`, `created_at`, `updated_at`.
- Sau khi lưu: `_with_calendar_sync()` đẩy lên Google Calendar nếu đã kết nối; lỗi đồng bộ không hủy việc lưu.
- Response `persisted: true`, `schedule_run_id`, `sessions`, `capacity`, `warnings`.

Frontend: `plannerPlanUrl("/preview")` (`frontend/js/planner.js:1505`, `:1736`), `plannerPlanUrl("/confirm")` (`:1527`, `:1855`).

Vòng đời session (`study_planner_store._TRANSITIONS`): `start` (scheduled → in_progress), `complete` (in_progress → completed), `skip` (scheduled/in_progress → skipped); combined: `complete_session_step()`. Session đã quá giờ không start được (409 `session_missed`, `start_session()` dòng 472).

### 1.10 Progress có ảnh hưởng đến lịch tương lai không — Có, theo 3 cơ chế

1. **State được dựng lại mỗi lần tính:** mọi preview/adaptation/candidate gọi lại `get_document_study_state()` → step đã học (`completed_activities`) bị bỏ; với plan mới, điểm quiz mới nhất chọn chuỗi step (mục 1.3).
2. **Quiz tự hoàn thành session:** sau khi chấm bài, `complete_quiz_from_attempt()` (`study_plan_api_service.py:522`) hoàn thành session/step quiz tương ứng (`study_planner_store.complete_quiz_activity`).
3. **Adaptation** — xem 1.11.

Ngoài ra `list_live_candidates()` liệt kê các activity scheduler còn muốn nhưng chưa có session (Study Queue) kèm `queue_reason`. Với tài liệu mà session được tạo **trước** quiz hoàn thành gần nhất (`planned_before_quiz()`), Study Queue chỉ đề xuất các follow-up còn thiếu của quiz đó (`after_quiz_followups()`: Review + Quiz Retry nếu < 60%, không gì nếu ≥ 60%), giống adaptation; `place_live_candidate()` (dòng 682) đặt một candidate vào giờ learner chọn (kiểm tra, ghi nguyên tử; plan đổi giữa chừng → 409).

Một plan đã confirm **không** được tính lại toàn bộ (confirm lần hai → 409); thay đổi sau đó đi qua adaptation.

### 1.11 Adaptation — `backend/study_adaptation.py`

Nguyên tắc (docstring đầu file):

- Chỉ đề xuất; chỉ session tương lai (`status='scheduled'`, bắt đầu ≥ now) của tài liệu liên quan mới được thay đổi.
- Session completed / in_progress / skipped / missed / rescheduled là lịch sử, không bị đụng tới, vẫn chiếm thời gian.
- Step cần có lấy từ chính `_build_steps()` của scheduler; session hiện có được khớp vào step trước, chỉ cái không còn hợp thì dời, chỉ cái thiếu thì thêm, chỉ cái lỗi thời thì hủy (`_reconcile_document()` dòng 287).
- Session mới/dời: trong availability, không chồng busy (có đệm), tôn trọng capacity ngày, giới hạn heavy, giới hạn mỗi tài liệu/ngày, khoảng cách ngày, không sau deadline (không vừa → warning).
- Session `manual_edit` không bao giờ bị dời/đổi/hủy; nếu không còn hợp lệ chỉ cảnh báo `manual_session_conflict` (`_warn_manual()`).
- Xác định: cùng input cùng output.

Trigger (`TRIGGER_KINDS`, `AdaptationTrigger`) và xử lý trong `propose_adaptation()` (dòng 457):

- `quiz_completed` (cần `document_id`) — **chỉ thêm, không bao giờ dời/hủy/ghi đè** session đã confirm, không đụng session đã hoàn thành:
  - Điểm ≥ 60%: lịch giữ nguyên ("your schedule stays as it is").
  - Điểm < 60%: giữ mọi session hiện có, đề xuất thêm một **Review (30 phút)** và một **Quiz Retry (30 phút)** (`after_quiz_followups()` trong `study_scheduler.py:464`, đặt bởi `_add_followups()` dòng 440). Review/Retry đã có sẵn và còn sắp tới sau thời điểm quiz (kể cả trong combined session) được dùng lại; chỉ thêm cái còn thiếu, Review trước Retry (Retry sau Review, ưu tiên ngày Review + 1). Không trùng lặp Review/Retry.
  - Session mới tôn trọng availability, Google Calendar busy, capacity ngày và deadline (muộn nhất deadline − 1, hoặc hôm nay + horizon mặc định). Không vừa → warning `no_slot_before_deadline` / `no_available_slot` với thông điệp rõ ràng ("No free time for a … session … Your other sessions were kept as they are …"); các session khác giữ nguyên.
  - Chưa có quiz hoàn thành → warning `no_completed_quiz`.
- `session_missed` / `session_skipped` (cần `session_id`): chỉ thêm đúng một session thay thế cho activity đó (`replaces` = session cũ, ghi `rescheduled_from`); nếu step không còn cần → lý do "no longer needed"; đã được thay rồi → báo.
- `deadline_changed` (cần `document_id`): tính lại step với deadline mới, thêm/dời/hủy; deadline đã qua → warning.
- `materials_added`: chỉ tạo session cho tài liệu chưa có session nào trong plan, trong thời gian rảnh; session cũ giữ nguyên.
- `availability_changed`: chỉ dời các session không còn nằm trong availability hoặc bị chồng; không thêm, không hủy.

Mức độ (`AdaptationConfig`): `small` nếu ≤ 2 thay đổi (`small_max_changes`) và ≤ 1 tài liệu (`small_max_documents`), ngược lại `large`.

API:

- `POST /api/planner/plans/{plan_id}/adaptation/preview` → `propose_adaptation()` (`study_plan_api_service.py:750`): chỉ đọc.
- `POST /api/planner/plans/{plan_id}/adaptation/apply` → `apply_adaptation()` (dòng 758): server tính lại đề xuất; không có thay đổi → `applied=false`; `large` **hoặc** trigger `quiz_completed` (follow-up sau quiz luôn qua Preview → Confirm) mà không có `confirm=true` → `requires_confirmation=true`, không ghi gì; ngược lại ghi nguyên tử bằng `study_planner_store.apply_adaptation_changes()` (kèm `plan_sessions_fingerprint` để phát hiện plan đã đổi), rồi đồng bộ Google Calendar.

Frontend kích hoạt (`frontend/js/planner.js`):

- `plannerAdaptAfterQuiz()` (khoảng dòng 1031): sau khi nộp quiz, với mỗi plan active chứa tài liệu → `plannerAdapt(plan, {kind: "quiz_completed"})`.
- `plannerRescheduleThroughAdaptation()` (khoảng dòng 1017): session quá giờ → `session_missed`.
- Đổi availability trên plan đã confirm → `availability_changed` sau 800 ms (dòng 1775).
- Đổi deadline → `plannerSuggestAdaptation(..., "deadline_changed")` (dòng 1788, 1830).
- Thêm tài liệu vào plan đã accept → `adaptation/preview` với `materials_added` (dòng 169–177).
- `plannerAdapt()`: gọi `/adaptation/apply`; `applied` → toast + refresh; `requires_confirmation` → review trên lịch (desktop) hoặc panel; sau quiz, nếu Review/Retry không vừa lịch thì hiện thông điệp warning bằng toast; mỗi plan chỉ một adaptation chạy cùng lúc (`plannerAdaptingPlans`).

### 1.12 Ví dụ minh họa input → output

**Đây là ví dụ minh họa thuật toán, không phải kết quả thí nghiệm.** Output được tạo bằng cách chạy chính `plan_schedule(context, PLANNER_CONFIG)` trên dữ liệu giả (script đặt ngoài repo, không sửa code).

Input:

- Now: thứ Hai 2026-11-09 08:00, UTC+7.
- Availability: lặp thứ Hai đến thứ Sáu, 19:00–21:00 (120 phút/ngày).
- Preferences: mặc định (`PLANNER_CONFIG`: 90 phút/ngày, break 20, combined bật; chiến lược luôn là Balanced).
- Tài liệu A "Operating Systems": chưa có summary, flashcards, quiz (`no_study_activity`); deadline 2026-11-16.
- Tài liệu B "Databases": đã có summary và 20 flashcards, chưa có quiz (`study_started`); không deadline.

Output (6 session):

1. Thứ Hai 09/11, 19:00–19:35 — A — combined: generate summary (20) + create flashcards (15) — 35 phút — reason `new_material` — priority 0.63.
2. Thứ Ba 10/11, 19:00–19:35 — B — combined: summary (20) + flashcards (15) — 35 phút — `new_material` — 0.455.
3. Thứ Tư 11/11, 19:00–19:35 — A — quiz ("create a first quiz in the Quiz tab and take it") — 35 phút — `new_material` — 0.53.
4. Thứ Năm 12/11, 19:00–19:35 — B — quiz (tạo quiz đầu tiên rồi làm) — 35 phút — `new_material` — 0.305.
5. Thứ Sáu 13/11, 19:00–19:45 — A — final review — 45 phút — `final_review` — 3.325.
6. Thứ Hai 16/11, 19:00–19:30 — B — review sau quiz — 30 phút — `review_due` — 0.7.

Capacity: `on_track`; required = scheduled = 215 phút; shortfall 0; schedulable 990 (11 ngày làm việc trong horizon × 90); available 1320 (11 × 120).

Giải thích theo code:

- Horizon: deadline A − 1 = 15/11, nhưng B không deadline → tối thiểu 14 ngày → 23/11.
- Priority 0.63 của A ngày 09/11: deadline_urgency = 1 − 7/14 = 0.5 → 0.175; review_urgency (learn) 0.3 → 0.105; performance (no_study_activity) 0.5 → 0.1; workload = 115/115 = 1 → 0.1; base 0.48; + starvation 0.15 (chưa có session) = 0.63. Không có pressure/critical/last-chance boost (115 phút cần / 450 phút capacity < 0.5).
- Combined: hai step học đầu của A/B không có gap → gộp 20+15. Quiz có gap 1 ngày và không bị thiếu thời gian (7 ngày / 3 step ≥ 1.5) → không gộp.
- Final review A: cửa sổ 14–15/11 là cuối tuần, không có giờ rảnh → `_widen_empty_final_windows()` dời về thứ Sáu 13/11 (deadline − 3 ≤ 4).
- Pacing A: spread_end = 12/11 (trước final 13/11); 4 ngày usable 09–12, 2 step → vị trí 0 và 2 → 09/11 và 11/11. Vì vậy A không có session ngày 10/11.
- Pacing B (rank 1): spread_end = 15/11; 5 ngày usable 09–13, 3 step, offset ≈ 0.83 → 10/11, 12/11, 13/11; nhưng review có gap 2 ngày sau quiz (12/11) → sớm nhất 14/11 (thứ Bảy, không rảnh) → thứ Hai 16/11.

### 1.13 Chưa tìm thấy / chưa chắc chắn (Planner)

- Không có ước lượng workload theo độ dài/độ khó tài liệu cho Planner v2; thời lượng là hằng số theo activity.
- `familiarity` không ảnh hưởng lịch.
- Dữ liệu ôn flashcard (review/mastery) chưa được lưu nên không ảnh hưởng lịch.
- Không có lựa chọn chiến lược lập lịch (chỉ Balanced) và không có spaced repetition theo điểm (xem 1.1d, 1.7).
- Hàm `_topic_workload_score()`/`allocate_topic_minutes()` chỉ thuộc planner cũ, không thuộc luồng frontend hiện tại.

---

## 2. RAG CHATBOT

### 2.1 Endpoint và các service được gọi

- `POST /api/conversations/{conversation_id}/messages` — `backend/api/conversations.py:138`, hàm `conversation_message()`:
  - Message rỗng → 400.
  - `prepare_generation_model(request.model_id)` (`backend/model_registry.py`): bảo đảm model đã có trong Ollama.
  - Header `Accept: text/event-stream` → `rag_service.stream_conversation_message()` (`backend/rag_service.py:340`), trả `StreamingResponse` SSE qua `_event_stream()` (mỗi `next()` chạy trong threadpool; client ngắt → cờ `cancelled`).
  - Không có header → `answer_conversation_message()` (dòng 313), JSON một lần.
  - Frontend luôn dùng stream (`frontend/js/tutor.js` → `requestTutorAnswer`, đọc bằng `frontend/js/chat_stream.js:readTutorAnswerStream`).
- Sự kiện SSE: `{"type":"start","model"}` → nhiều `{"type":"delta","text"}` → `{"type":"done", user_message, assistant_message, answer, model, grounding_status, citations}`; lỗi sau khi đã bắt đầu → `{"type":"error","message"}`.
- Các route conversation khác: `POST /api/conversations` (tạo; `new_conversation=false` dùng lại conversation của tài liệu), `GET /api/conversations`, `GET/PATCH/DELETE /api/conversations/{id}`, `PUT /api/conversations/{id}/sources`.
- `_validate_conversation_document_ids()` (dòng 46): **mỗi conversation đúng một tài liệu** đã index.

### 2.2 Model đang cấu hình

- Embedding: `EMBEDDING_MODEL = "bge-m3"` (`config.py`), `EMBEDDING_DIMENSIONS = 1024`; gọi qua `langchain_ollama.OllamaEmbeddings` (`backend/vector_store.py:_embeddings()`, cache một client/process).
- Sinh văn bản: `CHAT_MODEL = "hf.co/bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M"` (`config.py`).
  - Model id công khai mặc định `DEFAULT_GENERATION_MODEL = "qwen-2.5-7b"`; `resolve_generation_model()` (`model_registry.py:134`) chuyển id → tham chiếu Ollama.
  - Allowlist mặc định `GENERATION_MODELS = qwen-2.5-7b, gemma3-12b` (khi `LLM_BACKEND=ollama`); Gemma 3 12B (`gemma3:12b-it-q4_K_M`) được pull khi dùng lần đầu, không pull lúc khởi động Kaggle (`deployment/start_kaggle.sh`).
  - Client chat: `_chat_model()` (dòng 264): `ChatOllama(model, temperature=0, num_ctx=CHAT_NUM_CTX (16384), num_predict=CHAT_MAX_TOKENS (1024), keep_alive=GENERATION_KEEP_ALIVE ("30m"))`.
  - `ChatOllama` import từ `backend/llm_backend.py`: mặc định là `langchain_ollama.ChatOllama`; `LLM_BACKEND=vllm` (tùy chọn) chuyển sang vLLM OpenAI-compatible chỉ cho Qwen 2.5 7B; embedding luôn ở Ollama.

### 2.3 Retrieval

Hàm `_retrieve_conversation_docs()` (`rag_service.py:111`):

```python
vectorstore = load_vectorstore()
source_filter = _chroma_filter(owner_id, document_ids, topic_id)   # {"$and": [{"owner_id": ...}, {"document_id": ...}]}
ranked_docs = vectorstore.similarity_search_with_score(question, k=TOP_K, filter=source_filter)
ranked_docs.sort(key=lambda item: item[1])     # khoảng cách tăng dần
# khử trùng theo (source, page, chunk, page_content), giữ tối đa TOP_K
```

- Vector store: `vector_store.get_vectorstore()` (dòng 311):
  - Không có `DATABASE_URL` → Chroma local (`langchain_chroma.Chroma`, `persist_directory=VECTORSTORE_DIR`, collection `study_documents`).
  - Có `DATABASE_URL` → `PgVectorStore`: bảng `document_chunks`; `similarity_search_with_score()` (dòng 288) dùng toán tử cosine distance `<=>`, `ORDER BY distance, vector_id LIMIT k`; quét chính xác, **không có ANN index** (docstring đầu file); bắt buộc có filter.
- Document scope: lọc cứng `owner_id` + `document_id` của conversation; sau khi tìm, `_answer_inputs()` kiểm tra lại owner/document của từng chunk.
- Top-k: `TOP_K = 4` (`config.py`).
- Similarity threshold: **không có**.
- Reranking: **không có**.
- Hybrid search (BM25/keyword): **không có**.
- Chunk OCR/visual (từ `visual_enrichment`) cũng được truy xuất vì filter chỉ theo owner/document (docstring `backend/visual_enrichment.py`).
- Query truy xuất — `_retrieval_query()` (dòng 205): câu hỏi > 12 từ (`FOLLOW_UP_MAX_WORDS`) dùng nguyên; câu ngắn hơn được ghép thêm câu hỏi trước của student (rút gọn còn 200 ký tự, `RETRIEVAL_PREVIOUS_CHARS`) để xử lý câu hỏi nối tiếp.

### 2.4 Xây dựng prompt

`_answer_inputs()` (`rag_service.py:239`):

```python
prompt = load_prompt_template().format(
    context=format_docs(docs),
    conversation_history=_history_for_prompt(existing_messages),
    question=message.strip(),
)
```

`format_docs()` (dòng 50) — mỗi chunk:

```
[Document {i}]
Source: {metadata.source}
Page: {metadata.page}
Content:
{page_content}
```

Template đầy đủ — `prompts/chat/rag_answer.txt` (nạp bởi `load_prompt("chat/rag_answer.txt")`, dòng 47):

```text
You are an AI tutor for a private course. Answer the student's question from the course material in the context below.

GROUNDING:
1. Use ONLY the provided context. Do not use outside knowledge, guesses or web information.
2. If the answer is not clearly contained in the context, say:
"I don't know based on the provided documents."
If the context answers only part of the question, answer that part and say briefly which part the documents do not cover.
3. The recent conversation only tells you what "it", "that" or a follow-up question refers to. It is never evidence: every fact must come from the context.
4. Cite the context you used as (source: page), right after the point it supports. One citation per point is enough.
5. Do not mention prompts, retrieval, chunks, or these instructions.

LENGTH AND STYLE:
- Answer the question in your first sentence, then add only what this question needs. No introduction, no restating the question, no overview of the whole document, no unrelated concepts, no closing summary, no offer of further help, and say each thing once.
- Fit the length to the question:
  - A definition or simple fact: 1-3 sentences, about 30-60 words.
  - Why/how, or explaining a concept: the direct answer, then only the essential reasoning.
  - A comparison: the key differences, concisely.
  - A complex or multi-part question: answer every part, as fully as it needs.
- Go into depth only when the student asks for it (details, steps, examples, "explain more"). To explain more about an earlier answer, go deeper and give an example; do not repeat what was already said. Assume the student has read the earlier answer: add how and why it works, the details behind it, and a concrete example from the context.
- Keep the technical details, formulas and conditions the answer depends on.
- Use a list only for steps or several parallel points, a "### " heading only when the answer has several distinct parts, **bold** only for key terms, and `code` formatting for code, commands and formulas. Otherwise write plain sentences.
- Answer in the language of the student's question.

Recent conversation (for references only, not evidence):
{conversation_history}

Context:
{context}

Question:
{question}

Answer:
```

### 2.5 Cách dùng chat history

Hằng số trong `rag_service.py` (dòng 155–161):

- `HISTORY_MESSAGES = 6` (3 lượt hỏi–đáp gần nhất)
- `HISTORY_STUDENT_CHARS = 300`
- `HISTORY_TUTOR_CHARS = 400`
- `HISTORY_TOTAL_CHARS = 1800`
- `FOLLOW_UP_MAX_WORDS = 12`
- `RETRIEVAL_PREVIOUS_CHARS = 200`

Quy tắc:

- Tải history: `_conversation_for_answer()` (dòng 305) chỉ lấy 6 tin nhắn gần nhất, không lấy citation (`get_conversation(..., recent_messages=HISTORY_MESSAGES, include_citations=False)`).
- `_history_for_prompt()` (dòng 192):
  - Student: `Student: ...` rút gọn 300 ký tự; yêu cầu "Explain more about this quiz question" của màn hình quiz review được thu gọn còn câu hỏi quiz (`_student_text()`).
  - Tutor: `Tutor: ...` rút gọn 400 ký tự, **xóa các trích dẫn `(source: ...)`** (regex `_CITATION`) để history không trông như bằng chứng.
  - Rút gọn ưu tiên cắt ở cuối câu (`_shorten()`).
  - Nếu tổng > 1800 ký tự, bỏ dòng cũ nhất trước.
  - Không có history → `"No previous messages."`
- Vai trò: chỉ để giải nghĩa tham chiếu ("it", "that", câu nối tiếp), **không phải bằng chứng** — nêu ở comment dòng 152–154 và quy tắc 3 của prompt.
- History còn được dùng cho truy xuất qua `_retrieval_query()` (mục 2.3).

### 2.6 Gắn nguồn

- Trong câu trả lời: prompt yêu cầu ghi `(source: page)`.
- Response: `_build_citations()` (dòng 74) trả **toàn bộ chunk đã truy xuất** (tối đa 4), mỗi cái `{sourceId, title (tên file), page, content}` — không phải chỉ chunk model thực sự trích.
- Lưu: `_stored_citations()` (dòng 288) đặt `document_id = title`, `chunk = ""`.

### 2.7 Fallback khi không đủ context

- Conversation không có tài liệu → `NO_MATERIAL_ANSWER` = "I don't know based on the provided documents. Select at least one material for this conversation." (không gọi LLM).
- Không còn chunk nào sau khi lọc → `NO_CONTEXT_ANSWER` = "I don't know based on the provided documents." (không gọi LLM). Vì không có threshold, nhánh này chỉ xảy ra khi tài liệu không có chunk nào khớp filter.
- Còn lại: dựa vào quy tắc 2 của prompt (model tự trả câu "I don't know ...").
- `grounding_status` (`_grounding_status()` dòng 275): `insufficient_context` nếu câu trả lời chứa chuỗi "don't know based on the provided documents", ngược lại `supported` — xác định bằng so khớp chuỗi.
- Câu trả lời bị cắt vì `done_reason == "length"` → `_complete_answer()` (dòng 217) cắt về câu/đoạn trọn vẹn cuối.

### 2.8 Lưu conversation/message

Schema — `backend/conversation_store.py` `_initialize_schema()` + migration:

- `conversations(id, title, created_at, updated_at, owner_id)`
- `conversation_sources(conversation_id, document_id)`
- `messages(id, conversation_id, role ∈ {user, assistant}, content, grounding_status, created_at)`
- `message_citations(id, message_id, document_id, page, chunk, content)`

Thời điểm lưu:

- Stream: **chỉ lưu sau khi model sinh xong**; `add_exchange()` ghi user message + assistant message + citations + tiêu đề (cho chat mới) trong một transaction. Client hủy / generator đóng sớm / lỗi model → không lưu gì (docstring `stream_conversation_message()`).
- Không stream (`answer_conversation_message()`): lưu user message trước (`add_message`), sau đó lưu assistant message.
- Tiêu đề chat mới: `default_conversation_title()` từ câu hỏi đầu (≤ 60 ký tự, cắt theo từ).

---

## 3. DOCUMENT PROCESSING

### 3.1 Upload → extraction → chunking → embedding → indexing

1. **Route** `POST /api/sources/upload` — `backend/api/documents.py:193`, `upload_sources()`:
   - Nhận multipart `files` + tùy chọn `subject_id` / `new_subject_name`.
   - Chỉ kiểm tra đuôi `.pdf` / `.txt` (giữ basename để tránh path traversal); không kiểm tra MIME hay kích thước trong route.
   - Kiểm tra subject trước khi ghi (`_upload_subject()`).
   - Phần chặn (I/O, parse, Ollama, DB) chạy bằng `run_in_threadpool(_store_and_index_uploads, ...)`.
2. **`_store_and_index_uploads()`** (dòng 141):
   - Lấy khóa toàn cục `_INDEXING_LOCK` (mỗi lúc chỉ một upload được index).
   - Ghi file vào `DATA_DIR/users/{owner_id}/{file_name}`.
   - Gọi `ingest.index_files(saved_paths, owner_id)`.
   - Nếu có subject: gán tài liệu vào subject (`subject_store.assign_documents`, chỉ tài liệu chưa có subject).
   - Trả danh sách nguồn mới (`list_uploaded_sources`).
3. **`ingest.index_files()`** (`backend/ingest.py:343`), cho từng file:
   - `calculate_file_hash()` — SHA-256.
   - Cùng tên + cùng hash + còn vector (`has_source_vectors()`) + topic schema hiện hành → bỏ qua (`skipped_files`). Topic schema cũ → `refresh_topic_metadata()` (cập nhật metadata, không embed lại).
   - Bản PostgreSQL: upload file gốc lên Supabase Storage trước (`document_storage.upload`); lỗi giữa chừng → xóa object vừa upload (`_discard_unreferenced_object`).
   - `load_document_chunks()` (dòng 221): extraction → OCR → gắn metadata → chunking.
   - Không có text / không có chunk → không index file (không phải lỗi HTTP).
   - ID vector: `provenance_ids = f"{file_hash}_{i}"`, rồi `owner_vector_ids()` thêm tiền tố `{owner_id}_` (trừ user legacy).
   - `add_topic_metadata()` (dòng 188): trích topic, gán topic cho chunk, thêm `chunk_id`.
   - `vectorstore.add_documents(chunks, ids)` → embedding bge-m3 + ghi vector.
   - `delete_stale_source_vectors()` — xóa vector của phiên bản cũ.
   - `upsert_indexed_document()` — registry `indexed_documents` (hash, chunks, path, topic_schema_version, topics, object_path; PDF thêm `visual_status = "pending"`).
   - PDF: `visual_enrichment.schedule(owner_id, file_key)` — xử lý hình chạy nền.

### 3.2 Thư viện extraction

- PDF: `langchain_community.document_loaders.PyPDFLoader` (pypdf) — `load_pdf_pages()` (dòng 107): mode `plain`; nếu không dò được heading thì thử mode `layout`, chỉ dùng khi giữ ≥ 90% lượng chữ và có cấu trúc heading đáng tin (`_has_reliable_structure()`).
- TXT: `TextLoader(encoding="utf-8")`.
- Bỏ trang/tài liệu rỗng: `clean_documents()`.
- OCR: `backend/pdf_ocr.py`, RapidOCR (PP-OCRv6 tiny, ONNX Runtime CPU) — `recover_scanned_pages()` (dòng 131).
- Render trang/hình PDF: `pypdfium2` (trong `requirements.txt`; dùng trong `backend/pdf_visuals.py`).

### 3.3 Chunk size / overlap

`split_documents()` (dòng 150):

```python
RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=True)
```

`config.py`: `CHUNK_SIZE = 800`, `CHUNK_OVERLAP = 150` (đơn vị ký tự).

### 3.4 Metadata mỗi chunk

- Từ loader: `page` (PDF), `source`.
- `load_document_chunks()`: `source` (tên file), `document_id` (= tên file), `owner_id`, `file_hash`.
- Splitter: `start_index`.
- `add_topic_metadata()`: `chunk_id`.
- `TopicExtractor.map_chunks()` (`backend/topic_extractor.py:270`): `topic_id`, `topic_name`, `subtopic_id`, `subtopic_name`, `heading_path` (JSON), `structure_confidence`.
- Chunk visual (từ background job): thêm `content_type`, ID dạng `{file_hash}_visual_{n}`; bị loại khỏi các bộ đọc toàn tài liệu (Quiz, Summary, Flashcards, Planner) trong `document_retrieval._result_to_chunks()` (`VISUAL_CONTENT_TYPES`).

### 3.5 Topic extraction

- `TopicExtractor` dò heading theo quy tắc; khi độ tin cậy cấu trúc thấp (hằng `_HIGH_CONFIDENCE = 0.85` trong `topic_extractor.py:12`) gọi Qwen (`ollama_heading_refiner(CHAT_MODEL)`) phân loại heading (prompt `prompts/topics/heading_classification.txt`).
- Chỉ giữ topic có bằng chứng chunk (`resolve_topic_evidence`).

### 3.6 Bước đồng bộ và bước nền

Đồng bộ (request chờ đến khi xong, chạy trong threadpool):

- Lưu file, hash, (Supabase upload), parse, OCR các trang scan trong giới hạn `PDF_OCR_SYNC_SECONDS = 45`, chunking, topic extraction (có thể gọi Qwen), embedding, ghi vector, ghi registry.
- Docstring `upload_sources()`: "The response still waits for it, so success means it is all stored."

Nền:

- `backend/visual_enrichment.py`: sau khi upload trả về, **một daemon thread** xử lý từng hình trong PDF:
  - hình chủ yếu là chữ → chỉ OCR;
  - hình khác → thêm Vision AI nếu bật (`AI_TUTOR_VISION`), tối đa `VISION_MAX_IMAGES_PER_DOCUMENT = 40`/tài liệu;
  - kết quả lưu thành chunk bổ sung của cùng tài liệu (có source và page) để chat truy xuất và trích dẫn;
  - tiến trình lưu ở `indexed_documents.visual_status` (`pending`, `done`, `ocr_only`, `partial`).
- Trang scan vượt quá 45 s OCR đồng bộ được đọc tiếp ở worker nền (docstring `pdf_ocr.py`).
- Khởi động server: `main.py:55` chạy thread `_resume_visual_enrichment()` → `visual_enrichment.resume_pending()`.

### 3.7 OCR / Vision (ngắn)

- OCR bật mặc định: `PDF_OCR_ENABLED = true`, DPI 150, trang < 50 ký tự (`PDF_OCR_MIN_PAGE_CHARS`) được xem là có thể là bản scan; PDF có text layer đầy đủ không chạm tới OCR.
- Vision: `VISION_MODE = "auto"` (chỉ khi có GPU NVIDIA), model `qwen2.5vl:3b`, không tự tải model trừ khi `AI_TUTOR_VISION_AUTO_PULL=1` (`config.py`).

---

## 4. QUIZ, FLASHCARDS, SUMMARY

### 4.1 Flashcards

Code: `backend/api/flashcards.py`, `backend/flashcard_service.py:generate_flashcards()` (dòng 270), `backend/flashcard_store.py`.

Nguồn nội dung:

- Topic từ registry (`get_indexed_document()`); chunk theo topic bằng `document_retrieval.get_topic_chunks()` — lọc theo metadata `topic_id`, **không** tìm kiếm vector, không dùng embedding.
- Topic nào không có chunk → `ValueError` "One or more selected topics have no indexed evidence." (400).

Cách gọi model:

- Một prompt cho **tất cả topic được chọn** (`_prompt()` dòng 178; prompt `prompts/flashcards/card_generation.txt` + file ngôn ngữ), mỗi chunk có mã ngắn (alias) để model trích nguồn.
- `ChatOllama(model, format="json", num_ctx, keep_alive=GENERATION_KEEP_ALIVE, temperature, repeat_penalty)`.
- `num_ctx` theo bậc 16384 hoặc 32768 tùy độ dài prompt (`_num_ctx_for()`).
- Ngôn ngữ: `auto | english | vietnamese` (`FLASHCARD_LANGUAGES`).

Validation — `_topic_cards()` (dòng 221):

- Tối đa `FLASHCARD_MAX_CARDS_PER_TOPIC = 12` thẻ/topic.
- `source_chunk_ids` phải thuộc chunk của chính topic; `subtopic_id` (nếu có) phải thuộc topic → sai thì loại (`provenance`).
- Văn bản hợp lệ và nhất quán ngôn ngữ (`_is_well_formed_card_text`, `_is_language_consistent_card`) → sai thì loại (`quality`).
- Ngôn ngữ khác ngôn ngữ yêu cầu → loại; chế độ `auto` chỉ giữ ngôn ngữ chiếm đa số (`_keep_majority_language`).
- Trùng (front, back) → loại.
- Mọi topic được chọn phải còn ≥ 1 thẻ hợp lệ thì mới lưu.

Retry:

- `FLASHCARD_GENERATION_RETRY_LIMIT = 2` (`config.py`), có giới hạn, không vô hạn.
- Retry khi: JSON hỏng, lỗi runtime model (vd "token repeat limit reached"), cấu trúc topic sai, hoặc topic bị thiếu thẻ.
- Thẻ hợp lệ được giữ; lần sau chỉ hỏi lại topic còn thiếu.
- Mỗi lần tăng temperature/repeat_penalty: (0.1, 1.2) → (0.3, 1.4) → (0.4, 1.5) (`_GENERATION_ATTEMPT_OPTIONS`); model không đổi.
- Hết lượt mà không đủ → `FlashcardGenerationError` → HTTP 502, không lưu gì.

Lưu: `save_flashcards(identity, cards)` → bảng `flashcard_sets` và `flashcards`. `identity` gồm owner, document, `document_hash`, `topic_schema_version`, `FLASHCARD_VERSION = "grounded_flashcards_v2"`, `model_id`, `runtime_model`, `topic_ids`, `flashcard_language`.

**GET vừa đọc vừa tạo:**

- `GET /api/flashcards/{document_id}` (`flashcards_detail()`):
  - `cache_only=true`: chỉ tra cứu; không có → `{"status": "not_generated", ...}`; không gọi `prepare_generation_model` và không gọi LLM.
  - Không có `cache_only`: `prepare_generation_model()` rồi `generate_flashcards()` — trả bộ đã lưu nếu tương thích (`get_compatible_flashcards()`, `cache_hit=true`, `llm_calls=0`), **nếu chưa có thì tạo mới và lưu**.
- `POST /api/flashcards/{document_id}/regenerate`: bỏ qua cache, luôn tạo bộ mới (`regenerate=True`).
- Frontend (`frontend/js/session.js`):
  - Mở Overview/tab Flashcards: `fetchJson(flashcardsUrl("&cache_only=true"))` (dòng 38, 270).
  - `loadDocumentFlashcards(regenerate)` (dòng 284): nút Generate gọi `flashcardsUrl()` (GET không cache_only); Regenerate gọi `.../regenerate` (POST).
- Các route khác: thêm/sửa/xóa thẻ (`/cards`), và `POST /api/flashcards/{document_id}/practice-quiz` — tạo quiz luyện tập từ flashcards, **không gọi LLM** (`flashcard_quiz_service.create_flashcard_written_quiz`).

### 4.2 Quiz

Code: `backend/api/quiz_generation.py`, `backend/quiz_service.py` (`generate_quiz()` dòng 704 → `_generate_quiz()` dòng 750 → `_generate_quiz_from_units()` dòng 178), `backend/quiz_units.py`, `backend/flashcard_quiz_service.py`.

Có tạo từ flashcards trước không — **Có, bắt buộc**:

- `POST /api/quiz/generate` và `POST /api/quiz/{document_id}/regenerate` gọi `_require_flashcards()` → không có flashcards thì 409 "Create Flashcards first: a quiz is built from this document's flashcards and its text."
- `build_document_question_mix()` (`flashcard_quiz_service.py:637`) tạo **không dùng LLM** từ flashcards: matching, multi_blank (Word Bank), và một phần câu trắc nghiệm; phần trắc nghiệm còn lại là `choice_target` để LLM viết từ tài liệu.
- `choice_target = 0` → không gọi LLM (`max_calls = 0`, `quiz_service.py:260-262`).

Nguồn nội dung cho LLM:

- Phạm vi topic: `get_schema_topic_evidence()`; cả tài liệu: `get_document_chunks()` (lọc metadata, không tìm vector).
- Chunk → "study units" (`build_study_units()`), chọn trong ngân sách context (`select_context_units()`); ngôn ngữ quiz xác định trước bằng `detect_quiz_language()`.

Cách gọi model:

- `ChatOllama`, `QUIZ_NUM_CTX = 16384`, `QUIZ_MAX_NEW_TOKENS = 6400`, `keep_alive` dùng chung với Chat; mỗi lần gọi có deadline (`_generate_with_deadline()`).
- Lần 1 xin dư (12 → 14, 15 → 18, 18 → 21, 20 → 24 — docstring `_generate_quiz_from_units`).
- Nếu chưa đủ: lần 2 xin "thiếu + 2", lần 3 "thiếu + 1" (`followup_request()`), mỗi lần được xem các câu đã có và ưu tiên đoạn chưa dùng.

Giới hạn retry:

- **Tối đa 3 lần gọi LLM** cho một quiz (`QUIZ_MAX_CALLS = 3`, `max_llm_calls()` trong `quiz_units.py:184`) — tức tổng số lần gọi, không phải 3 lần thử lại.
- Dừng sớm khi 2 lần liên tiếp không thêm câu hợp lệ (`QUIZ_STALL_LIMIT = 2`) hoặc hết thời gian: lần đầu 300 s, lần sau 150 s, tổng 570 s (`QUIZ_FIRST_CALL_DEADLINE_S`, `QUIZ_FOLLOWUP_DEADLINE_S`, `QUIZ_TOTAL_DEADLINE_S`).
- `QUIZ_GENERATION_RETRY_LIMIT`, `QUIZ_QUALITY_RETRY_LIMIT` và semantic validation (`QUIZ_SEMANTIC_VALIDATION_ENABLED`) trong `config.py` **chỉ được dùng ở code cũ** (`quiz_legacy_v2.py`, `quiz_validation.py`, `quiz_diagnostics.py`), không thuộc luồng hiện tại.

Validation:

- `parse_candidates()` + `validate_candidate()` (`quiz_units.py`) sau mỗi lần gọi; câu sai ngôn ngữ bị loại như câu không hợp lệ khác; distractor xấu / quote quá ngắn được sửa cục bộ, không gọi lại model (docstring `_generate_quiz_from_units`).
- Bỏ câu trùng với đáp án/câu đã dùng từ flashcards (avoid sets của `build_document_question_mix`).
- Chọn câu tốt nhất bằng `select_questions()`, trộn với câu từ flashcards.

Lưu:

- `save_quiz()` (`quiz_store.py`), bảng `quizzes`, `quiz_questions`, `quiz_options`, ...
- Đủ số câu → `status = "complete"`; thiếu → `"partial"` (vẫn lưu); 0 câu hợp lệ → `QuizGenerationError` → HTTP 422, không lưu.
- Cache: `_generate_quiz()` có thể trả quiz đã lưu nếu tương thích (engine, composition `unified_mix_v1`, số câu, model); nhưng frontend luôn gửi `regenerate: true` (`frontend/js/quiz.js:184`), nên từ UI mỗi lần Generate tạo quiz mới.

### 4.3 Summary

Code: `backend/api/summary.py`, `backend/summary_jobs.py`, `backend/summary_service.py:generate_document_summary()` (dòng 457), `backend/summary_store.py`, frontend `frontend/js/session.js`.

Nguồn nội dung:

- Topic từ registry; chunk theo topic: `get_schema_topic_evidence()` nếu topic có `boundary` (dict), ngược lại `get_topic_chunks()` (`summary_service.py:484-489`). Topic không có chunk bị bỏ; không còn topic nào → lỗi "Document has no topics with meaningful indexed evidence."
- Tài liệu không có cấu trúc (một topic, không subtopic) → model tự tạo tối đa `MAX_DERIVED_SECTIONS = 6` mục (`_derives_sections()`).

**Có topic notes → synthesis:**

1. Topic notes: `_generate_topic_summaries()` (dòng 389):
   - Chia lô `SUMMARY_TOPICS_PER_CALL = 4` topic/lần gọi (`_topic_batches()`), evidence được cắt cho vừa `SUMMARY_NUM_CTX = 32768` (`_fit_topic_evidence()`).
   - Mỗi lô tối đa `SUMMARY_TOPIC_ATTEMPTS = 2` lần; lần 2 chỉ hỏi lại topic bị thiếu/không hợp lệ.
   - Kiểm tra từng ghi chú: `_validated_topic_summary()` (rỗng hoặc rõ ràng không liên quan evidence → lỗi; lọc subsection giá trị thấp `_is_low_value_subsection()`; cảnh báo grounding `_grounding_warnings()`).
   - Prompt: `prompts/summary/topic_notes.txt` (+ `derive_sections_instructions.txt`, `subsection_identity_*.txt`).
2. Synthesis: một lần gọi với `_synthesis_prompt()` (`prompts/summary/document_synthesis.txt`); bắt buộc có `overview` và 4–7 `key_takeaways`, sai → lỗi.

Gọi model: `ChatOllama(model, temperature=0, format="json", num_ctx=32768, keep_alive, num_predict = 4 × 1500)` (dòng 496).

Lưu: `save_summary(identity, topic_summaries, final_summary, metrics)` → bảng `document_summaries`; metrics gồm thời gian từng giai đoạn, `llm_calls` = số lần gọi topic + 1. Bản đã lưu được nhận diện bằng tài liệu, hash, topic schema, phiên bản summary (`SUMMARY_VERSION`) và model.

**Có background job và polling:**

Backend:

- `POST /api/summary/generate` (`summary_generate_start()`):
  - `regenerate=false` và đã có bản tương thích → trả ngay bản đó (không tạo job).
  - Ngược lại `start_summary_job()` → HTTP **202** `{"status": "processing", "job_id", "document_id"}`; không giữ request trong lúc chạy LLM.
- `start_summary_job()` (`summary_jobs.py`):
  - `fingerprint` = document_id | model | hash | topic_schema_version | SUMMARY_VERSION (`summary_job_fingerprint()`).
  - Đã có job `processing` cùng fingerprint → trả job đó (không tạo job thứ hai; có unique index `idx_summary_jobs_one_processing`).
  - Chèn dòng `summary_jobs` (status `processing`), thêm vào `_live_jobs`, submit vào `ThreadPoolExecutor(max_workers=MAX_SUMMARY_WORKERS=1)` — các job xếp hàng thay vì tranh GPU.
- `_run_summary_job()`: `prepare_generation_model()` → `generate_document_summary(...)` → `status="complete"`, `summary_id`; lỗi → `_finish_failed()`: `status="failed"`, `error_code` (`document_not_found`, `invalid_summary`, `generation_failed`), `error_message` (≤ 500 ký tự).
- Server khởi động lại giữa chừng: job `processing` không còn worker sở hữu → `_fail_if_orphaned()` đánh dấu `failed`, `error_code="interrupted"`.
- `GET /api/summary/jobs?document_id=&model_id=` → job đang chạy của tài liệu/model (`find_active_summary_job()`) hoặc `{"status": "none"}`.
- `GET /api/summary/jobs/{job_id}` → `_job_response()`: `processing` | `complete` + `summary` | `failed` + `error` (owner-scoped; summary đã mất → `summary_missing`).
- Bảng `summary_jobs(job_id, owner_id, document_id, model_id, fingerprint, regenerate, status, summary_id, error_code, error_message, created_at, updated_at)`.
- Route đồng bộ cũ vẫn còn: `GET /api/summary/{document_id}` (không `cache_only` thì tạo đồng bộ) và `POST /api/summary/{document_id}/regenerate`.

Frontend (`frontend/js/session.js`, hằng số `frontend/js/state.js:98-100`):

- `showSummaryState()` (dòng 466): khi mở tab, gọi song song `GET /api/summary/{id}?cache_only=true` và `GET /api/summary/jobs?document_id=...`; có job đang chạy → tiếp tục poll.
- `loadDocumentSummary(regenerate)` (dòng 535): chỉ nút Generate/Regenerate tới đây; `ensureSelectedModelReadyWithStatus()` → `POST /api/summary/generate`; nhận `processing` + `job_id` → `pollSummaryJob()`; nhận bản lưu → hiển thị ngay. Không bao giờ bắt đầu job thứ hai cho cùng tài liệu/model (`summaryInFlightKey`).
- `pollSummaryJob()` (dòng 509): `GET /api/summary/jobs/{job_id}` mỗi `SUMMARY_JOB_POLL_MS = 2000` ms; tối đa `SUMMARY_JOB_MAX_POLL_ERRORS = 5` lỗi liên tiếp rồi báo lỗi; `complete` → `renderDocumentSummary()`; `failed` → hiện `error.message`.
- Rời tab/đổi tài liệu chỉ dừng polling; job trên server vẫn chạy và được tìm lại khi mở lại tab.

---

## 5. SYSTEM ARCHITECTURE

### 5.1 Thành phần

- Frontend: HTML/CSS/Vanilla JS (`frontend/index.html`, `frontend/app.js`, `frontend/js/*.js`), phục vụ bởi Node `frontend/server.js` cổng 3000 (cung cấp `/app-config.js` với `API_BASE_URL`).
- Backend: FastAPI + Uvicorn cổng 8000 (`backend/main.py`, router trong `backend/api/`); xác thực bằng cookie phiên (`backend/api/deps.py:require_current_user`), mọi truy vấn lọc theo `owner_id`. Khóa index trong process dựa trên một worker.
- Model services:
  - Ollama cổng 11434 (`OLLAMA_HOST`): Qwen2.5-7B-Instruct Q4_K_M (sinh văn bản mọi tính năng), bge-m3 (embedding); Gemma 3 12B pull khi dùng lần đầu.
  - Tùy chọn: vLLM cổng 8001 (`LLM_BACKEND=vllm`, `deployment/start_vllm.sh`) chỉ cho Qwen chat.
  - Tùy chọn: Vision `qwen2.5vl:3b` (chỉ khi có GPU).
- Gateway trên Kaggle: nginx cổng 7860 (`deployment/nginx.kaggle.conf`: `/api/` → 8000, `/` → 3000), trước đó là Cloudflare Quick Tunnel + Cloudflare Worker (theo `docs/system-architecture/README.md` và notebook `kaggle_run_ollama_cloudflare.ipynb`).
- Tích hợp ngoài tùy chọn: Google Calendar (`backend/google_calendar_*.py`), chỉ khi learner kết nối.

### 5.2 Database, vector index, file storage — chọn theo `DATABASE_URL`

`backend/db.py:selected_backend()` và `backend/vector_store.py:get_vectorstore()`:

- Không có `DATABASE_URL` (SQLite profile):
  - Quan hệ: SQLite `DATABASE_PATH` (mặc định `data/conversations.db`).
  - Vector: Chroma local `VECTORSTORE_DIR` (`vectorstore/`), collection `study_documents`.
  - File gốc: `data/users/{owner_id}/`.
- Có `DATABASE_URL` (durable profile):
  - Quan hệ: PostgreSQL (pool psycopg).
  - Vector: pgvector, bảng `document_chunks` (embedding 1024 chiều, cosine, không ANN index).
  - File gốc: Supabase Storage bucket private (`AI_TUTOR_STORAGE_BUCKET`, mặc định `ai-tutor-documents`).

### 5.3 Cấu hình đang hoạt động và tùy chọn / code cũ

Đang hoạt động (theo bằng chứng trong repo):

- `kaggle_run_ollama_cloudflare.ipynb:102` đặt `"AI_TUTOR_ALLOW_SQLITE": 1` ("SQLite mode: local SQLite in data/, persisted by the state Dataset snapshot") → SQLite + Chroma + file trong `data/`; snapshot lên Kaggle Dataset (`deployment/kaggle_persist.py`).
- `LLM_BACKEND` mặc định `ollama` (`deployment/start_kaggle.sh`).
- `docs/system-architecture/README.md` cũng ghi "Kaggle, SQLite mode (active deployment)".
- Chưa xác minh được môi trường đang chạy thực tế; kết luận trên dựa vào notebook và tài liệu trong repo.

Tùy chọn:

- PostgreSQL + pgvector + Supabase Storage (`DATABASE_URL`, `.env.example`).
- vLLM backend.
- Vision AI.
- Google Calendar.

Code cũ / không dùng trên luồng hiện tại:

- Planner cũ theo task/block: `backend/api/planner_legacy.py` (trừ availability), các hàm task/block trong `study_planner_service.py`.
- Quiz V2 Planner-based: `backend/quiz_legacy_v2.py`, `backend/assessment_planner.py`, `backend/quiz_validation.py` (semantic validation) — ghi rõ trong comment `quiz_service.py` "kept for comparison and are not on the live path".
- `answer_conversation_message()` (chat không stream) — frontend không dùng.
- Route giải thích quiz `POST /api/quiz/{document_id}/questions/{question_id}/explain` — theo tài liệu `docs/simple-flows/quiz`, frontend không gọi (chưa tự xác minh lại trong lần inspect này).
- Model `deepseek-r1-14b`, `glm4-9b` bị tắt (`enabled=False` trong `model_registry.py`); `qwen3-*` giữ để đọc quiz cũ.
- `written_quiz`: không còn được lên lịch mới (docstring `_build_steps()`).
- Route summary đồng bộ `GET /api/summary/{id}` (không cache_only) — vẫn còn, frontend dùng job thay thế.

---

## 6. Đối chiếu 6 sequence diagrams

Các sơ đồ: `docs/simple-flows/{chatbot, document-upload, study-plan-creation, quiz, flashcards, summary}/index.html` (dữ liệu bước nằm trong `<script>` của từng trang). Thư mục `docs/architecture/` có thêm `chat-rag-sequence.mmd` và `document-upload-sequence.mmd` kèm `README.md`.

Lưu ý trạng thái git lúc inspect: `docs/architecture/` chưa được commit; `docs/simple-flows/chatbot/index.html` có thay đổi chưa commit.

### 6.1 Chatbot (`docs/simple-flows/chatbot/index.html`)

- Khớp: POST `/api/conversations/{id}/messages`, embed bge-m3, `similarity_search_with_score(k=4)`, `ChatOllama.stream`, SSE delta.
- Thiếu so với code:
  - Không vẽ bước lưu `add_exchange()` (trang có ghi chú "Sau bước 8 (không vẽ trong sơ đồ)").
  - Không vẽ `prepare_generation_model()` và việc tải 6 tin nhắn gần nhất.
  - Không vẽ nhánh fallback `NO_MATERIAL_ANSWER` / `NO_CONTEXT_ANSWER` (chỉ có khung `opt [Chunks found]`).
  - Embed câu hỏi vẽ như bước riêng; trong code nó nằm trong `similarity_search_with_score()` (trang có ghi chú).
- Sai đường dẫn: `docs/architecture/chat-rag-sequence.mmd` và `docs/architecture/README.md` ghi `prompts/rag_prompt.txt`; file thật là `prompts/chat/rag_answer.txt` (`rag_service.load_prompt_template()`, dòng 47).

### 6.2 Document upload (`docs/simple-flows/document-upload/index.html`)

- Khớp: `uploadSourceFiles()`, POST `/api/sources/upload`, embed bge-m3, `add_documents()` + `upsert_indexed_document()`, response 200 `{new_files, new_chunks, sources}`, `uploadResultText()`.
- Mâu thuẫn với code:
  - Phần lỗi ghi "PDF không có chữ (ví dụ bản scan): không tạo chunk, file không được index" — nhưng code có OCR bật mặc định (`PDF_OCR_ENABLED=true`, `pdf_ocr.recover_scanned_pages()` gọi trong `ingest.load_document_chunks()`), nên trang scan được OCR trước khi chunking.
  - Ghi "Đây là lần duy nhất Qwen được dùng khi upload" — nhưng `visual_enrichment` có thể gọi Vision model `qwen2.5vl:3b` ở nền (khi Vision bật).
  - `docs/architecture/README.md` ghi "Synchronous indexing. There is no background job" — trái với `visual_enrichment.schedule()` trong `ingest.index_files()` và `_resume_visual_enrichment()` trong `main.py:55`.
- Thiếu trong sơ đồ: chunking, lời gọi Qwen phân loại heading (participant không có Qwen, chỉ giải thích trong chữ), OCR, gán subject, xử lý nền hình ảnh.

### 6.3 Study plan creation (`docs/simple-flows/study-plan-creation/index.html`)

- Khớp: `plannerReadyToPreview()`, POST `/preview` (`persisted: false`), `build_scheduling_context()`, `plannerAcceptPlan()`, POST `/confirm` tính lại và lưu `confirm_plan_sessions()` (sessions + schedule_run), `renderPlannerWorkspace()`.
- Không vẽ (nhưng có trong ghi chú trang): `plan_schedule()` / `apply_placements()` như bước riêng, Google Calendar (trừ busy và đồng bộ sau confirm).
- Không thấy khác biệt sai lệch với code.

### 6.4 Quiz (`docs/simple-flows/quiz/index.html`)

- Khớp: `generateAssessmentQuiz()`, POST `/api/quiz/generate`, `usable_flashcards()` + `get_schema_topic_evidence()` / `get_document_chunks()`, `_generate_with_deadline()`, `validate_candidate()`, `save_quiz()`, `loadQuizStatuses()`; khung `opt [choice_target > 0, else skip Qwen]` đúng với `quiz_service.py:260-262`.
- Cần chính xác hóa: khung `loop [If needed, max 3 attempts]` thực chất là **tối đa 3 lần gọi LLM tổng cộng** (`QUIZ_MAX_CALLS = 3`), không phải 3 lần retry; không vẽ điều kiện dừng stall = 2 và giới hạn tổng 570 s.
- Không vẽ 409 khi chưa có flashcards (có trong phần lỗi của trang).

### 6.5 Flashcards (`docs/simple-flows/flashcards/index.html`)

- Khớp: `loadDocumentFlashcards()`, `GET /api/flashcards/{document_id}`, `get_indexed_document()` + `get_topic_chunks()`, `ChatOllama.invoke`, `_topic_cards()`, `save_flashcards()`, `renderCurrentFlashcard()`; `loop [If needed, max 2 attempts]` khớp `FLASHCARD_GENERATION_RETRY_LIMIT = 2`.
- Không vẽ: nhánh cache-hit (`get_compatible_flashcards()`), `prepare_generation_model()` (có trong ghi chú trang).
- Không thấy khác biệt sai lệch với code.

### 6.6 Summary (`docs/simple-flows/summary/index.html`)

- Khớp: `loadDocumentSummary()`, POST `/api/summary/generate` → 202 `job_id`, `_generate_topic_summaries()` (max 2 attempts mỗi lô), `_validated_topic_summary()`, `_synthesis_prompt()`, `save_summary()`, poll `GET /api/summary/jobs/{job_id}` mỗi 2 s, `renderDocumentSummary()`; ghi chú "interrupted" khớp `summary_jobs._fail_if_orphaned()`.
- Chưa chính xác: sơ đồ ghi chỉ dùng `get_schema_topic_evidence()`; code dùng hàm đó chỉ khi topic có `boundary`, ngược lại dùng `get_topic_chunks()` (`summary_service.py:484-489`).

---

## 7. Tổng hợp phần không tìm thấy hoặc chưa chắc chắn

- Planner v2 không có ước lượng workload theo nội dung tài liệu; `familiarity` và `chunk_count` không ảnh hưởng lịch; dữ liệu ôn flashcard chưa được lưu.
- RAG không có similarity threshold, reranking, hybrid search; `citations` là mọi chunk được truy xuất, không phải chỉ chunk được trích.
- Metric khoảng cách của Chroma: code không cấu hình (`hnsw:space` không xuất hiện), nên dùng mặc định của thư viện Chroma; chưa kiểm chứng lúc chạy.
- Chưa đọc chi tiết nội dung `validate_candidate()` và phần chấm điểm quiz (`quiz_attempt_service.py`); mô tả ở mục 4.2 dựa trên docstring và tên hàm.
- Cấu hình "đang hoạt động" dựa trên notebook Kaggle và tài liệu trong repo; không xác minh trên môi trường đang chạy.
