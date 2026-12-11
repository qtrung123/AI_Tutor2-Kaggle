# Rà soát quy trình Personalized Study Planning

> Phạm vi: repository `python-ollama-rag` (AI Tutor), Study Planner v2 (theo tài liệu). Mọi nội dung
> dựa trên source code đọc trực tiếp; số dòng ứng với working tree tại thời điểm rà soát.
> Báo cáo này giải thích cách hệ thống tạo lịch, không đánh giá lỗi. Không chạy test, không sửa code hay thesis.
>
> Planner cũ theo "task" (`backend/api/planner_legacy.py`, `study_planner_service.compute_schedule`,
> `allocate_blocks`) vẫn còn trong code nhưng không thuộc luồng này. Chỉ có API availability
> (`/api/planner/availability`) của nó được Planner v2 dùng chung.
>
> **Cập nhật:** mô tả đã được chỉnh theo hai thay đổi của Planner: (1) cá nhân hóa theo quiz được rút gọn
> còn hai trường hợp quanh mốc 60% và chỉ thêm buổi sau quiz, không dời/hủy; (2) chỉ còn một chiến lược
> lập lịch là Balanced. Số dòng trong báo cáo có thể lệch vài dòng so với code hiện tại.

Quy ước: **[Mặc định]** là quy tắc thông thường; **[Ngoại lệ]** là nhánh xử lý đặc biệt.

---

## 0. Bản đồ thành phần

| Lớp | File | Vai trò |
|---|---|---|
| Frontend | `frontend/js/planner.js` | Giao diện lịch, preview, confirm, thao tác buổi học, adaptation |
| Frontend | `frontend/js/quiz.js:2485-2493` | Gọi adaptation sau khi nộp quiz |
| API | `backend/api/planner_v2.py` | Route `/api/planner/plans/...`, `/sessions/...`, `/preferences` |
| API | `backend/api/planner_legacy.py:102-133` | Thêm/xóa availability |
| API | `backend/api/quiz_attempts.py:150-166` | Tự hoàn thành buổi Quiz khi nộp bài |
| Điều phối | `backend/study_plan_api_service.py` | Kiểm tra đầu vào, preview, confirm, adaptation, reschedule |
| Ngữ cảnh | `backend/study_planner_service.py:404-433` | `build_scheduling_context` |
| Trạng thái học | `backend/document_study_state.py` | `DocumentStudyState`, `derive_learning_state` |
| Thuật toán | `backend/study_scheduler.py` | Tạo bước học, tính ưu tiên, phân bổ |
| Buổi gộp | `backend/study_combined_sessions.py` | Gộp 2 hoạt động thành một buổi 30-40 phút |
| Kéo thả | `backend/study_placement.py` | Kiểm tra vị trí người dùng chọn, live candidates |
| Thích ứng | `backend/study_adaptation.py` | Đề xuất thay đổi sau sự kiện |
| Tùy chọn | `backend/study_preferences.py` | Study Preferences → `SchedulerConfig` |
| Thời gian | `backend/study_time.py` | Tính khoảng trống theo phút trong ngày |
| Database | `backend/study_planner_store.py` | Bảng `study_plans`, `study_plan_materials`, `study_sessions`, `availability_slots`, `study_preferences`, `schedule_runs` |

---

## 1. Dữ liệu đầu vào

### 1.1. Người dùng cung cấp gì

| Dữ liệu | Bắt buộc? | Cách nhập (frontend → API) | Nơi lưu |
|---|---|---|---|
| **Kế hoạch (plan)** | Tự tạo | `plannerEnsurePlan` (`planner.js:322-327`) tạo plan "My study plan" khi thêm tài liệu đầu tiên → `POST /api/planner/plans` (`planner_v2.py:132`) | `study_plans` |
| **Tài liệu (material)** | Có, ≥ 1 | `pcalAddMaterial` (`planner.js:1778`) → `POST /plans/{id}/materials` (`planner_v2.py:174`) | `study_plan_materials` |
| **Deadline** | Không | Trong form mục tiêu → `deadline` (ISO date) | `study_plan_materials.deadline` |
| **Loại mục tiêu** | Không | `goal_type`: `deadline` hoặc `flexible` | `study_plan_materials.goal_type` |
| **Ngày mục tiêu** | Không | `target_date`: ngày muốn xong (mềm), không muộn hơn deadline | `study_plan_materials.target_date` |
| **Mức quen thuộc** | Không | `familiarity`: `new_to_me`, `somewhat_familiar`, `reviewing` | `study_plan_materials.familiarity` |
| **Availability** | Có (để preview) | Kéo trên lịch tuần → `pcalChangeAvailability` (`planner.js:1834`) → `POST /api/planner/availability` hoặc `/remove` | `availability_slots` |
| **Study Preferences** | Không | `PUT /api/planner/preferences` (`planner_v2.py:297`) | `study_preferences` |
| **Múi giờ** | Tự động | `plannerUtcOffsetMinutes()` = `-new Date().getTimezoneOffset()` (`planner.js:77-80`), gửi trong mọi request | Không lưu |

Kiểm tra phía server:

- `deadline`: chỉ kiểm tra định dạng khi lưu (`_validate_deadline`, `study_plan_api_service.py:61-69`). Deadline đã qua chỉ bị chặn lúc preview/confirm (mục 5.1).
- Mục tiêu (`validate_study_goal`, `study_planner_store.py:756-768`): `deadline` cần ngày deadline; `flexible` không được có deadline; `target_date` ≤ deadline.
- Tài liệu phải là tài liệu đã index của chính người dùng (`study_planner_service.py:396-397`); mỗi tài liệu chỉ có trong một plan một lần (`UNIQUE (plan_id, document_id)`).
- Availability: khoảng `[start_at, end_at)` dạng `HH:MM`, có hai kiểu là **theo ngày** (`date`) hoặc **lặp hàng tuần** (`is_recurring`, `day_of_week` với 0 = thứ Hai, khớp `(getDay()+6)%7` ở `planner.js:7`). Các khoảng chồng/kề nhau được gộp (`add_availability`, `study_planner_store.py:363-389`). Slot theo ngày nằm trong quá khứ bị từ chối (`check_availability_not_past`, `study_plan_api_service.py:194-207`).
- `utc_offset_minutes` phải trong −720..840 và chia hết cho 15 (`_validate_utc_offset`, dòng 72-80). Server **không bao giờ đoán múi giờ**: "bây giờ" của người học = giờ UTC hiện tại + offset (`_parse_local_now`, dòng 175-191).

> **Lưu ý:** `familiarity` được lưu và kiểm tra hợp lệ, nhưng **không được thuật toán dùng**: không có tham chiếu nào trong `study_scheduler.py` hay `study_adaptation.py`.

### 1.2. Hệ thống tự lấy dữ liệu từ đâu

`build_scheduling_context` (`study_planner_service.py:404-433`) gom mọi thứ thuật toán được phép đọc vào một `SchedulingContext` bất biến (`study_scheduler_contracts.py:100-117`):

| Thành phần | Nguồn |
|---|---|
| `materials` | `study_plan_materials` của plan + `get_document_study_state` cho từng tài liệu. Tài liệu đã bị xóa thì bỏ qua |
| `availability` | `availability_slots` cộng các dòng **busy** từ Google Calendar nếu đã kết nối (`google_calendar_sync.planner_availability`, `google_calendar_sync.py:243-249`; gọi qua `_effective_availability`, `study_plan_api_service.py:83-87`) |
| `busy_sessions` | `list_busy_sessions` (`study_planner_store.py:1053-1074`): buổi học của **mọi plan** từ hôm nay. Tính là bận: `in_progress`, `completed`, và `scheduled` khi plan còn `active` |
| `now`, `utc_offset` | Từ request |

**Kết quả quiz và tiến độ học** đến từ `get_document_study_state` (`document_study_state.py:237-289`):

| Tín hiệu | Nguồn | Ghi chú |
|---|---|---|
| Summary có sẵn | `summary_store.get_latest_summary_info` theo hash tài liệu | `summary.available` |
| Flashcards có sẵn | `flashcard_store.get_latest_flashcard_set_info` | `available` chỉ khi `card_count > 0` |
| Quiz | `quiz_store.get_document_quiz_activity` (`_quiz_state`, dòng 147-184) | Số quiz, trạng thái quiz mới nhất (`not_started`, `in_progress`, `completed`), **lần làm hoàn thành gần nhất** (`latest_completed`: điểm, tổng, %, thời điểm). Lần làm có `total = 0` bị bỏ qua |
| Hoạt động đã học trong planner | `study_sessions` của tài liệu (mọi plan); `created_at` của buổi còn được so với thời điểm quiz để biết plan có trước quiz không | `completed_activities`: loại hoạt động của buổi đơn đã `completed` và từng bước đã xong của buổi gộp (`_completed_activities`, dòng 230-234) |
| Trạng thái đánh dấu thủ công | `study_plan_materials.learning_state` | Mặc định `'new'` |

> **Lưu ý:** Flashcards **không có dữ liệu ôn tập/mastery** (`review_data_available=False`, dòng 70-72). Hệ thống chỉ biết bộ thẻ có tồn tại hay không.

### 1.3. Giá trị mặc định

**Study Preferences** (`study_preferences.py:29-34`). Chưa lưu gì thì dùng `PLANNER_CONFIG` = `DEFAULT_CONFIG` với `combine_sessions=True` (dòng 27, 132-136).

| Tùy chọn | Mặc định | Lựa chọn hợp lệ |
|---|---|---|
| `daily_target_minutes` | 90 | 60, 90, 120, 180 |
| `break_minutes` | 20 | 5, 10, 15, 20, 30 |
| `durations` | xem dưới | 20..180 phút, bước 5, không vượt `daily_target_minutes` |

Không có lựa chọn **chiến lược lập lịch**: Planner luôn dùng Balanced (mục 3.2). Cột `study_preferences.strategy` vẫn còn trong DB (NOT NULL) nhưng luôn được ghi `"balanced"`; giá trị cũ `finish_early`/`deadline_priority` bị bỏ qua khi đọc, nên không cần migration. API vẫn chấp nhận trường `strategy` từ client cũ nhưng bỏ qua nó.

Thời lượng buổi mới (`SchedulerConfig.durations`, `study_scheduler.py:97-100`):

| Hoạt động | Phút |
|---|---|
| summary | 45 |
| flashcards | 20 |
| quiz | 35 |
| quiz_retry | 30 |
| review | 30 |
| final_review (ôn cuối trước deadline) | 45 |
| written_quiz (loại cũ) | 20 |

Mọi buổi mới tối thiểu **20 phút** (`MIN_SESSION_MINUTES`, `study_session_duration.py:9`); `estimate_duration` nâng lên 20 nếu cấu hình nhỏ hơn (`study_scheduler.py:209-214`).

Các hằng số khác trong `SchedulerConfig` (`study_scheduler.py:38-127`) được nhắc tới ở các mục sau.

> **[Ngoại lệ]** Khi **chưa lưu** preferences, `heavy_gap_minutes = 30` (mặc định). Khi **đã lưu** (kể cả chỉ đổi một tùy chọn), `config_from` đặt `heavy_gap_minutes = break_minutes` (`study_preferences.py:123-129`). Vì vậy giữa hai buổi nặng liên tiếp, nghỉ 30 phút nếu chưa lưu, và bằng thời gian nghỉ đã chọn nếu đã lưu.

---

## 2. Xác định trạng thái học (Learning State)

Có **hai lớp** riêng biệt cần phân biệt.

### 2.1. Lớp hiển thị: `derive_learning_state`

`document_study_state.py:187-221`. Quy tắc "khớp đầu tiên thắng":

| Thứ tự | Điều kiện | `learning_state` | `state_reason.code` |
|---|---|---|---|
| 1 | `study_plan_materials.learning_state == "completed"` | `completed` | `marked_completed` |
| 2 | Có quiz hoàn thành, % < 60 | `needs_review` | `low_quiz_score` |
| 2 | Có quiz hoàn thành, % ≥ 80 | `on_track` | `strong_quiz_score` |
| 2 | Có quiz hoàn thành, 60 ≤ % < 80 | `learning` | `moderate_quiz_score` |
| 3 | Có quiz đang làm dở | `learning` | `quiz_in_progress` |
| 4 | Có summary hoặc flashcards hoặc quiz hoặc buổi planner đã xong | `learning` | `study_started` |
| 5 | Không có gì | `new` | `no_study_activity` |

Ngưỡng 60/80 là `NEEDS_REVIEW_BELOW_PERCENT` và `ON_TRACK_FROM_PERCENT` (dòng 25-26). Mốc 80 chỉ dùng cho hiển thị và trọng số `PN`; khi lập lịch, mọi điểm ≥ 60% được xử lý như nhau (mục 2.2). Chỉ dùng **lần làm quiz hoàn thành gần nhất**, không lấy trung bình.

Tương ứng với câu hỏi "chưa học / đang học / đã học":

- **Chưa học** = `new`.
- **Đang học** = `learning` hoặc `needs_review`.
- **Đã học** = `on_track` (điểm quiz cao), hoặc `completed` (đánh dấu thủ công).

> **Lưu ý:** API v2 không có cách đặt `learning_state = "completed"`. `PlanMaterialUpdateRequest` (`planner_v2.py:41-48`, `extra="forbid"`) không có trường này, và `update_material` chỉ được gọi từ endpoint đó. Cột mặc định `'new'` (`study_planner_store.py:149`). Trong code hiện tại, nhánh `marked_completed` tồn tại nhưng không có đường nào từ frontend dẫn tới.

### 2.2. Lớp lập lịch: `_build_steps`

`study_scheduler.py:255-447` biến trạng thái thành **danh sách bước có thứ tự** (`_Step`) cho từng tài liệu. Mỗi bước có:

- `activity_type`, `reason_code`, `message`;
- `duration`: số phút;
- `kind`: `learn`, `finish`, `review` hoặc `final`;
- `earliest` / `latest`: ngày sớm nhất / muộn nhất được xếp;
- `gap_days`: số ngày tối thiểu sau bước trước của cùng tài liệu;
- `artifact_id`: quiz cần làm lại, nếu có.

Biến dùng chung:

- `today` = ngày địa phương của người học.
- `latest` = `deadline − 1` (không bao giờ xếp vào chính ngày deadline), hoặc `horizon_end` nếu không có deadline (dòng 289).
- `final_start` = `max(today, deadline − 2)` (`final_review_window_days = 2`, dòng 290).
- Deadline đã qua → không có bước nào (dòng 287-288).

**Bảng quy tắc** (khớp đầu tiên thắng, dựa trên `state_reason.code` và % lần quiz gần nhất):

| Trạng thái | Chuỗi bước (theo thứ tự) |
|---|---|
| `marked_completed` | Chỉ ôn cuối (nếu có deadline) |
| `quiz_in_progress` | `quiz` (`kind=finish`, mở đúng quiz đang dở) → ôn sau quiz (chỉ khi không có deadline) |
| Chưa có quiz hoàn thành, **đã có quiz chưa làm** (`latest_quiz_status = not_started`) | `learn_first` (không tạo thẻ mới) → `quiz` (làm quiz đã tạo, `gap = 1` ngày nếu có bước trước) → ôn sau quiz (chỉ khi không có deadline) |
| Chưa có quiz nào (`no_study_activity` hoặc `study_started`) | `learn_first` (có tạo thẻ) → `quiz` ("tạo quiz đầu tiên rồi làm", `gap = 1`) → ôn sau quiz (chỉ khi không có deadline) |
| Đã có điểm, **< 60%** (`low_quiz_score`) | `review` (ôn câu sai) → `flashcards` (luyện nhớ nếu có thẻ; chưa có thẻ thì "tạo flashcards") → `quiz_retry` (`gap = 1`, làm lại đúng quiz đó) |
| Đã có điểm, **≥ 60%** (`moderate_quiz_score` / `strong_quiz_score`) | `review` (ôn ý chính) → `flashcards` (như trên). Không có `quiz_retry` |
| Chưa có điểm và có deadline | Thêm cuối danh sách: **Final review** 45 phút, `kind=final`, từ `final_start` đến `deadline − 1`. Plan đã có điểm **không** thêm final review |

`learn_first` (dòng 324-340):

- Chưa có summary → bước `summary` "tạo summary rồi đọc" (`preparation=generate_summary`).
- Có summary nhưng chưa từng hoàn thành buổi `summary` → bước "đọc summary".
- Có thẻ nhưng chưa hoàn thành buổi `flashcards` → bước "luyện flashcards". Không có thẻ (và được phép tạo) → bước "tạo flashcards" (`preparation=create_flashcards`).

Chỉ có **hai** trường hợp theo điểm, chia ở 60%. Không còn các mức < 40% / 60–79% / ≥ 80%, không còn `light_review`, lần ôn thứ hai hay "ngày đến hạn ôn" theo khoảng giãn cách (`review_intervals`, `review_interval_days` đã bị gỡ). Bước `review` của plan có điểm bắt đầu được từ hôm nay.

Bảng trên áp dụng khi **plan được tạo sau quiz**. Nếu plan đã có trước quiz, điểm mới không dựng lại chuỗi này; xem quy tắc "sau quiz" ở mục 5.4.

Hệ thống không bao giờ tạo tài nguyên. Bước "tạo" chỉ mở công cụ tương ứng ở trạng thái rỗng (`_session_tool`, `study_plan_api_service.py:405-430`). Buổi `review` mở flashcards nếu có, rồi summary, rồi quiz, và mặc định là flashcards.

### 2.3. Buổi gộp (Combined Sessions)

`_combine_steps` (`study_scheduler.py:450-486`) + `study_combined_sessions.py`, bật trong Planner (`PLANNER_CONFIG`):

- **Cặp hợp lệ**: Summary + Flashcards, Summary + Quiz, Flashcards + Quiz (`quiz_retry` tính như quiz) (dòng 29).
- **Gộp khi**:
  - luôn gộp nếu bước sau có `gap_days = 0`;
  - gộp cả cặp cách ngày khi **thiếu thời gian**: `deadline − today ≤ 3`, hoặc `số ngày khả dụng / số bước < 1.5` (`under_time_pressure`, dòng 62-64);
  - số ngày tính đến `deadline − 1`, hoặc 7 ngày nếu linh hoạt.
- **Không gộp**: bước `finish` hoặc `final`; cặp ngoài danh sách (ví dụ `review` + bất kỳ); cặp "tạo flashcards" + "tạo quiz" (dòng 84-94).
- **Thời lượng** (`combined_minutes`, dòng 51-59): mặc định 35 phút. Chia (20,15) cho Summary + Flashcards, (15,20) cho hai cặp còn lại. Phần đầu +5 phút nếu quiz gần nhất < 60%; −5 phút nếu `daily_target ≤ 60` hoặc quiz ≥ 80%.
- Gộp tham lam từ bước đầu nên các cặp không chồng nhau, và buổi gộp xen kẽ với buổi đơn.

### 2.4. Kết quả quiz ảnh hưởng danh sách hoạt động ra sao

- **Plan tạo trước khi có quiz**: Summary + Flashcards → Quiz → Review (hoặc Final review nếu có deadline).
- **Quiz làm trước khi tạo plan** — điểm gần nhất quyết định:
  - chưa có điểm: Summary + Flashcards → Quiz → Review;
  - < 60%: Review → Flashcards → Quiz Retry;
  - ≥ 60%: Review → Flashcards.
- **Quiz làm sau khi plan đã có** (phân biệt bằng `created_at` của buổi so với `completed_at` của quiz, `planned_before_quiz`):
  - ≥ 60%: lịch giữ nguyên;
  - < 60%: giữ mọi buổi, đề xuất thêm một Review (30 phút) và một Quiz Retry (30 phút), không trùng với buổi đã có (mục 5.4).
- Điểm còn tác động tới:
  - **chỉ số "nhu cầu cải thiện"** `PN` trong công thức ưu tiên (mục 3);
  - **thời lượng buổi gộp** (±5 phút).

---

## 3. Thuật toán tính độ ưu tiên

### 3.1. Công thức

`_priority` (`study_scheduler.py:560-576`) tính điểm cho **bước hiện tại** của một tài liệu tại ngày `d`:

```
Priority(d) = BaseScore + Guardrails

BaseScore = w_D·DU + w_R·RU + w_P·PN + w_W·W          (base_priority, dòng 525-530)
```

| Biến | Ý nghĩa | Cách tính |
|---|---|---|
| `DU` | Độ gấp của deadline (0..1) | `DU = clamp(1 − (deadline − d)/14, 0, 1)`. Không có deadline thì `DU = 0`. Có `target_date` thì `DU = max(DU, 0.5 · clamp(1 − (target − d)/14, 0, 1))` (dòng 563-568; `urgency_horizon_days = 14`, `target_urgency_weight = 0.5`) |
| `RU` | Độ gấp ôn tập, theo loại bước | `learn = 0.3`, `finish = 0.9`, `review = 0.7`, `final = 1.0` (dòng 61-63). Riêng `kind = review`: `RU = min(1, 0.7 + 0.1 · số ngày quá hạn)`, với số ngày quá hạn = `max(0, d − earliest)` (dòng 569-572) |
| `PN` | Nhu cầu cải thiện, theo `state_reason.code` | `low_quiz_score 1.0`, `moderate_quiz_score 0.6`, `quiz_in_progress 0.5`, `study_started 0.5`, `no_study_activity 0.5`, `strong_quiz_score 0.2`, `marked_completed 0.1`; mã khác 0.5 (dòng 66-69, 573) |
| `W` | Khối lượng còn lại tương đối | `W = remaining_minutes / max_remaining`. `remaining_minutes` = tổng phút các bước chưa xếp của tài liệu; `max_remaining` = giá trị lớn nhất trong **mọi** tài liệu của plan (dòng 574, 822) |

Trọng số (cố định, không phụ thuộc lựa chọn nào của người học):

| Trọng số | Giá trị |
|---|---|
| `w_D` (deadline) | 0.35 |
| `w_R` (ôn tập) | 0.35 |
| `w_P` (cải thiện) | 0.20 |
| `w_W` (khối lượng) | 0.10 |

**Guardrails** (`_guardrails`, dòng 533-547) cộng thêm vào điểm cơ bản, không thay thế nó:

| Thành phần | Giá trị | Điều kiện |
|---|---|---|
| Phạt cùng ngày | `−0.15 × số buổi tài liệu đã có trong ngày d` | Luôn áp dụng |
| Chống bỏ đói | `+0.15` | Tài liệu chưa có buổi nào, hoặc đã ≥ 3 ngày chưa có buổi |
| Áp lực thời gian | `+0.5` | Có deadline, và `remaining_minutes / minutes_left ≥ 0.5` hoặc `minutes_left = 0` |
| Nguy cấp | `+1.0` | Có deadline, và `days_left ≤ days_needed` |
| Cơ hội cuối | `+1.0` | Có deadline, và không ngày nào từ `d+1` đến `step.latest` còn đủ chỗ cho bước hiện tại (`_last_chance`, dòng 550-557) |

Trong đó:

- `minutes_left`, `days_left` (`_capacity_until`, dòng 579-587): tổng "phút thoải mái" và số ngày còn phút thoải mái từ `d` đến `latest` của bước cuối (`deadline − 1`). Ngày `d` đã trừ phần đã dùng.
- "Phút thoải mái" một ngày = `min(daily_target_minutes, phút trống thật)` (dòng 794-797).
- `days_needed = 1 + Σ gap_days` của các bước sau bước hiện tại.

Khi bằng điểm: tài liệu có deadline sớm hơn trước, rồi theo `document_id` (dòng 826). Điểm được lưu trong `priority_snapshot` của buổi học nhưng không hiển thị (`_saved_session`, dòng 285-301).

### 3.2. Chiến lược lập lịch: chỉ Balanced

Planner chỉ có **một** chiến lược là **Balanced**, áp dụng tự động; Finish Early và Deadline Priority đã bị gỡ khỏi giao diện Study Preferences và backend (`_STRATEGY_CONFIG`, `pace_deadline_materials` và `_balanced()` không còn).

- **Giãn đều bước học (pacing)** cho **mọi** tài liệu, có hoặc không có deadline (`_pace_days`).
- Ưu tiên tối đa một buổi/tài liệu/ngày (`_spread_allows`).
- Trọng số chuẩn (mục 3.1).
- **Dự phòng xếp sớm nhất**: `plan_schedule` chạy thêm một bản không pacing và dùng nó nếu bản đó thiếu ít phút hơn. `spread_sessions = False` chỉ còn là công tắc nội bộ của engine cho bản dự phòng này và cho test; người học không chọn được.
- Pacing chỉ là ưu tiên: khi tài liệu thiếu thời gian (`_short_of_time`), nó được xếp sớm như trước, nên deadline vẫn được tôn trọng.

Các giới hạn cứng (daily target, số buổi nặng, khoảng nghỉ, `gap_days`, tối đa 2 buổi/tài liệu/ngày) không đổi.

### 3.3. Ví dụ tính toán

**Giả định chung:**

- Hôm nay `D` (08:00). Availability mỗi ngày 18:00-20:00 (120 phút), nên phút thoải mái mỗi ngày = `min(90, 120) = 90`.
- Preferences mặc định (chưa lưu), buổi gộp bật.
- Chưa có Google Calendar, chưa có buổi bận.

**Ba tài liệu:**

- **A**: deadline `D+5`; chưa có summary, flashcards hay quiz (`no_study_activity`).
  - Bước thô: summary (tạo, 45) → flashcards (tạo, 20) → quiz (tạo, 35, `gap=1`) → final review (45, ngày `D+3..D+4`).
  - Gộp: `days = 5`, `5 / 4 bước = 1.25 < 1.5` nên đang chịu áp lực thời gian. Summary + Flashcards gộp thành **35 phút** (20 + 15). Quiz và final giữ nguyên.
  - Danh sách: `[S+F 35] → [quiz 35, gap 1] → [final 45]`, `remaining = 115`.
- **B**: deadline `D+10`; có summary và flashcards; quiz gần nhất **45%** làm ngày `D−1`, trước khi lập plan (`low_quiz_score`, < 60%).
  - Danh sách: `[review 30] → [flashcards 20] → [quiz_retry 30, gap 1]`. Plan có điểm nên không có final review.
  - Không gộp: review không ghép được với flashcards; flashcards + quiz_retry có `gap = 1` mà không chịu áp lực.
  - `remaining = 80`.
- **C**: không có deadline; có summary và flashcards; quiz gần nhất **85%** (`strong_quiz_score`, ≥ 60%).
  - Danh sách: `[review 30] → [flashcards 20]`, không có quiz_retry, `remaining = 50`.

**Pacing (Balanced):**

- A: ôn cuối bắt đầu `D+3`, nên giãn đến `D+2`. 2 bước giãn trên 3 ngày: S+F → `D`, quiz → `D+2`.
- B: giãn đến `D+7` (8 ngày), 3 bước, bắt đầu bằng review của kết quả quiz nên offset 0: review → `D`, flashcards → `D+3`, quiz_retry sau đó.
- C: linh hoạt (7 ngày), 2 bước, offset 0: review → `D`.

**Ngày D, lượt chọn 1** (`max_remaining = 115`):

| | A (bước S+F) | B (bước review) | C (bước review) |
|---|---|---|---|
| `DU` | `1 − 5/14 = 0.6429` | `1 − 10/14 = 0.2857` | 0 |
| `RU` | learn → 0.3 | review → 0.7 | review → 0.7 |
| `PN` | no_study_activity → 0.5 | low_quiz_score → 1.0 | strong_quiz_score → 0.2 |
| `W` | `115/115 = 1.0` | `80/115 = 0.6957` | `50/115 = 0.4348` |
| Base | `0.2250 + 0.105 + 0.10 + 0.10 = 0.5300` | `0.1000 + 0.245 + 0.20 + 0.0696 = 0.6146` | `0 + 0.245 + 0.04 + 0.0435 = 0.3285` |
| Chống bỏ đói | +0.15 | +0.15 | +0.15 |
| Áp lực / Nguy cấp / Cơ hội cuối | 0 (`115 / 450 = 0.26 < 0.5`) | 0 | 0 (không deadline) |
| **Priority** | **0.6800** | **0.7646** | **0.4785** |

B thắng: **review 30 phút, 18:00-18:30**.

**Ngày D, lượt chọn 2** (đã dùng 30 phút):

- B: bước kế tiếp (flashcards) có pace `D+3`, và B không thiếu thời gian, nên chưa sẵn sàng.
- A: `W` vẫn là 1, Priority = 0.68 > C 0.4785. A được chọn.
- Buổi S+F là buổi nặng (có summary), buổi trước (review) không nặng, nên nghỉ 20 phút. Con trỏ ở 18:30 → **S+F 18:50-19:25**. Đã dùng 65/90 phút.

**Lượt 3:** quiz của A cần `gap = 1` ngày; review của C (30 phút) vượt daily target (65 + 30 > 90). Ngày `D` kết thúc; C review vào `D+1` 18:00.

Kết quả đầy đủ khi chạy `plan_schedule` với dữ liệu này (D = thứ Hai 2026-09-28, mỗi ngày 18:00-20:00): B review `D` 18:00 · A S+F `D` 18:50 · C review `D+1` · A quiz `D+2` · B flashcards và A final review `D+3` · C flashcards `D+4` · B quiz_retry `D+7`. Tổng 245 phút, không thiếu.

---

## 4. Thuật toán phân bổ lịch học

Hàm chính: `plan_schedule` → `_allocate` (`study_scheduler.py:770-876`).

### 4.1. Thời gian trống

1. **Khung thời gian lập lịch** (`_horizon_end`, dòng 494-501):
   - Không deadline: `today + 14`.
   - Có deadline: `deadline muộn nhất − 1`, và tối thiểu `today + 14` nếu có tài liệu không deadline.
   - Tối đa `today + 42`.
2. **Phút trống từng ngày** (`free_minutes_by_date`, `study_time.py:77-137`):
   - Gộp availability theo ngày và lặp theo thứ (`weekday()`, 0 = thứ Hai);
   - trừ các dòng busy của Google Calendar;
   - với hôm nay, trừ phần đã trôi qua, làm tròn **lên** mốc 30 phút (ví dụ 18:20 → 18:30).
3. **Trừ buổi đã bận** kèm đệm khoảng nghỉ hai bên: `[start − gap, end + gap)` (`_free_by_date`, `study_scheduler.py:594-604`).
4. **Phút thoải mái**: `daily_capacity[day] = min(daily_target_minutes, tổng phút trống)` (dòng 794-797). "Availability là cho phép, không phải nghĩa vụ" (comment dòng 101).
5. **Ngày khả dụng**: ngày có ≥ 20 phút thoải mái (dòng 799).
6. **[Ngoại lệ]** Cửa sổ ôn cuối không có ngày khả dụng nào (ví dụ cuối tuần trống): dời bắt đầu về ngày khả dụng cuối cùng trước đó, nếu ngày ấy không sớm hơn `deadline − 4` (`_widen_empty_final_windows`, dòng 646-658).

### 4.2. Thời lượng, khoảng nghỉ, giới hạn ngày

| Quy tắc | Giá trị | Vị trí |
|---|---|---|
| Thời lượng bước | Bảng 1.3, hoặc 30-40 phút cho buổi gộp | `estimate_duration`, `combined_minutes` |
| Tổng phút mỗi ngày | ≤ `daily_target_minutes` | dòng 832 |
| Buổi nặng (`summary`, `quiz`, `quiz_retry`; buổi gộp nặng nếu có một hoạt động nặng) | ≤ 2/ngày | dòng 106-107, 834 |
| Nghỉ giữa hai buổi | `session_gap_minutes` (20); giữa hai buổi nặng liền nhau dùng `heavy_gap_minutes` | dòng 836 |
| Số buổi mỗi tài liệu mỗi ngày | ≤ 2 | dòng 108, 817 |
| Căn giờ bắt đầu | Bội số 5 phút | dòng 109, `_find_slot` 607-612 |
| Khoảng cách giữa các bước | `gap_days` + quy tắc "ôn cuối không cùng ngày ngay sau quiz" | `ready_date`, dòng 189-196 |

### 4.3. Chọn tài liệu, ngày và giờ

**Pacing** (`_pace_days`), chỉ khi `spread = True` (luôn như vậy với Balanced, trừ bản dự phòng):

- **Điểm cuối giãn** (`spread_end`): ngày trước cửa sổ ôn cuối (có deadline); hoặc `target_date` nếu sớm hơn; hoặc `today + 6` (7 ngày) nếu linh hoạt.
- Tài liệu linh hoạt không có `target_date` mà ngày khả dụng ít hơn số bước thì kéo dài cho đủ.
- Bước thứ `i` trong `k` bước `learn`/`review` được gán ngày khả dụng ở vị trí `round(i · N/k + offset)`, với `N` = số ngày khả dụng trong khoảng giãn.
- `offset = min(rank / số tài liệu · N/k, rank)`, trong đó `rank` là thứ hạng theo deadline, rồi `target`, rồi `document_id`. Offset làm các tài liệu so le nhau.
- Tài liệu có điểm quiz (bước đầu là review) không có offset, để bắt đầu ngay.
- Ngày pace không bao giờ sớm hơn `earliest` của bước.
- Bước `finish` và `final` không bị pace.

**Vòng lặp từng ngày** (dòng 806-855), từ `today` đến `end`:

1. **Loại bước đã hết hạn**: bước có `latest < ngày` bị đưa vào danh sách "không xếp được" (dòng 808-812).
2. Lặp lại cho đến khi không đặt được gì nữa:
   - **Lọc bước sẵn sàng** (dòng 816-821): `ready_date ≤ ngày`, tài liệu chưa có đủ 2 buổi hôm nay. Với `spread`, phải thêm một trong các điều kiện:
     - tài liệu đang thiếu thời gian (`_short_of_time`, dòng 722-735: áp lực ≥ 0.5, hoặc số ngày còn lại < số bước + số ngày trống bắt buộc);
     - **hoặc** đã đến ngày pace **và** `_spread_allows` (buổi thứ hai cùng ngày chỉ khi số ngày còn lại trong khoảng giãn ít hơn số bước còn lại, dòng 738-745).
   - **Tính Priority** (mục 3), sắp xếp giảm dần.
   - **Thử lần lượt từ cao xuống thấp**: bỏ qua nếu vượt daily target hoặc vượt số buổi nặng; tìm khung đầu tiên trong khoảng trống của ngày, bắt đầu sau `con trỏ + khoảng nghỉ`.
   - Đặt được thì tạo `ProposedSession`, cập nhật con trỏ, số phút đã dùng, `sessions_by_day`, `last_date`, rồi tiến tới bước kế tiếp của tài liệu.
3. Sang ngày tiếp theo.

Giờ trong ngày luôn là **khung sớm nhất còn hợp lệ** sau buổi trước cộng khoảng nghỉ. Không có tham số "giờ ưa thích".

### 4.4. Hoạt động có thứ tự phụ thuộc

- Mỗi tài liệu có **con trỏ** `index`. Chỉ bước hiện tại được xét; bước sau chỉ mở khi bước trước đã đặt. Vì vậy thứ tự summary → flashcards → quiz → ôn luôn được giữ.
- `gap_days` buộc bước sau cách bước trước tối thiểu N ngày (quiz đầu tiên cách 1 ngày sau học mới; `quiz_retry` cách 1 ngày).
- Ôn cuối sau một quiz/quiz_retry không được cùng ngày (dòng 194-195).
- **[Ngoại lệ]** Ôn cuối **coi như đã làm** nếu quiz hoặc quiz_retry đã đặt trong cửa sổ ôn cuối; khi đó nó không bị tính là thiếu (`final_satisfied_by_retrieval`, dòng 198-202).
- Buổi gộp đóng gói hai bước liên tiếp vào một buổi. Lúc thực hiện, các bước làm theo thứ tự (`complete_session_step`); riêng bước quiz có thể được hoàn thành trước (`complete_quiz_activity`, `study_planner_store.py:1253-1318`).

### 4.5. Khi không đủ thời gian

- Thuật toán **không nhồi thêm** vượt giới hạn. Mọi bước không đặt được đi vào `CapacityReport.unscheduled` (dòng 856-875).
- `status = "at_risk"` nếu `shortfall_minutes > 0`, ngược lại `"on_track"`.
- Báo cáo có `required_minutes`, `scheduled_minutes`, `shortfall_minutes`, `schedulable_minutes` (tổng phút thoải mái) và `available_minutes` (phút trống thô).
- **Dự phòng**: `plan_schedule` chạy thêm bản xếp sớm nhất và dùng bản này nếu nó thiếu ít phút hơn (dòng 776-780).
- Guardrails `+0.5`, `+1.0`, `+1.0` và `_short_of_time` đẩy tài liệu sắp trễ lên trước và bỏ qua pacing.
- `deadline_risks` (dòng 748-767) tạo cảnh báo `deadline_at_risk` cho từng tài liệu: số buổi và số phút thiếu, có thiếu ôn cuối không, buổi cuối cùng đã xếp được.
- Preview vẫn trả về kết quả bình thường. Confirm cho lưu kế hoạch thiếu một phần, nhưng nếu **không xếp được buổi nào** thì trả lỗi `nothing_to_schedule` (`study_plan_api_service.py:356-361`).
- Sau khi confirm, các hoạt động còn thiếu xuất hiện trong **Study Queue** (`GET /candidates`, `list_live_candidates`, dòng 661-679) kèm `queue_reason`:
  - `held_by_pacing`: vẫn còn khung trống, nhưng daily target hoặc khoảng cách giữa các bước giữ nó lại;
  - `no_room_before_deadline` / `no_room`: thật sự hết chỗ (`study_placement.queue_reason`, dòng 196-228).
- Người dùng có thể kéo hoạt động vào lịch (`POST /candidates/place`).

---

## 5. Preview, Confirm và Adaptation

### 5.1. Preview

**Frontend:**

- **Desktop**: `plannerQueueAutoPreview` (`planner.js:1710`) tự gọi preview, debounce 450 ms (`PCAL_PREVIEW_DELAY_MS`, `app.js:1426`), mỗi khi tài liệu, mục tiêu hoặc availability đổi. Chỉ chạy khi có plan, ≥ 1 tài liệu, ≥ 1 availability và plan **chưa** confirm (`plannerReadyToPreview`, dòng 1635-1637). Kèm `placements` nếu người dùng đã kéo buổi đề xuất (`plannerScheduleBody`).
- **Màn hình nhỏ**: nút "Generate preview" → `plannerGeneratePreview` (`planner.js:1498`).

**API → Backend:** `POST /api/planner/plans/{id}/preview` (`planner_v2.py:228`) → `preview_plan` (`study_plan_api_service.py:304-339`) → `_schedule_plan` (dòng 210-254):

1. Kiểm tra offset, tính `local_now`.
2. Plan không có tài liệu → lỗi `no_materials`.
3. Có deadline **trước hôm nay** → lỗi `deadline_passed`. Deadline đúng hôm nay vẫn được chấp nhận.
4. Lấy availability hiệu lực (có Google busy) → `build_scheduling_context`.
5. `plan_schedule(context, scheduler_config(owner))` → `apply_placements` (`study_placement.py:128-178`). Placement chỉ được nhắm vào **ứng viên do server đề xuất** (`candidate_key = document|activity|thứ tự`), và phải: ở mốc 15 phút, ở tương lai, nằm trong availability, không sau deadline, không chồng buổi khác. Placement sai bị đưa vào `rejected`; hoạt động giữ vị trí cũ.
6. Cảnh báo: `no_availability`, `document_missing`, cảnh báo Google, `deadline_at_risk`.

**Database:** **không ghi gì**. Response có `persisted: false`.

### 5.2. Confirm

**Frontend:** `plannerAcceptPlan` (desktop, `planner.js:1847`) hoặc `plannerConfirm` (`planner.js:1519`) → `POST /plans/{id}/confirm`. Body **giống preview**: chỉ có offset và placements, không gửi danh sách buổi.

**Backend:** `confirm_plan` (`study_plan_api_service.py:342-377`):

1. Plan đã có buổi `scheduled`/`in_progress` → 409 "already confirmed".
2. **Tính lại lịch từ đầu** bằng `_schedule_plan`. Placement nào sai hoặc cũ → 409 `placement_rejected`, không lưu gì.
3. Không có đề xuất nào → 400 `nothing_to_schedule`.
4. Kiểm tra mỗi buổi ≥ 20 phút.
5. `confirm_plan_sessions` (`study_planner_store.py:1097-1126`): **một transaction `BEGIN IMMEDIATE`**, kiểm tra lại, chèn tất cả `study_sessions` (status `scheduled`, `reason`, `priority_snapshot`, `steps_json`) và một dòng `schedule_runs` (`reason="confirm"`). Hai lần confirm đồng thời không thể cùng thành công.
6. Đồng bộ Google Calendar nếu đã kết nối (`_with_calendar_sync`, dòng 90-95). Lỗi đồng bộ không hoàn tác kế hoạch.

| | Preview | Confirm |
|---|---|---|
| Tính lịch | Có | Có (tính lại trên server) |
| Ghi DB | Không | Có, một transaction |
| Placement sai | Bỏ qua placement đó, trả `rejected` | Từ chối toàn bộ (409) |
| Kế hoạch thiếu thời gian | Trả về `at_risk` | Vẫn lưu được, trừ khi không có buổi nào |
| Có thể lặp lại | Tùy ý | Chỉ một lần cho mỗi plan (khi chưa có buổi đang hoạt động) |

Sau confirm, mọi thay đổi đi qua Adaptation, Reschedule hoặc Study Queue. Không có nút "tạo lại toàn bộ lịch" cho plan đã confirm.

### 5.3. Adaptation: cơ chế chung

`study_adaptation.propose_adaptation` (`study_adaptation.py:457-625`) chỉ **đề xuất** các thay đổi tối thiểu: `added`, `moved`, `cancelled`, `unchanged_count`, `warnings`, `significance`.

- Chỉ buổi `scheduled` **trong tương lai** của tài liệu liên quan mới có thể đổi. Buổi completed, in_progress, skipped, missed và rescheduled là lịch sử, vẫn chiếm chỗ.
- Danh sách bước cần có lấy lại từ `_build_steps` với trạng thái mới nhất. `_reconcile_document` (dòng 287-404) đi qua từng bước:
  - **khớp** với buổi đã có (`_matches`, dòng 259-273) mà vẫn hợp lệ → giữ;
  - khớp nhưng không còn hợp lệ → **dời** (`_place`, dòng 417-438: ưu tiên ngày chưa có buổi của tài liệu và theo pacing; không được thì lấy khung sớm nhất hợp lệ);
  - không còn chỗ → **hủy** và cảnh báo;
  - bước thiếu → **thêm**;
  - buổi thừa → **hủy** (tùy loại trigger).
- Các ràng buộc giống thuật toán chính: availability, đệm nghỉ, daily target, số buổi nặng, số buổi/tài liệu/ngày, `gap_days`, không sau deadline (`_Calendar.find_on`, dòng 210-234).
- **[Ngoại lệ]** Buổi `manual_edit` (người dùng tự đặt giờ hoặc độ dài) không bao giờ bị dời, đổi độ dài hay hủy; nếu không còn hợp lệ thì chỉ cảnh báo `manual_session_conflict` (dòng 325-335, 407-414).
- **Mức độ**: `small` nếu ≤ 2 thay đổi **và** ≤ 1 tài liệu; ngược lại `large` (`AdaptationConfig`, dòng 49-57; dòng 617-618).

API:

- `POST /adaptation/preview` (`planner_v2.py:206`) → `propose_adaptation`: chỉ đọc.
- `POST /adaptation/apply` (`planner_v2.py:219`) → `apply_adaptation` (`study_plan_api_service.py:758-796`):
  - **tính lại** đề xuất trên server;
  - không có thay đổi → `applied: false`;
  - `large` **hoặc** trigger `quiz_completed` mà không có `confirm = true` → `requires_confirmation: true`, không ghi (đề xuất sau quiz luôn qua Preview → Confirm);
  - còn lại → `apply_adaptation_changes` (`study_planner_store.py:1425-1532`), một transaction:
    - so **fingerprint** toàn bộ buổi của plan; khác thì 409 `stale_plan`;
    - buổi bị dời: bản gốc thành `rescheduled`, thêm bản mới có `rescheduled_from`;
    - buổi bị hủy thành `cancelled`;
    - buổi missed được thay thế thành `rescheduled`.

### 5.4. Từng sự kiện

| Sự kiện | Frontend gọi | Trigger | Tự động hay cần xác nhận | Logic đề xuất |
|---|---|---|---|---|
| **Hoàn thành quiz** | Backend tự hoàn thành buổi quiz khi nộp bài (`quiz_attempts.py` → `complete_quiz_from_attempt`). Sau đó `plannerAdaptAfterQuiz` gọi `apply` cho mọi plan đang hoạt động có tài liệu đó. Quiz luyện tập từ flashcards không kích hoạt | `quiz_completed` | Hoàn thành buổi: **tự động** (chỉ khi buổi đã Start, hoặc là buổi đang làm duy nhất khớp quiz đó). Điều chỉnh lịch: **luôn cần người dùng duyệt** (Preview → Confirm) | **Chỉ thêm, không dời/hủy/ghi đè** buổi đã confirm, không đụng buổi đã hoàn thành. ≥ 60%: lịch giữ nguyên. < 60%: đề xuất một Review (30 phút) và một Quiz Retry (30 phút) (`after_quiz_followups` + `_add_followups`). Review/Retry đã có và còn sắp tới sau thời điểm quiz (kể cả trong buổi gộp) được dùng lại; chỉ thêm cái thiếu, Review trước Retry. Tôn trọng availability, Google Calendar, daily target và deadline; không vừa → cảnh báo `no_slot_before_deadline` / `no_available_slot` với thông điệp rõ ràng, các buổi khác giữ nguyên. Study Queue đề xuất đúng các follow-up còn thiếu này |
| **Bỏ lỡ buổi** | Không có job nền đổi status thành `missed`. Buổi `scheduled` có `scheduled_end ≤ now` được **coi** là missed (`plannerIsOverdue`, `planner.js:694`; server chặn Start ở `start_session`, dòng 480-482). Khi người dùng bấm Reschedule cho buổi quá hạn → `plannerRescheduleThroughAdaptation` (`planner.js:1017`) | `session_missed` | **Người dùng khởi động** (bấm Reschedule). Small áp dụng ngay; large cần duyệt. Không có thay đổi thì chạy reschedule thường | Chỉ thêm **một** buổi thay thế cùng loại (`reason = rescheduled`, `rescheduled_from`), có thể dời các buổi sau để giữ thứ tự. Không hủy buổi nào (`cancel_unmatched = False`). Bước đã có buổi muộn hơn đảm nhận → không thêm |
| **Bỏ qua buổi (Skip)** | `POST /sessions/{id}/skip` → nếu đổi trạng thái thì `plannerAdapt(session_skipped)` (`planner.js:944-946`) | `session_skipped` | Skip: người dùng. Điều chỉnh: **tự động nếu small** | Như missed |
| **Đổi availability** | Plan **chưa** confirm: tự chạy lại preview. Plan **đã** confirm: debounce 800 ms → `plannerAdapt(availability_changed)` (`plannerAfterAvailabilityChange`, `planner.js:1766-1776`) | `availability_changed` | **Tự động nếu small**; large cần duyệt | Chỉ **dời** các buổi không còn nằm trong availability hoặc bị chồng (ưu tiên giữ cùng ngày). **Không thêm, không hủy** trừ khi không còn chỗ (`can_add = False`). Buổi manual chỉ được cảnh báo |
| **Đổi deadline / mục tiêu** | `pcalSaveGoal` (`planner.js:1815-1832`) → nếu deadline đổi thì `plannerSuggestAdaptation` (`planner.js:510`) gọi **preview** | `deadline_changed` | **Luôn cần người dùng duyệt**: chỉ preview; bấm Accept mới gọi `apply` với `confirm = true` (`planner.js:1143-1144`, `1274-1275`) | Dựng lại bước với deadline mới, dời buổi (ưu tiên giữ ngày cũ), hủy buổi thừa, thêm buổi thiếu. Deadline mới đã qua → chỉ cảnh báo |
| **Thêm tài liệu vào plan đã confirm** | `pcalAddMaterial` (`planner.js:1778-1797`): có deadline → `deadline_changed`; không → `plannerProposeNewMaterials` (`materials_added`) | `materials_added` / `deadline_changed` | **Cần duyệt** (chỉ preview) | Đề xuất buổi cho tài liệu chưa có buổi nào, chỉ trong thời gian trống; buổi cũ giữ nguyên |
| **Đổi Study Preferences** | `PUT /preferences` | Không có | Không đổi buổi hiện có | Chỉ ảnh hưởng preview, adaptation, Study Queue và reschedule **sau này** (`planner_v2.py:297-306`) |
| **Xóa tài liệu khỏi plan** | `DELETE /materials/{id}` | Không có | Tự động | Buổi của tài liệu bị xóa theo (FK `ON DELETE CASCADE`), đồng bộ Google |

Các thao tác **người dùng tự làm** trên buổi đã confirm:

- **Start / Complete / Complete step** (`planner_v2.py:258-275`): `scheduled → in_progress → completed`; buổi gộp phải xong cả hai bước (`transition_session`, `study_planner_store.py:1160-1201`). Start trả về công cụ cần mở; không sinh nội dung gì.
- **Reschedule** (`reschedule_session`, `study_plan_api_service.py:560-622`):
  - **không chọn giờ**: tìm khung trống đầu tiên trước deadline bằng `find_next_slot` (`study_scheduler.py:618-632`), không được thì sau deadline (`after_deadline = true`, trong 14 ngày), và không đổi gì khác;
  - **kéo thả hoặc sửa giờ/độ dài**: kiểm tra bằng `validate_window`, đánh dấu `manual_edit` (dòng 625-646).
  - Buổi gốc thành `rescheduled`, buổi mới có `rescheduled_from`.
- **Đặt hoạt động từ Study Queue** (`place_live_candidate`, dòng 682-715): kiểm tra ứng viên còn đúng và khung hợp lệ, ghi qua `apply_adaptation_changes` (có fingerprint).

### 5.5. Tóm tắt tự động / cần xác nhận

- **Hoàn toàn tự động**:
  - đánh dấu buổi quiz hoàn thành khi nộp bài;
  - áp dụng adaptation **small** sau skip, missed (khi bấm Reschedule) và thay đổi availability;
  - chạy lại preview khi plan chưa confirm.
- **Cần người dùng xác nhận**:
  - Confirm kế hoạch ban đầu;
  - mọi adaptation **large**;
  - mọi đề xuất Review/Quiz Retry sau quiz;
  - mọi đề xuất sau khi đổi deadline/mục tiêu hoặc thêm tài liệu (luôn qua bước duyệt);
  - đặt hoạt động từ Study Queue;
  - kéo thả hoặc sửa buổi.
- **Không bao giờ tự động**:
  - đổi status sang `missed` (chỉ suy ra theo thời gian);
  - tạo summary, flashcards hoặc quiz;
  - sửa buổi `manual_edit`;
  - đổi buổi khi lưu preferences.

---

## 6. Thứ tự thực thi tóm tắt (Frontend → API → Backend → Algorithm → Database)

1. **Frontend**: thêm tài liệu (`pcalAddMaterial`) → `POST /plans` (nếu chưa có) → `POST /plans/{id}/materials` → DB `study_plans`, `study_plan_materials`.
2. **Frontend**: kéo availability → `POST /api/planner/availability` → `add_availability` gộp khoảng → DB `availability_slots`.
3. **Frontend**: (tùy chọn) đổi preferences → `PUT /api/planner/preferences` → DB `study_preferences`.
4. **Frontend**: auto preview hoặc nút → `POST /plans/{id}/preview` → `preview_plan` → `_schedule_plan`:
   - `build_scheduling_context`: material + `DocumentStudyState` (đọc summary, flashcards, quiz, sessions), availability + Google busy, busy sessions;
   - `plan_schedule`: `_build_steps` → `_combine_steps` → free time, capacity → `_pace_days` → vòng lặp ngày + `_priority` → `CapacityReport`;
   - `apply_placements` → response (không ghi DB).
5. **Frontend**: Accept/Confirm → `POST /plans/{id}/confirm` → tính lại như bước 4 → `confirm_plan_sessions` (một transaction) → DB `study_sessions` + `schedule_runs` → Google sync.
6. **Thực hiện**: Start → mở công cụ; nộp quiz → backend tự hoàn thành buổi → frontend gọi adaptation `quiz_completed` (đề xuất Review/Retry khi < 60%, người dùng duyệt).
7. **Thay đổi**: skip, missed, availability → `adaptation/apply` (small tự áp dụng); deadline, tài liệu mới → `adaptation/preview` → người dùng duyệt → `adaptation/apply` (`confirm = true`) → `apply_adaptation_changes` (một transaction, fingerprint) → DB `study_sessions` (scheduled, rescheduled, cancelled).
