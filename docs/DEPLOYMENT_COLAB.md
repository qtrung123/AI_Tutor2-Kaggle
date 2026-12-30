# Triển khai AI Tutor trên Google Colab

Google Colab là môi trường triển khai chính thức. Notebook:
[`AI_Tutor_Colab_Demo (1).ipynb`](<../AI_Tutor_Colab_Demo (1).ipynb>). Triển khai trên Kaggle đã ngừng;
notebook và hướng dẫn cũ còn trong lịch sử Git (tag `thesis-evaluated`).

Một số tên vẫn chứa chữ "kaggle" (`deployment/start_kaggle.sh`, `deployment/nginx.kaggle.conf`,
`/kaggle/working`) nhưng **đang được Colab sử dụng**. Không đổi `/kaggle/working/AI_Tutor2`: đường dẫn
tuyệt đối của tài liệu được lưu trong cơ sở dữ liệu.

## 1. Kiến trúc

```text
https://ai-tutor-gateway.<account>.workers.dev        (URL cố định cho người dùng)
        |  Cloudflare Worker, proxy tới origin lưu trong Workers KV (khoá ORIGIN_URL)
        v
https://<random>.trycloudflare.com                    (Quick Tunnel, đổi mỗi lần chạy)
        v
nginx 127.0.0.1:7860
   |-- /api/* --> FastAPI 127.0.0.1:8000 --> Ollama 127.0.0.1:11434 (GPU)
   `-- /*     --> Node.js 127.0.0.1:3000          SQLite + Chroma + data/ trong /kaggle/working/AI_Tutor2
                                                  <-> Google Drive (snapshot ~10 phút)
```

- Notebook mở Quick Tunnel trong lúc service khởi động. Nó chỉ ghi URL vào Workers KV sau khi tunnel trả
  health đúng với instance id của lần chạy này, nên một phiên khác đang chạy tốt không bị thay sớm.
- "Permanent AI Tutor URL (verified)" chỉ được in khi URL Worker trả về đúng instance id đó. Workers KV
  có độ trễ lan truyền khoảng 60 giây.
- Mã nguồn Cloudflare Worker **không** nằm trong repository này; notebook chỉ cập nhật KV.
- UI và API cùng origin. Giới hạn upload là 100 MB, timeout 600 giây (`deployment/nginx.kaggle.conf`).

## 2. Colab Secrets

Tạo ở biểu tượng chìa khoá bên trái và bật **Notebook access**. Không dán giá trị vào cell.

| Secret | Dùng cho |
| --- | --- |
| `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_CALENDAR_REDIRECT_URI`, `GOOGLE_CALENDAR_TOKEN_ENCRYPTION_KEY`, `AI_TUTOR_FRONTEND_URL` | Google Calendar. Redirect URI và frontend URL nên theo URL Worker cố định |
| `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_KV_NAMESPACE_ID` | URL cố định. Thiếu thì app vẫn chạy qua URL trycloudflare tạm |

Tất cả đều tuỳ chọn: thiếu secret nào thì chỉ tính năng tương ứng không hoạt động.

## 3. Chạy notebook

1. Mở notebook trong Colab và chọn runtime có GPU (đã thử với T4).
2. Kiểm tra cell cấu hình, đặc biệt là `DRIVE_BACKUP_DIR`. Chỉ sửa giá trị trong cell này.
3. Chọn **Run All**, cho phép truy cập Drive, rồi mở URL in ở cuối.

Khi Run All lại trong cùng runtime, các bước không đổi (cài đặt, kéo model, khởi động service) được bỏ
qua. Đặt `FORCE_RESTART = True` để buộc khởi động lại.

`start_kaggle.sh` kiểm tra chế độ lưu trữ, chạy Ollama, kéo và warm model mặc định cùng `bge-m3`, kiểm
tra embedding marker của Chroma, index tăng dần `data/`, khởi động Uvicorn, Node và nginx, rồi kiểm tra
`/api/health`. Trong lúc đó Qwen được warm song song.

## 4. Model

- Năm model cho người dùng chọn: `qwen-2.5-7b` (mặc định), `gemma3-12b`, `llama3.1-8b`, `mistral-7b`,
  `phi3.5-mini`. Cell cấu hình chỉ ghi Qwen; `start_kaggle.sh` tự thêm bốn model còn lại.
- Chỉ Qwen và `bge-m3` được kéo khi khởi động. Các model khác được kéo khi dùng lần đầu.
  `PRELOAD_ALL_MODELS = True` chỉ dành cho benchmark.
- `AI_TUTOR_VISION = "auto"` đọc hình trong PDF bằng `qwen2.5vl:3b` khi có GPU. Kéo lỗi thì dùng OCR.
- `OLLAMA_EMBEDDING_MODEL` phải là model đã dùng để tạo Chroma. Tên được ghi trong
  `vectorstore/.embedding_model`. Nếu khác, script giữ bản Chroma cũ dưới tên có timestamp rồi index lại;
  `REBUILD_CHROMA_ON_EMBEDDING_CHANGE=0` làm script dừng thay vì tự rebuild.
- GGUF cục bộ (tuỳ chọn): nếu `OLLAMA_CHAT_MODEL` không phải `hf.co/...` và chưa có, script tạo model từ
  `GGUF_MODEL_PATH`.
- vLLM (tuỳ chọn): `LLM_BACKEND=vllm`, `deployment/start_vllm.sh`, cổng 8001. Notebook không dùng.

## 5. Lưu và khôi phục dữ liệu (Google Drive)

Ổ đĩa Colab mất khi runtime bị xoá. Notebook lưu `data/` và `vectorstore/` vào `DRIVE_BACKUP_DIR`:

- **Lưu** tự động khoảng 10 phút một lần và khi chạy cell lưu thủ công. Mọi database SQLite được sao chép
  bằng backup API và kiểm tra. Bản mới chỉ thay bản cũ sau khi đọc lại từ Drive và khớp checksum; bản
  trước đó được giữ trong `data.previous` và `vectorstore.previous`.
- **Khôi phục** khi khởi động, chỉ khi runtime chưa có dữ liệu. Snapshot được kiểm tra trên bản sao cục
  bộ trước. Backup của notebook cũ (không có checksum) vẫn dùng được.
- `RESTORE_SNAPSHOT` để `"auto"`. Chỉ đổi khi notebook dừng và yêu cầu chọn `"current"` hoặc `"previous"`.
- Trước khi ngắt kết nối: chạy cell lưu, chờ `Saved state to Google Drive (verified)`, rồi chạy
  `drive.flush_and_unmount()` để Drive tải lên xong.
- Notebook từ chối ghi vào thư mục có tên chứa `TutorFlow_Preserved` (dữ liệu đánh giá).

## 6. Kiểm tra service và log

```bash
curl -fsS http://127.0.0.1:7860/api/health
ollama list
ollama ps
nvidia-smi
tail -n 100 /kaggle/working/ai-tutor-logs/backend.log   # hoặc ollama.log, frontend.log, nginx.log, cloudflared.log
```

`/api/health` không chạy inference; nó báo model nào còn thiếu. Sau khi model trả lời ít nhất một lần, cột
`PROCESSOR` của `ollama ps` cho biết model chạy trên GPU hay bị offload sang CPU.

## 7. Tuỳ chọn: durable mode (Supabase)

Cấu hình này **không** dùng trong notebook. Khi có `DATABASE_URL`, dữ liệu nằm ngoài runtime:

| Dữ liệu | Nơi lưu |
| --- | --- |
| Tài khoản, hội thoại, tài liệu, summary, flashcard, quiz, planner, Google Calendar | Supabase PostgreSQL |
| Chunk và embedding `bge-m3` (1024 chiều) | pgvector, bảng `document_chunks` |
| File gốc PDF/TXT | Supabase Storage, bucket **private** `ai-tutor-documents` |

Để bật, bỏ `AI_TUTOR_ALLOW_SQLITE` khỏi `APP_ENV` và đặt ba biến môi trường sau trước cell service. Notebook
hiện không tự đọc chúng từ Colab Secrets, nên phải thêm tên vào `SECRET_KEYS`.

| Biến | Giá trị |
| --- | --- |
| `DATABASE_URL` | `postgresql://USER:PASSWORD@HOST:PORT/postgres?sslmode=require`. Dùng **pooler** nếu runtime không có IPv6. Percent-encode ký tự đặc biệt trong mật khẩu (`@` → `%40`) |
| `SUPABASE_URL` | `https://<project-ref>.supabase.co` |
| `SUPABASE_SERVICE_ROLE_KEY` | Chỉ dùng phía server, không bao giờ gửi xuống trình duyệt |

Script chạy `python -m backend.durable_setup` trước khi tải model và dừng nếu thiếu cấu hình, không kết nối
được, thiếu pgvector hoặc bucket đang public. Nó không âm thầm quay về SQLite. Khi thành công, log có bốn
dòng `[db]`, `[vectors]`, `[storage]`, `[security]`. `AI_TUTOR_DOCUMENT_STORAGE=local` giữ file gốc trên đĩa.
Bảng chỉ được tạo hoặc bổ sung, không bị xoá. Dữ liệu SQLite cũ **không** được tự động chuyển sang.

Nếu role không đủ quyền tạo pgvector, chạy một lần trong Supabase SQL Editor:

```sql
create extension if not exists vector with schema extensions;
```

App tự bật Row Level Security và thu hồi quyền của `anon`/`authenticated` trên các bảng của nó. Kiểm tra
hoặc chạy tay:

```sql
select relname from pg_class c join pg_namespace n on n.oid = c.relnamespace
where n.nspname = 'public' and c.relkind = 'r' and not c.relrowsecurity;   -- phải rỗng
alter table public.<table> enable row level security;
revoke all on table public.<table> from anon, authenticated;
```

**Nghiệm thu:**

1. Tạo tài khoản test, upload một PDF, hỏi một câu RAG, tạo summary, flashcard, quiz và study plan.
2. Ghi lại kết quả của `python -m deployment.db_status --email <email-test>` (chạy trong thư mục project).
3. Xoá runtime, Run All lại, chạy lại lệnh đó: `user_id`, `document_id`, `vectors` và số dòng phải giống hệt.
4. Mở tài liệu trong trình xem và hỏi lại câu RAG.
5. Đăng nhập tài khoản thứ hai: không thấy dữ liệu của tài khoản test.

## 8. Lỗi thường gặp

- **Notebook dừng vì checksum không khớp:** đọc thông báo, rồi chọn `RESTORE_SNAPSHOT` (mục 5).
- **`BACKUP FAILED`:** snapshot trước vẫn còn trên Drive. Chưa ngắt kết nối; xử lý lỗi được in rồi lưu lại.
- **URL Worker chưa "verified":** KV hoặc DNS có thể đang lan truyền. Kiểm tra ba secret `CLOUDFLARE_*`; trong lúc chờ dùng URL trycloudflare tạm.
- **Google OAuth quay về sai trang:** `GOOGLE_CALENDAR_REDIRECT_URI` và `AI_TUTOR_FRONTEND_URL` phải trỏ tới URL Worker cố định.
- **`DATABASE_URL is not set`:** cell cấu hình thiếu `AI_TUTOR_ALLOW_SQLITE: 1`.
- **Health báo thiếu model:** xem `ollama.log` và `ollama-pull-*.log`; tên trong `ollama list` phải khớp cấu hình.
- **502 Bad Gateway:** xem log backend và frontend, rồi chạy lại với `FORCE_RESTART = True`.
- **Model chạy trên CPU:** kiểm tra `ollama ps` và VRAM; chọn runtime có GPU.
- **`git pull --ff-only` thất bại:** thư mục project trong runtime có thay đổi cục bộ. Lưu dữ liệu trước, vì `data/` và `vectorstore/` cũng nằm trong thư mục đó, rồi dùng runtime mới.
