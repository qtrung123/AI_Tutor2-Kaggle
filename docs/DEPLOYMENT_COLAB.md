# Deployment on Google Colab

Google Colab is the supported deployment, using [`AI_Tutor_Colab.ipynb`](../AI_Tutor_Colab.ipynb).

```text
Cloudflare Worker (permanent URL)  ->  Cloudflare Quick Tunnel (new URL on every start)
  ->  nginx :7860  ->  /api/*  FastAPI :8000  ->  Ollama :11434 (GPU)
                   ->  /*      Node.js :3000
```

## 1. Setup

1. Open the notebook in Colab and choose **Runtime → Change runtime type → T4 GPU**.
2. In the configuration cell, set `DRIVE_BACKUP_DIR` to your own Google Drive folder. Leave `PROJECT_ROOT`
   unchanged: document paths under `/kaggle/working` are stored in the database.
3. Add the secrets you need under the key icon and enable **Notebook access**. Never paste them into a cell.

All secrets are optional; without one, only its feature is unavailable.

| Secrets | Feature |
| --- | --- |
| `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_KV_NAMESPACE_ID` | Permanent URL. Without them, use the temporary `trycloudflare.com` URL. |
| `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_CALENDAR_REDIRECT_URI`, `GOOGLE_CALENDAR_TOKEN_ENCRYPTION_KEY`, `AI_TUTOR_FRONTEND_URL` | Google Calendar. The redirect URI and frontend URL must use the permanent URL. |

The permanent URL needs a Cloudflare Worker that forwards requests to the address stored under the
Workers KV key `ORIGIN_URL`. The Worker's code is not part of this repository. With another Cloudflare
account, also change `GATEWAY_URL` in the tunnel cell.

## 2. Startup

Choose **Runtime → Run all** and allow access to Google Drive. The notebook updates the code from `main`,
restores the saved data, installs the dependencies, opens the tunnel and runs `deployment/start_colab.sh`.
That script starts Ollama, prepares the models, checks and updates the document index, and starts FastAPI,
Node.js and nginx.

Open the URL printed at the end. The permanent URL is shown as "verified" only after it reaches this
runtime. Running all cells again reuses healthy services; set `FORCE_RESTART = True` to restart them.

`deployment/start_kaggle.sh` only forwards to `start_colab.sh`, so that older notebook copies still work.

## 3. Models

- Startup downloads only `qwen-2.5-7b` and `bge-m3`. The other four models are downloaded when first used, so
  their first response takes longer.
- One language model is kept in GPU memory at a time, to fit a T4.
- Do not change `OLLAMA_EMBEDDING_MODEL` for existing data: the vector store is then rebuilt.
- `AI_TUTOR_VISION = "off"` disables figure descriptions; OCR still works.

## 4. Persistence and shutdown

The Colab disk is deleted with the runtime. The notebook therefore saves `data/` and `vectorstore/` to
`DRIVE_BACKUP_DIR`:

- **Saving:** about every 10 minutes, and when the manual save cell runs. Databases are copied consistently,
  and a new snapshot replaces the old one only after its checksums match on Drive. The snapshot before it
  is kept in `data.previous` and `vectorstore.previous`.
- **Restoring:** at startup, only when the runtime has no data yet. Keep `RESTORE_SNAPSHOT = "auto"` unless the
  notebook stops and asks for `"current"` or `"previous"`.

**Before disconnecting:**

1. Run the manual save cell and wait for `Saved state to Google Drive (verified)`.
2. Run `from google.colab import drive; drive.flush_and_unmount()` in a new cell to finish the upload.
3. Choose **Runtime → Disconnect and delete runtime**.

## 5. Troubleshooting

Logs are in `/kaggle/working/ai-tutor-logs/` (`backend.log`, `ollama.log`, `nginx.log`, `cloudflared.log`).
`curl -fsS http://127.0.0.1:7860/api/health` reports missing models.

| Problem | Action |
| --- | --- |
| The restore stops because of checksums | Read the message, then set `RESTORE_SNAPSHOT` as it suggests. |
| `BACKUP FAILED` | Do not disconnect. The last complete snapshot is still on Drive; fix the printed error and save again. |
| The permanent URL is not verified | Wait about a minute for Cloudflare, or use the temporary URL. Check the three `CLOUDFLARE_*` secrets. |
| 502 Bad Gateway | Check `backend.log`, then run again with `FORCE_RESTART = True`. |
| Health reports a missing model | Check `ollama.log` and `ollama-pull-*.log`, and compare `ollama list` with the configuration. |
| Slow answers | Check that `ollama ps` shows the GPU, and that a GPU runtime is selected. |
| Google sign-in returns to the wrong page | Set `GOOGLE_CALENDAR_REDIRECT_URI` and `AI_TUTOR_FRONTEND_URL` to the permanent URL. |
| `DATABASE_URL is not set` | Keep `AI_TUTOR_ALLOW_SQLITE` in the configuration cell. |
| `git pull --ff-only` fails | Save the data, then use a new runtime. |

## 6. Optional: durable mode

With an external Supabase project, data survives without Drive snapshots. The notebook does not use this
mode. To enable it, remove `AI_TUTOR_ALLOW_SQLITE` from `APP_ENV`, and add `DATABASE_URL`, `SUPABASE_URL` and
`SUPABASE_SERVICE_ROLE_KEY` to `SECRET_KEYS` and Colab Secrets.

- Use the connection pooler URL with `sslmode=require`, and percent-encode special characters in the password.
- The service-role key must stay on the server.
- Before loading models, the script runs `python -m backend.durable_setup` and stops if the database, pgvector
  or the private storage bucket is not ready. It never falls back to SQLite.
- If the database role cannot create pgvector, run
  `create extension if not exists vector with schema extensions;` once in the Supabase SQL editor.
- Existing SQLite data is not migrated.
- `python -m deployment.db_status --email <account>` prints the stored record counts, to compare before and
  after a restart.

## 7. Verification status

Live check on 31 December 2026: commit `54664f1`, Tesla T4, one session.

| Check | Result |
| --- | --- |
| Startup, permanent URL and five models offered | Passed |
| Existing snapshot restored from Google Drive, database integrity | Passed |
| Original files of all indexed documents present | Failed for 3 of 9 documents. All three belong to accounts other than the final evaluation account, whose five documents are complete. The files were already missing from the snapshot. |
| New data saved, runtime deleted, data restored | **Not verified on the final version** |

The automated tests cover saving and restoring with simulated Drive folders, including interrupted saves. They
do not replace the last check in a real Colab runtime.
