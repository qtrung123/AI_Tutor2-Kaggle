# Deploying AI Tutor on RunPod (GPU Pod + Network Volume)

This is the RunPod counterpart of [`KAGGLE_DEPLOYMENT.md`](KAGGLE_DEPLOYMENT.md). The Kaggle deployment is
unchanged and still works. Both deployments run the same `deployment/start_kaggle.sh`, the same models and
SQLite mode, so the Kaggle state can be moved to RunPod as it is.

```text
https://ai-tutor-gateway.<account>.workers.dev   (unchanged permanent URL; Worker proxies to ORIGIN_URL in Workers KV)
        |                                         or, for the thesis demo, https://tutor.<your-domain> (Named Tunnel)
        v
cloudflared in the Pod (outbound connection; no RunPod port is published)
        v
nginx 127.0.0.1:7860 --/api/*--> FastAPI 127.0.0.1:8000 (1 worker) --> Ollama 127.0.0.1:11434 (GPU)
                     `--/*-----> Node    127.0.0.1:3000
Network Volume /workspace/ai-tutor:  state/data (SQLite, PDFs, benchmark JSON)  state/vectorstore (Chroma)
                                     ollama/models  backups/  benchmarks/  logs/boot-<ts>/
```

## 1. Files

| File | Purpose |
| --- | --- |
| `deployment/runpod/Dockerfile` | Image: `ubuntu:noble-20261120.1`, Ollama `0.40.21`, cloudflared `2026.12.0`, Node `22.21.1` (each pinned by tag and digest), Python 3.12 venv with `constraints.txt`, nginx, tini |
| `deployment/runpod/env.sh` | Shared settings and the volume layout (sourced by every script) |
| `deployment/runpod/start.sh` | Container entrypoint: volume check, state check, tunnel, `start_kaggle.sh`, readiness record, backups, watchdog, graceful SIGTERM. `--services-only` restarts the services inside a running Pod |
| `deployment/runpod/setup.sh` | One-time setup on a new volume: layout, Kaggle state migration, model downloads |
| `deployment/runpod/stop.sh` | Graceful shutdown + final backup. Run it before pressing **Stop** |
| `deployment/runpod/backup.sh` / `restore.sh` | Consistent backups on the volume (optionally copied to a private Kaggle Dataset); restore from a backup or a Kaggle Dataset |
| `deployment/runpod/healthcheck.sh` | Health of every hop, loopback-only listeners, state integrity, backup age, disk, GPU |
| `deployment/runpod/nginx.conf.template` | Same routing, limits and timeouts as `nginx.kaggle.conf`, with RunPod paths |
| `deployment/cloudflare_gateway.py` | Quick or Named Cloudflare tunnel + Workers KV update + verification (environment variables, no Kaggle Secrets) |
| `deployment/runpod_state.py` | Backup / restore / verify implementation |
| `deployment/request_path_check.py` | Times `/api/health` at every hop and one real quiz generation through the public URL |
| `deployment/runpod/ci/build_image.sh` | The one image build used by CI and by publishing (records the commit) |
| `deployment/runpod/ci/smoke_test.sh` | Boots the built image without a GPU (fake Ollama) and checks it end to end |
| `deployment/runpod/ci/publish_image.sh` | Pushes a smoke-tested image to GHCR (`sha-<commit>` tag, no overwrite, privacy check) |
| `.github/workflows/runpod-image.yml` / `runpod-publish.yml` | PR CI (build + smoke test, no push) / manual, gated publish to GHCR |

`deployment/start_kaggle.sh` only gained two overridable defaults: `AI_TUTOR_NGINX_CONF` (default
`deployment/nginx.kaggle.conf`) and `AI_TUTOR_MANAGED_STATE_ROOT` (default `/kaggle/working`, the only place
the Chroma rebuild may move a vector store).

## 2. Recommended resources

| Resource | Recommendation | Why |
| --- | --- | --- |
| GPU | 24 GB VRAM (e.g. RTX 4090, RTX 3090, L4, RTX A5000, RTX 4500 Ada) | Qwen 2.5 7B Q4_K_M with 16k context ~5.6 GB, Summary's 32k window ~6.5 GB, bge-m3 ~1.2 GB, qwen2.5vl:3b ~3.2 GB during figure bursts, Gemma 3 12B ~8 GB if selected. 16 GB works without Gemma |
| System RAM | at least 32 GB | RapidOCR (4 threads), Chroma, model loading |
| vCPU | 8 or more | OCR and PDF rendering |
| Network Volume | 75 GB (50 GB without Gemma) | Models ~9 GB (17 GB with Gemma), state + PDFs, 14 backups |
| Container disk | 20 GB | Image layers and temporary files only; wiped on every stop |

Keep the same GPU type for every Chapter 5 run so timings stay comparable. Check prices in the RunPod console;
storage is billed while the Pod is stopped.

## 3. What you prepare manually (once)

### 3.0 Continuous integration (no GPU, nothing published)

`.github/workflows/runpod-image.yml` runs on pushes and pull requests that touch the app or the deployment,
and on demand (**Actions > RunPod image > Run workflow**). It uses no secrets and pushes no image:

1. `deployment-tests`: the RunPod and Kaggle deployment tests on Linux bash, with the image's package pins.
2. `image`: `docker build` on the runner, then `deployment/runpod/ci/smoke_test.sh`, which boots the real
   image with a fake Ollama (`deployment/runpod/ci/fake_ollama.py`, never part of the image) and checks: no
   credentials/databases/models in the image, refusal without a volume, first boot on an empty volume, no
   service reachable from another container and only loopback listeners, the documented Kaggle migration
   (with a fake Kaggle CLI), graceful SIGTERM + backup, a replacement container on the same volume keeping
   every account, and a restore round trip. Build log, `pip-freeze.txt` and logs are uploaded as an artifact.

It cannot check the GPU, real models, model quality, Cloudflare, or RunPod itself.

The image also contains RapidOCR's OCR models (downloaded during the build), so OCR needs no download in a
new Pod.

### 3.1 Image: private GitHub Container Registry (GHCR)

The image is published by `.github/workflows/runpod-publish.yml` to `ghcr.io/<owner>/ai-tutor-runpod`
(lowercase owner). No local Docker is needed. The app code is part of the image: a code change means a new
publish and a new digest in the template.

**What makes it reproducible and traceable**

- Base images pinned by tag **and** digest (the digests CI passed with); pip and every Python package
  (direct and transitive) pinned in `deployment/runpod/constraints.txt`; Ollama, cloudflared and Node come
  from those pinned images. Not pinned: Ubuntu's apt packages (the pinned base snapshot reduces drift, the
  published digest freezes the result).
- Tag `sha-<full 40-character commit>` on every publish (plus an optional `vX.Y.Z`); never `latest`;
  existing tags are never overwritten. The image also carries the label `org.opencontainers.image.revision`
  and `git_sha=` in `/opt/ai-tutor/versions.txt`. The template uses the **digest** (`@sha256:...`), which
  cannot change.

**Publishing (only after your approval; it needs the workflow on `main`)**

1. Merge the RunPod pull request (a manually started workflow only exists once its file is on the default
   branch; the workflow also refuses any branch except `main`).
2. Optional but recommended: **Settings > Environments > `ghcr-publish` > Required reviewers** = you
   (the environment is created by the first run otherwise, without protection).
3. **Actions > RunPod image publish (GHCR) > Run workflow** on `main`, `confirm` = `publish`, optional
   `version` = `v1.0.0`. It builds, runs the full smoke test, and only then pushes, with the workflow's own
   `GITHUB_TOKEN` (`packages: write` for that job only).
4. The run summary shows `ghcr.io/<owner>/ai-tutor-runpod@sha256:...`; the same line is in the
   `runpod-publish-<sha>` artifact (`publish/image-ref.txt`).

**Private visibility**

GitHub documents new GHCR packages as private by default, but its pages are not fully consistent for
packages published from a **public** repository (this repository is public). So `publish_image.sh` checks
for itself: it refuses to push into a package that can be pulled anonymously, and after the push it tries an
anonymous pull and fails the run if that succeeds. If that ever happens: **GitHub > profile > Packages >
ai-tutor-runpod > Package settings > Change visibility > Private** (the code is public anyway; the image
contains no secrets or user data, see section 9, so a public image would leak no credentials).
You can also check it yourself: `gh auth refresh -s read:packages`, then
`gh api /user/packages/container/ai-tutor-runpod --jq .visibility`.

**RunPod pulling the private image**

1. GitHub > **Settings > Developer settings > Personal access tokens > Tokens (classic) > Generate new
   token (classic)**: name `runpod-ghcr-pull`, scope **`read:packages` only**, with an expiry (e.g. 90 days).
   GHCR accepts classic tokens; this one can only read packages, not code or settings.
2. RunPod > **Settings > Container Registry Auth > Add**: name `ghcr`, username = your GitHub username,
   password = that token. RunPod stores it; it never enters the image or the template variables.
3. In the template (section 4): **Container Image** = the digest reference from the publish run, and
   **Container Registry Credentials** = `ghcr`.
4. When the token expires, generate a new one and update the RunPod entry; revoke it on GitHub as soon as
   it is no longer needed.

**Local build (optional, for debugging only)**

```bash
bash deployment/runpod/ci/build_image.sh ai-tutor-runpod:dev     # same build as CI, nothing is pushed
bash deployment/runpod/ci/smoke_test.sh ai-tutor-runpod:dev
```

### 3.2 RunPod Secrets (Settings > Secrets), referenced as `{{ RUNPOD_SECRET_<name> }}`

| Environment variable | Required | Notes |
| --- | --- | --- |
| `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_CALENDAR_REDIRECT_URI`, `AI_TUTOR_FRONTEND_URL` | for Google Calendar | Same values as the Kaggle Secrets while the Worker URL stays the public URL |
| `GOOGLE_CALENDAR_TOKEN_ENCRYPTION_KEY` | for Google Calendar | **Exactly the Kaggle value**, otherwise the stored calendar tokens cannot be decrypted |
| `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_KV_NAMESPACE_ID` | to keep the Worker URL | Token scope: Workers KV Storage edit only |
| `CLOUDFLARE_TUNNEL_TOKEN` | named mode only | From the Named Tunnel (section 6) |
| `KAGGLE_USERNAME`, `KAGGLE_KEY` | migration / off-pod copy | Needed by `setup.sh --from-kaggle-dataset` and `AI_TUTOR_OFFSITE_KAGGLE_DATASET` |

### 3.3 Template environment variables (not secret)

| Variable | Value |
| --- | --- |
| `AI_TUTOR_GATEWAY_URL` | `https://ai-tutor-gateway.<account>.workers.dev` (the existing Worker URL) |
| `AI_TUTOR_TUNNEL_MODE` | `quick` (default, same as Kaggle) or `named` |
| `AI_TUTOR_NAMED_TUNNEL_URL` | `https://tutor.<your-domain>` (named mode) |
| `AI_TUTOR_OFFSITE_KAGGLE_DATASET` | optional, e.g. `<kaggle-user>/ai-tutor-runpod-backup`. Use a **different** Dataset from the Kaggle notebook's `STATE_DATASET_SLUG`, otherwise a Kaggle run would restore RunPod data and overwrite it |
| `AI_TUTOR_ADMIN_EMAILS` | optional, as before |
| `PUBLIC_KEY` | optional, your SSH public key (key-only sshd on port 22) |

Never put secret values in the repository, the image, or a file on the volume.

## 4. RunPod dashboard steps

1. **Storage > Network Volume > New**: choose a data center that lists the 24 GB GPU you want with good
   availability; size 75 GB. A Network Volume is what lets a stopped Pod be replaced by any new Pod in that
   data center without data loss (a Pod Volume is tied to one machine).
2. **Templates > New Template** (Pod): image = the `ghcr.io/...@sha256:` reference from 3.1, Container
   Registry Credentials = `ghcr` (3.1); container disk 20 GB; volume mount path
   `/workspace`; leave **Container Start Command** empty (the image runs `start.sh`); **no HTTP ports**;
   TCP port 22 only if you set `PUBLIC_KEY`; environment variables from 3.2 and 3.3.
3. **Pods > Deploy**: select the Network Volume, the 24 GB GPU type, the template; On-Demand (not Spot, a
   Spot Pod can be interrupted during the demo).
4. First boot only. The first start downloads Qwen, bge-m3 and qwen2.5vl:3b onto the volume (several
   minutes) and starts an empty app. Then open a shell (SSH or the web terminal) and migrate the Kaggle state:
   ```bash
   bash /opt/ai-tutor/app/deployment/runpod/stop.sh --no-backup
   bash /opt/ai-tutor/app/deployment/runpod/setup.sh --from-kaggle-dataset <kaggle-user>/ai-tutor-state
   bash /opt/ai-tutor/app/deployment/runpod/start.sh --services-only
   bash /opt/ai-tutor/app/deployment/runpod/healthcheck.sh
   ```
   `setup.sh` refuses while the app runs, and only migrates into a volume without accounts (the placeholder
   `legacy-local@invalid.local` account the app creates on its first start does not count; use `--force` to
   replace real accounts, the replaced state is kept in `state/pre-restore-*`). It also downloads any model
   still missing. `start.sh --services-only` detaches the services from your terminal (`setsid`), so closing
   the SSH session afterwards does not stop the app.
   Take the last Kaggle snapshot first (Kaggle notebook: `SAVE_STATE_NOW = True`) and do not run Kaggle and
   RunPod at the same time afterwards, or the two copies of the data diverge.
   Check the migration with `cd /opt/ai-tutor/app && python -m deployment.db_status --email <your-account>`
   and compare the row counts with the Kaggle output.
5. Open the Worker URL, log in with an existing account, and check documents, chat, a quiz, summary,
   flashcards, planner and Google Calendar.

### Daily routine (about 1 hour)

1. **Start** the Pod (or Deploy a new Pod with the same template and Network Volume if the old machine has
   no free GPU; the data is on the volume either way).
2. Wait for `Permanent AI Tutor URL (verified)` in the Pod logs, or run `healthcheck.sh`.
3. Test. Results of the admin model benchmark stay in `state/data/`; startup and request-path measurements
   are in `/workspace/ai-tutor/benchmarks/`.
4. `bash /opt/ai-tutor/app/deployment/runpod/stop.sh`, then **Stop** the Pod (or Terminate it: with a Network
   Volume nothing is lost). `start.sh` also stops the services and takes a backup on SIGTERM, but how long
   RunPod waits after SIGTERM is not guaranteed, so the explicit `stop.sh` is the safe path.

## 5. Readiness target (under 5 minutes): how it is measured

Nothing is downloaded or installed on a normal boot: the binaries and Python packages are in the image, the
models and data on the volume. Every boot appends a row to
`/workspace/ai-tutor/benchmarks/startup_readiness.csv` with `script_to_local_ready_s` (app healthy behind
nginx) and `script_to_public_ready_s` (Worker or tunnel verified), plus the GPU, Pod id and whether models
were already on the volume. Time before the container starts (GPU allocation and the image pull on a host
that has not cached the image) is not visible inside the Pod: note the time you press Start/Deploy and add it.
**The 5-minute target has not been measured yet**; collect several boots on the chosen GPU and report the
distribution. The first boot on a new host pulls a multi-GB image and is expected to be slower.

## 6. Named Tunnel for the thesis demonstration

A Quick Tunnel has no uptime guarantee and a new URL on each start. A Named Tunnel has a fixed hostname:

1. Add a domain you own to Cloudflare.
2. Zero Trust > Networks > Tunnels > **Create a tunnel** (cloudflared) > copy the token into the RunPod Secret
   `CLOUDFLARE_TUNNEL_TOKEN`.
3. In the tunnel, add a **Public Hostname** `tutor.<your-domain>` with service `HTTP` → `127.0.0.1:7860`.
4. Template: `AI_TUTOR_TUNNEL_MODE=named`, `AI_TUTOR_NAMED_TUNNEL_URL=https://tutor.<your-domain>`.
   With the KV secrets present, the Worker's `ORIGIN_URL` is pointed at the named hostname, so the Worker URL
   keeps working too. To make the named hostname the primary URL, add its
   `/api/integrations/google-calendar/callback` to the Google OAuth client and update
   `GOOGLE_CALENDAR_REDIRECT_URI` / `AI_TUTOR_FRONTEND_URL`.
5. Optional: protect the hostname with Cloudflare Access (allowlisted emails), because sign-up in the app is
   open to anyone who has the URL.

## 7. Long requests (quiz generation) and the request path

`POST /api/quiz/generate` is synchronous and may take up to 570 s on the server (`QUIZ_TOTAL_DEADLINE_S`);
nginx allows 600 s. **Every Cloudflare-proxied path (Quick Tunnel, Named Tunnel, Worker, and RunPod's own
`*.proxy.runpod.net`) returns HTTP 524 when the origin sends no response within about 100 s.** This project
already hit that limit with Summary and moved Summary to background jobs (`backend/summary_jobs.py`); quiz
generation was not changed. On a 24 GB GPU most quizzes may finish well under 100 s, but this must be
measured:

```bash
cd /opt/ai-tutor/app
python deployment/request_path_check.py health
AI_TUTOR_TEST_EMAIL=<test-account> AI_TUTOR_TEST_PASSWORD=<password> \
  python deployment/request_path_check.py quiz --base-url "$AI_TUTOR_GATEWAY_URL" --document-id <id> --difficulty difficult
```

Each run is appended to `benchmarks/request_path.csv` (`cloudflare-timeout-524` names the cut). On a 524 the
backend keeps running and saves the quiz, which then appears in the Quiz library, but the user sees an error.
If 524s occur, the fix is an application change (a background job with polling, like Summary), which needs
your approval because it changes a feature.

## 8. Backups, restore, replacing a Pod

- Automatic: a backup after every successful boot, every `AI_TUTOR_BACKUP_INTERVAL_MINUTES` (60), and on
  `stop.sh`. The newest `AI_TUTOR_BACKUP_KEEP` (14) are kept in `/workspace/ai-tutor/backups`.
- Manual: `backup.sh --label before-demo`.
- Restore: `stop.sh`, then `restore.sh --list` and `restore.sh --latest` (or `--archive <file>`), then
  `start.sh --services-only`. The replaced state is kept in `state/pre-restore-<timestamp>/`.
- Backups on the same Network Volume do not protect against losing the volume itself. For an off-pod copy set
  `AI_TUTOR_OFFSITE_KAGGLE_DATASET`, or download an archive (`runpodctl send <file>` or `scp`).
- Replacing a Pod: everything persistent is on the Network Volume and every per-boot file (PIDs, rendered
  nginx config) is on the container disk, so a new Pod with the same template and volume starts from the same
  state. Never attach the same Network Volume to two running Pods: two backends on one SQLite file are not
  supported.

## 9. Security

- Only cloudflared reaches the internet (outbound). nginx, FastAPI, Node and Ollama listen on `127.0.0.1`;
  `env.sh` forces `OLLAMA_HOST=http://127.0.0.1:11434` even if a template sets `0.0.0.0`, and
  `healthcheck.sh` fails if anything on 11434/8000/3000/7860 listens beyond loopback. Do not add HTTP ports
  to the template.
- SQLite, Chroma and uploads are files on the volume, never served directly.
- `AI_TUTOR_AUTH_COOKIE_SECURE=true` (HTTPS only cookies).
- cloudflared receives none of the app's secrets; the Named Tunnel token is passed through its environment,
  not its command line. Logs never print secret values.
- Sign-up is open: anyone with the URL can create an account and use the GPU. Use Cloudflare Access for the
  demo or ask for an invite-only sign-up change.
- SSH is optional and key-only.
- The image contains no credentials, databases, uploads, vector stores or model files: `.dockerignore`
  admits only `backend/`, `frontend/`, `prompts/`, `deployment/`, `config.py` and `requirements.txt` and
  excludes `.env*`, `*.db`, `data/`, `vectorstore/`, keys and model weights inside them; the CI smoke test
  checks the built image for them. Models are downloaded onto the volume at first boot.
- Publishing uses only the workflow's short-lived `GITHUB_TOKEN` (`packages: write`, publish job only,
  passed to `docker login` on stdin and logged out at the end). RunPod pulls with a separate classic token
  limited to `read:packages`, stored in RunPod's Container Registry Auth. Workflow actions are pinned to
  commit SHAs; checkout does not keep the token in `.git`.

## 10. Troubleshooting

| Symptom | Check |
| --- | --- |
| Log says `/workspace is not a mounted volume` | The template or Pod has no volume at `/workspace` |
| `State verification failed` | A database fails `quick_check`: `restore.sh --latest` |
| Startup failed, container still running | `logs/latest/start_kaggle.log`, `ollama.log`, `backend.log`; fix, then `start.sh --services-only` |
| Worker URL not verified | `logs/latest/gateway.log`; the three `CLOUDFLARE_*` secrets; KV propagation takes up to 60 s |
| First boot slow | Models were not on the volume yet: run `setup.sh` once |
| Model runs on CPU | `ollama ps`, `nvidia-smi`; check that the Pod has a GPU and its CUDA driver supports Ollama 0.40.21 |
| 524 on quiz generation | Section 7 |
