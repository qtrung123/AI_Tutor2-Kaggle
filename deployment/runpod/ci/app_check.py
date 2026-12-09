"""CI only: drive the running app through nginx (127.0.0.1:7860) from inside the container.

  app_check.py health                      /api/health is ok with this deployment's models
  app_check.py signup EMAIL PASSWORD       create an account
  app_check.py login  EMAIL PASSWORD       log in and read /api/auth/me
  app_check.py page                        the frontend HTML and /app-config.js are served
  app_check.py seed DATA_DIR EMAIL PASSWORD    build a Kaggle-like snapshot: database with one account + an upload
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, "/opt/ai-tutor/app/deployment")
sys.path.insert(0, "/opt/ai-tutor/app")
from request_path_check import request  # noqa: E402

BASE = f"http://127.0.0.1:{os.environ.get('PUBLIC_PORT', '7860')}"


def fail(message: str) -> int:
    print(f"FAIL: {message}")
    return 1


def main(argv: list[str]) -> int:
    command = argv[0]
    if command == "health":
        status, payload, _, _ = request(f"{BASE}/api/health")
        expected = (os.environ["OLLAMA_CHAT_MODEL"], os.environ["OLLAMA_EMBEDDING_MODEL"])
        if status != 200 or payload.get("status") != "ok" or (payload.get("chat_model"), payload.get("embedding_model")) != expected:
            return fail(f"health {status} {payload}")
    elif command == "page":
        status, payload, _, _ = request(f"{BASE}/")
        if status != 200 or "html" not in str(payload.get("raw", "")).lower():
            return fail(f"frontend {status} {str(payload)[:200]}")
        status, payload, _, _ = request(f"{BASE}/app-config.js")
        if status != 200 or 'API_BASE_URL":""' not in str(payload.get("raw", "")).replace(" ", ""):
            return fail(f"app-config.js must use same-origin API: {status} {payload}")
    elif command == "signup":
        email, password = argv[1:3]
        status, payload, cookie, _ = request(f"{BASE}/api/auth/signup", "POST",
                                             {"display_name": "CI", "email": email, "password": password})
        if status != 201 or not cookie:
            return fail(f"signup {status} {payload}")
    elif command == "login":
        email, password = argv[1:3]
        status, payload, cookie, _ = request(f"{BASE}/api/auth/login", "POST", {"email": email, "password": password})
        if status != 200 or not cookie:
            return fail(f"login {status} {payload}")
        status, payload, _, _ = request(f"{BASE}/api/auth/me", cookie=cookie)
        if status != 200 or payload.get("email") != email:
            return fail(f"me {status} {payload}")
    elif command == "seed":
        data_dir, email, password = Path(argv[1]), argv[2], argv[3]
        os.environ["AI_TUTOR_DATA_DIR"] = str(data_dir)
        os.environ["AI_TUTOR_DATABASE_PATH"] = str(data_dir / "conversations.db")
        os.environ["AI_TUTOR_ALLOW_SQLITE"] = "1"
        from backend.auth_store import create_user, initialize_auth_store
        initialize_auth_store()
        user = create_user("Migrated user", email, password)
        upload = data_dir / "users" / user["id"] / "kaggle-lecture.txt"
        upload.parent.mkdir(parents=True, exist_ok=True)
        upload.write_text("Uploaded on Kaggle before the migration.\n")
        (data_dir.parent / "vectorstore").mkdir(exist_ok=True)
        (data_dir.parent / "vectorstore" / ".embedding_model").write_text("bge-m3\n")
        print(f"seeded {email} ({user['id']})")
    else:
        return fail(f"unknown command {command}")
    print(f"ok: {' '.join(argv[:2])}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
