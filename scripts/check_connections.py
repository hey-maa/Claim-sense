"""Smoke-test external services. Prints status only, never secrets.

Usage: uv run python scripts/check_connections.py
"""

import os

from dotenv import load_dotenv

load_dotenv()


def check_db() -> None:
    import psycopg

    try:
        with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=15) as conn:
            version = conn.execute("show server_version").fetchone()[0]
        print(f"[ok]   Neon Postgres reachable (server {version})")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] Neon Postgres: {type(e).__name__}: {str(e)[:200]}")


def check_gemini() -> None:
    from google import genai

    try:
        client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
        names = [
            m.name.removeprefix("models/")
            for m in client.models.list()
            if "generateContent" in (m.supported_actions or [])
        ]
        flash = [n for n in names if "flash" in n]
        print(f"[ok]   Gemini key works; {len(names)} text models available")
        print("       flash models:", ", ".join(sorted(flash)[:15]))
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] Gemini: {type(e).__name__}: {str(e)[:200]}")


if __name__ == "__main__":
    check_db()
    check_gemini()
