"""Password hashing and opaque, expiring bearer sessions using the standard library."""

import hashlib
import hmac
import secrets
import time

ROUNDS = 600_000
SESSION_SECONDS = 24 * 60 * 60


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, ROUNDS)
    return f"pbkdf2_sha256${ROUNDS}${salt.hex()}${digest.hex()}"


# A nonexistent account still takes a password-hash verification operation.
DUMMY_HASH = f"pbkdf2_sha256${ROUNDS}${'00' * 16}${'00' * 32}"


def verify_password(password: str, stored: str) -> bool:
    algo, rounds, salt, expected = stored.split("$")
    if algo != "pbkdf2_sha256" or int(rounds) != ROUNDS:
        return False
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(rounds))
    return hmac.compare_digest(digest, bytes.fromhex(expected))


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def issue_session(conn, researcher_id: int) -> dict:
    now = int(time.time())
    token = secrets.token_urlsafe(32)
    conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
    conn.execute("INSERT INTO sessions VALUES (?, ?, ?)",
                 (token_hash(token), researcher_id, now + SESSION_SECONDS))
    return {"access_token": token, "token_type": "bearer", "expires_in": SESSION_SECONDS}
