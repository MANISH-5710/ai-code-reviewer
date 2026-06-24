"""
Demo: run the AI reviewer against a sample diff with intentional issues.
No GitHub webhook or server needed — calls reviewer.py directly.
"""
import sys

# Windows consoles default to cp1252, which can't encode the emoji in the
# output; force UTF-8 so `python demo.py` runs without a manual workaround.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from reviewer import build_summary, review_diff

SAMPLE_DIFF = """\
diff --git a/auth.py b/auth.py
index 0000000..1111111 100644
--- a/auth.py
+++ b/auth.py
@@ -1,10 +1,30 @@
+import sqlite3
+import hashlib
+
+SECRET_KEY = "hardcoded_secret_abc123"
+DB_PASSWORD = "admin1234"
+
+def login(username, password):
+    conn = sqlite3.connect("users.db")
+    cursor = conn.cursor()
+    query = "SELECT * FROM users WHERE username='" + username + "' AND password='" + password + "'"
+    cursor.execute(query)
+    user = cursor.fetchone()
+    return user
+
+def get_user_data(user_id):
+    conn = sqlite3.connect("users.db")
+    cursor = conn.cursor()
+    cursor.execute("SELECT * FROM users WHERE id=" + str(user_id))
+    return cursor.fetchall()
+
+def hash_password(password):
+    return hashlib.md5(password.encode()).hexdigest()
+
+def reset_password(email):
+    new_password = "temp1234"
+    print(f"New password for {email}: {new_password}")
+    return new_password
"""

PR_TITLE = "Add user authentication module"
PR_DESCRIPTION = "Adds login, password hashing, and user lookup for the auth system."

if __name__ == "__main__":
    print("Sending diff to AI reviewer...\n")
    review = review_diff(SAMPLE_DIFF, PR_TITLE, PR_DESCRIPTION)

    print(build_summary(review))
    print("\n--- Inline Comments ---\n")
    for c in review.get("inline_comments", []):
        sev = {"critical": "🔴", "major": "🟡", "minor": "🔵"}.get(c["severity"], "")
        cat = c["category"].upper()
        print(f"{sev} [{cat}] {c['path']} line {c['line']}")
        print(f"   {c['comment']}\n")
