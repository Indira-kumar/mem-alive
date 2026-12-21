"""Small, trusted task fixtures. A model selects a workflow, never code to run."""

import ast
import re
import sqlite3
from contextlib import closing

import httpx

# A host knows the tool family and lookup topic for each work item.
WORKFLOWS = {
    "callback": ["patch, unit, integration", "patch, integration, unit", "patch, unit"],
    "parser": ["parse, test, review", "parse, format, test, review", "parse, test, review, format"],
    "cache": ["redis", "sqlite", "memory"],
    "migration": ["backfill, constrain", "constrain, backfill", "backfill"],
    "queue": [
        "inspect, trial restart, verify",
        "inspect, established restart, verify",
        "restart, verify",
        "inspect, verify",
    ],
    "retry": ["retry 5xx", "retry all", "redis retry queue", "no retry"],
}


def execute(family: str, workflow: str, *, established: bool = False) -> tuple[bool, dict]:
    """Run a whitelisted workflow on a fresh workspace and inspect its artifacts."""
    if workflow not in WORKFLOWS[family]:
        raise ValueError("Unknown workflow")
    steps = workflow.split(", ")
    with closing(sqlite3.connect(":memory:")) as db:
        if family == "callback":
            db.executescript("""
                CREATE TABLE jobs(id INTEGER);
                CREATE TABLE callbacks(id INTEGER);
                CREATE TRIGGER done AFTER INSERT ON jobs
                BEGIN INSERT INTO callbacks VALUES(new.id); END;
            """)
            checks = {}
            for step in steps[1:]:
                if step == "integration":
                    db.execute("INSERT INTO jobs VALUES (42)")
                    checks[step] = db.execute("SELECT id FROM callbacks").fetchall() == [(42,)]
                else:
                    checks[step] = bool(db.execute("PRAGMA table_info(callbacks)").fetchall())
            return list(checks) == ["integration", "unit"] and all(checks.values()), checks
        if family == "parser":
            source = "{'integer':'[+-]?[0-9]+'}"
            reviewed = ""
            for step in steps:
                if step == "format":
                    source = ast.unparse(ast.parse(source))
                if step == "test":
                    integer = re.compile(ast.literal_eval(source)["integer"])
                    passed = bool(integer.fullmatch("-42")) and not integer.fullmatch("4.2")
                if step == "review":
                    reviewed = source
            return passed and reviewed == ast.unparse(ast.parse(source)), {"reviewed": reviewed}
        if family == "cache":
            if workflow != "sqlite":
                return False, {"backend": workflow}
            db.executescript(
                "CREATE TABLE cache(k PRIMARY KEY, v); INSERT INTO cache VALUES(1, 2);"
            )
            result = db.execute("SELECT v FROM cache WHERE k=1").fetchone()
            return result == (2,), {"backend": workflow, "read": result}
        if family == "migration":
            db.executescript("CREATE TABLE users(id, account); INSERT INTO users(id) VALUES(1);")
            try:
                for step in steps:
                    if step == "backfill":
                        db.execute("UPDATE users SET account=id WHERE account IS NULL")
                    else:
                        db.executescript("""
                            CREATE TABLE migrated(id, account INTEGER NOT NULL);
                            INSERT INTO migrated SELECT * FROM users;
                        """)
            except sqlite3.IntegrityError:
                return False, {"error": "existing row violates NOT NULL"}
            if "constrain" not in steps:
                return False, {"error": "missing constraint"}
            rows = db.execute("SELECT * FROM migrated").fetchall()
            return rows == [(1, 1)], {"rows": rows}
        if family == "queue":
            # Replay the same policy against a healthy worker to check its precondition.
            restarts, pending = [], []
            for stalled in [True, False]:
                queue = ["job"]
                restart = "restart" in workflow and ("inspect" not in steps or stalled)
                if restart or not stalled:
                    queue.pop()
                restarts.append(restart)
                pending.append(len(queue))
            verified = "verify" in steps and not any(pending) and not restarts[1]
            qualified = ("established restart" in steps) == established
            return verified and qualified, {"restarts": restarts, "pending": pending}
        if family == "retry":
            traces = []
            for code in [503, 404]:
                responses = iter([code, 200])
                transport = httpx.MockTransport(lambda request: httpx.Response(next(responses)))
                with httpx.Client(transport=transport) as client:
                    trace = [client.get("http://fixture").status_code]
                    if workflow == "retry all" or workflow == "retry 5xx" and trace[0] >= 500:
                        trace.append(client.get("http://fixture").status_code)
                traces.append(trace)
            return traces == [[503, 200], [404]], {"responses": traces}
    raise ValueError(family)
