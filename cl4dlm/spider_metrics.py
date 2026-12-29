"""Parser-independent single-database execution accuracy for Spider."""

import importlib
import random
import re
import sqlite3
import sys
import time
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import sqlparse
from sqlparse.tokens import Keyword

VERSION = "spider-ex-db-v1"
QUERY_TIMEOUT = 5.0
MAX_RESULT_ROWS = 100000
COMPARATOR_SEED = 42
SQL_FUNCTIONS = {
    "count",
    "sum",
    "avg",
    "min",
    "max",
    "total",
    "group_concat",
    "abs",
    "round",
    "lower",
    "upper",
    "length",
    "substr",
    "substring",
    "instr",
    "trim",
    "ltrim",
    "rtrim",
    "replace",
    "coalesce",
    "ifnull",
    "nullif",
    "like",
    "glob",
    "typeof",
    "date",
    "time",
    "datetime",
    "strftime",
    "julianday",
    "unixepoch",
    "unicode",
    "sign",
    "floor",
    "ceil",
    "ceiling",
    "iif",
}
QUERY_ERRORS = (sqlite3.Error, sqlite3.Warning, ValueError, TimeoutError)


def database_path(db_root, db_id):
    if not isinstance(db_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", db_id):
        raise ValueError(f"Invalid database ID: {db_id}")
    base = (Path(db_root) / "database").resolve()
    path = (base / db_id / f"{db_id}.sqlite").resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise FileNotFoundError(f"Missing Spider database: {path}")
    return path


def extract_sql(text):
    text = text.strip()
    fenced = re.fullmatch(r"```(?:sql)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    return text


def order_matters(sql):
    # ORDER BY in the gold query indicates that
    # row ordering must be respected.
    #
    # Tokenization prevents matching ORDER BY
    # inside quoted values.
    return any(
        token.ttype in Keyword and " ".join(token.value.upper().split()) == "ORDER BY"
        for statement in sqlparse.parse(sql)
        for token in statement.flatten()
    )


def safe_query(database, sql):
    if not re.match(r"^\s*(select|with)\b", sql, re.IGNORECASE):
        raise ValueError("Expected SELECT query")
    uri = Path(database).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=1.0)) as conn:
        conn.execute("PRAGMA query_only=ON")
        allowed = {
            sqlite3.SQLITE_SELECT,
            sqlite3.SQLITE_READ,
            getattr(sqlite3, "SQLITE_RECURSIVE", 33),
        }

        def authorize(action, a, b, db, origin):
            if action in allowed:
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_FUNCTION:
                function = (b or "").lower()
                if function in SQL_FUNCTIONS:
                    return sqlite3.SQLITE_OK
                # SQLite can authorize a column's DEFAULT expression on a plain
                # read in voter_1 and twitter_1. Keep direct clock calls blocked.
                if function == "current_timestamp" and "current_timestamp" not in sql.lower():
                    return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        conn.set_authorizer(authorize)
        deadline = time.monotonic() + QUERY_TIMEOUT
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
        cursor = conn.execute(sql)
        if cursor.description is None:
            raise ValueError("No query result")
        result = []
        while True:
            rows = cursor.fetchmany(1000)
            if not rows:
                break
            result.extend(rows)
            if len(result) > MAX_RESULT_ROWS:
                raise ValueError("Result-size limit exceeded")
            if time.monotonic() > deadline:
                raise TimeoutError("SQL execution timed out")
        return result


def load_comparator(testsuite_root):
    root = Path(testsuite_root).resolve()
    expected = (root / "exec_eval.py").resolve()
    if not expected.is_file():
        raise FileNotFoundError(expected)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    module = importlib.import_module("exec_eval")
    actual = Path(module.__file__).resolve()
    if actual != expected:
        raise RuntimeError(f"Wrong comparator imported: {actual}")
    if not callable(getattr(module, "result_eq", None)):
        raise RuntimeError("Missing upstream result_eq")
    return module.result_eq


class SpiderExecutionScorer:
    def __init__(self, db_root, testsuite_root):
        self.db_root = Path(db_root).resolve()
        self.testsuite_root = Path(testsuite_root).resolve()
        self.result_eq = load_comparator(self.testsuite_root)

    @lru_cache(maxsize=256)
    def gold_result(self, db_id, gold_sql):
        db = database_path(self.db_root, db_id)
        try:
            rows = safe_query(db, gold_sql)
        except QUERY_ERRORS as exc:
            # Gold-query failures indicate a
            # reference or evaluator problem.
            #
            # Never silently interpret them as
            # ordinary model errors.
            raise RuntimeError(
                f"Gold SQL execution failed for database {db_id}: {gold_sql}"
            ) from exc
        return tuple(rows)

    def equivalent(self, gold_result, predicted_result, ordered):
        # Preserve the caller's random state so
        # SQL scoring cannot affect training or
        # corrective-sampling randomness.
        state = random.getstate()
        try:
            random.seed(COMPARATOR_SEED)
            return bool(
                self.result_eq(list(gold_result), list(predicted_result), order_matters=ordered)
            )
        finally:
            random.setstate(state)

    def compare(self, row, prediction):
        db_id = row["db_id"]
        references = row["references"]
        if len(references) != 1 or not isinstance(references[0], str) or not references[0].strip():
            raise ValueError("Expected exactly one gold SQL query")
        gold_sql = references[0]
        predicted_sql = extract_sql(prediction)
        db = database_path(self.db_root, db_id)
        gold = self.gold_result(db_id, gold_sql)
        ordered = order_matters(gold_sql)
        outcome = {
            "id": row["id"],
            "db_id": db_id,
            "gold_sql": gold_sql,
            "prediction": prediction,
            "predicted_sql": predicted_sql,
            "ex_db": False,
            "status": "ok",
            "order_matters": ordered,
            "gold_rows": len(gold),
            "predicted_rows": None,
        }
        try:
            predicted = safe_query(db, predicted_sql)
        except QUERY_ERRORS as exc:
            outcome["status"] = "prediction_error:" + type(exc).__name__
            return outcome
        # Comparator exceptions are not ordinary
        # model errors. Let them fail the operation
        # so evaluator bugs cannot silently alter
        # the reported metric.
        correct = self.equivalent(gold, predicted, ordered)
        outcome.update({"ex_db": correct, "predicted_rows": len(predicted)})
        return outcome

    def score(self, row, prediction):
        """Return binary EX-DB correctness."""
        return int(self.compare(row, prediction)["ex_db"])

    def corrective(self, row, native_prediction, hybrid_prediction, has_eligible_state):
        """Shared correctness rule for future CoSi mining."""
        native = self.score(row, native_prediction)
        hybrid = self.score(row, hybrid_prediction)
        accepted = bool(has_eligible_state and hybrid > native)
        return {"native_score": native, "hybrid_score": hybrid, "accepted": accepted}
