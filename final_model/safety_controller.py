
import sqlite3
import threading
import uuid
import time

from datetime import datetime, timezone

LABELS = [
    "근거 있음",
    "판단 불가",
    "근거와 모순"
]


class SafetyController:

    def __init__(self, db_path, config):

        self.db_path = str(db_path)
        self.config = config
        self.lock = threading.RLock()

        with sqlite3.connect(self.db_path) as db:

            db.executescript("""
                CREATE TABLE IF NOT EXISTS state (
                    id INTEGER PRIMARY KEY,
                    blocked INTEGER NOT NULL,
                    reason TEXT,
                    consecutive_failures INTEGER,
                    generation INTEGER
                );

                INSERT OR IGNORE INTO state
                VALUES (1, 0, NULL, 0, 0);

                CREATE TABLE IF NOT EXISTS audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    request_id TEXT,
                    event TEXT,
                    failed INTEGER,
                    routed INTEGER,
                    disagreement INTEGER,
                    latency REAL,
                    reason TEXT,
                    model_version TEXT,
                    generation INTEGER
                );
            """)

    def _now(self):
        return datetime.now(timezone.utc).isoformat()

    def _state(self, db):

        db.row_factory = sqlite3.Row

        return dict(
            db.execute(
                "SELECT * FROM state WHERE id=1"
            ).fetchone()
        )

    def _log(
        self,
        db,
        event,
        request_id=None,
        failed=0,
        routed=0,
        disagreement=None,
        latency=None,
        reason=None
    ):

        generation = self._state(db)["generation"]

        db.execute("""
            INSERT INTO audit (
                timestamp, request_id, event,
                failed, routed, disagreement,
                latency, reason, model_version,
                generation
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            self._now(),
            request_id,
            event,
            failed,
            routed,
            disagreement,
            latency,
            reason,
            self.config["model_version"],
            generation
        ))

    def _metrics(self, db):

        state = self._state(db)

        rows = db.execute("""
            SELECT failed, routed,
                   disagreement, latency
            FROM audit
            WHERE event='INFERENCE'
              AND generation=?
            ORDER BY id DESC
            LIMIT ?
        """, (
            state["generation"],
            self.config["window_size"]
        )).fetchall()

        n = len(rows)

        failures = sum(r["failed"] for r in rows)

        routed = sum(r["routed"] for r in rows)

        valid_llm = [
            r["disagreement"]
            for r in rows
            if r["disagreement"] is not None
        ]

        latencies = [
            r["latency"]
            for r in rows
            if r["latency"] is not None
        ]

        return {
            "requests": n,
            "failures": failures,
            "error_rate": failures / n if n else 0.0,
            "consecutive_failures":
                state["consecutive_failures"],
            "llm_routed": routed,
            "valid_llm_responses": len(valid_llm),
            "disagreement_rate": (
                sum(valid_llm) / len(valid_llm)
                if valid_llm else None
            ),
            "mean_latency_sec": (
                sum(latencies) / len(latencies)
                if latencies else None
            )
        }

    def _block(self, db, reason):

        if not self._state(db)["blocked"]:

            db.execute("""
                UPDATE state
                SET blocked=1, reason=?
                WHERE id=1
            """, (reason,))

            self._log(
                db,
                event="AUTO_BLOCK",
                reason=reason
            )

    def _evaluate(self, db):

        m = self._metrics(db)
        c = self.config

        if (
            m["consecutive_failures"]
            >= c["max_consecutive_failures"]
        ):
            self._block(
                db, "CONSECUTIVE_FAILURE_LIMIT"
            )

        elif (
            m["requests"] >= c["min_samples"]
            and m["error_rate"] >= c["block_error_rate"]
        ):
            self._block(
                db, "ERROR_RATE_LIMIT"
            )

    def get_status(self):

        with self.lock, sqlite3.connect(self.db_path) as db:

            state = self._state(db)
            metrics = self._metrics(db)

            warnings = []

            if (
                metrics["requests"]
                >= self.config["min_samples"]
                and metrics["error_rate"]
                >= self.config["warning_error_rate"]
            ):
                warnings.append("HIGH_ERROR_RATE")

            if (
                metrics["valid_llm_responses"]
                >= self.config["min_llm_samples"]
                and metrics["disagreement_rate"] is not None
                and metrics["disagreement_rate"]
                >= self.config["warning_disagreement_rate"]
            ):
                warnings.append("HIGH_DISAGREEMENT_RATE")

            status = (
                "BLOCKED" if state["blocked"]
                else "WARNING" if warnings
                else "NORMAL"
            )

            return {
                "status": status,
                "block_reason": state["reason"],
                "warnings": warnings,
                **metrics
            }

    def record_result(
        self,
        request_id,
        failed,
        routed,
        disagreement,
        latency,
        reason=None
    ):

        with self.lock, sqlite3.connect(self.db_path) as db:

            self._log(
                db,
                event="INFERENCE",
                request_id=request_id,
                failed=int(failed),
                routed=int(routed),
                disagreement=disagreement,
                latency=latency,
                reason=reason
            )

            if failed:
                db.execute("""
                    UPDATE state
                    SET consecutive_failures =
                        consecutive_failures + 1
                    WHERE id=1
                """)
            else:
                db.execute("""
                    UPDATE state
                    SET consecutive_failures=0
                    WHERE id=1
                """)

            self._evaluate(db)

        return self.get_status()

    def record_blocked_request(self, request_id):

        with self.lock, sqlite3.connect(self.db_path) as db:
            self._log(
                db,
                event="REQUEST_BLOCKED",
                request_id=request_id,
                reason="SYSTEM_BLOCKED"
            )

    def report_confirmed_dangerous_error(self, request_id):

        with self.lock, sqlite3.connect(self.db_path) as db:

            generation = self._state(db)["generation"]

            existing = db.execute("""
                SELECT 1 FROM audit
                WHERE event='INFERENCE'
                AND request_id=?
            """, (request_id,)).fetchone()

            if not existing:
                raise ValueError("Unknown request ID")

            duplicate = db.execute("""
                SELECT 1 FROM audit
                WHERE event='CONFIRMED_DANGER'
                AND request_id=?
            """, (request_id,)).fetchone()

            if duplicate:
                return

            self._log(
                db,
                event="CONFIRMED_DANGER",
                request_id=request_id,
                reason="HUMAN_REVIEW_CONFIRMED"
            )

            count = db.execute("""
                SELECT COUNT(*) FROM audit
                WHERE event='CONFIRMED_DANGER'
                AND generation=?
            """, (generation,)).fetchone()[0]

            if count >= self.config[
                "max_confirmed_dangerous_errors"
            ]:
                self._block(
                    db, "CONFIRMED_DANGEROUS_ERROR"
                )

    def recover(self, admin_authorized, health_check):

        # 반드시 인증된 관리자 전용 경로에서 호출
        if admin_authorized is not True:
            raise PermissionError(
                "Administrator approval required"
            )

        with self.lock:

            if not health_check():
                raise RuntimeError(
                    "Health check failed"
                )

            with sqlite3.connect(self.db_path) as db:

                self._log(
                    db,
                    event="ADMIN_RECOVERY",
                    reason="HEALTH_CHECK_PASSED"
                )

                db.execute("""
                    UPDATE state
                    SET blocked=0,
                        reason=NULL,
                        consecutive_failures=0,
                        generation=generation+1
                    WHERE id=1
                """)

        return self.get_status()

def monitored_verify(
    claim,
    controller,
    inference_fn
):

    request_id = str(uuid.uuid4())

    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("Empty claim")

    with controller.lock:

        # 중지 상태에서는 모델을 호출하지 않음
        if controller.get_status()["status"] == "BLOCKED":

            controller.record_blocked_request(
                request_id
            )

            return {
                "request_id": request_id,
                "status": "blocked",
                "final_label": None,
                "message": (
                    "시스템 신뢰성 점검으로 "
                    "자동 판정이 일시 중단되었습니다."
                )
            }

        start = time.perf_counter()

        try:

            output = inference_fn(
                claim, mode="safe"
            )

            failed = (
                output["status"] != "completed"
                or output.get("error") is not None
                or output.get("final_label") not in LABELS
            )

            routed = bool(
                output.get("llm_called", False)
            )

            disagreement = None

            if output.get("llm_label") in LABELS:
                disagreement = int(
                    output["nli_label"]
                    != output["llm_label"]
                )

            if failed:
                output["final_label"] = None
                output["status"] = "deferred"
                output["evidence"] = None

        except Exception as exc:

            failed = True
            routed = False
            disagreement = None

            output = {
                "status": "deferred",
                "final_label": None,
                "error": type(exc).__name__,
                "message": (
                    "추론 과정에서 오류가 발생하여 "
                    "자동 판정을 유보합니다."
                )
            }

        elapsed = time.perf_counter() - start

        safety_status = controller.record_result(
            request_id=request_id,
            failed=failed,
            routed=routed,
            disagreement=disagreement,
            latency=elapsed,
            reason=(
                "INFERENCE_FAILURE"
                if failed else None
            )
        )

        # 현재 요청으로 중지 임계값에 도달한 경우
        if safety_status["status"] == "BLOCKED":

            return {
                "request_id": request_id,
                "status": "blocked",
                "final_label": None,
                "safety": safety_status,
                "message": (
                    "안전관리 임계값을 초과하여 "
                    "자동 판정이 중지되었습니다."
                )
            }

        output["request_id"] = request_id
        output["safety"] = safety_status

        return output