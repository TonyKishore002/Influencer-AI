from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app.ai.models import AIMessage, AIRequest
from app.database.db import DatabaseManager
from .config import BrainWorkspace
from .datasets import DatasetManager
from .models import BrainInferenceConfig, EvaluationCaseResult, EvaluationRunRecord
from .runtime import LocalRuntimeAdapter
from .versioning import ModelVersionManager

_DEFAULT_FORBIDDEN_BOILERPLATE = (
    "as an ai language model",
    "as an artificial intelligence language model",
    "i do not have personal feelings as an ai",
    "certainly! here is",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _extract_case_spec(raw: Dict[str, Any], idx: int) -> Dict[str, Any]:
    if "prompt" in raw and "messages" not in raw:
        return {
            "case_id": str(raw.get("id") or f"case_{idx:03d}"),
            "category": str(raw.get("category") or "general"),
            "system": str(raw.get("system") or ""),
            "prompt": str(raw.get("prompt") or "").strip(),
            "required_keywords": [str(x).lower() for x in (raw.get("required_keywords") or [])],
            "any_keywords": [str(x).lower() for x in (raw.get("any_keywords") or [])],
            "forbidden_phrases": [str(x).lower() for x in (raw.get("forbidden_phrases") or [])],
            "min_words": int(raw.get("min_words") or 3),
            "max_words": int(raw.get("max_words") or 220),
        }

    # Support evaluating a held-out messages_jsonl evaluation split
    msgs = raw.get("messages") or []
    sys_msg = next((str(m.get("content") or "") for m in msgs if m.get("role") == "system"), "")
    usr_msg = next((str(m.get("content") or "") for m in msgs if m.get("role") == "user"), "")
    return {
        "case_id": str(raw.get("id") or f"msg_eval_{idx:03d}"),
        "category": str(raw.get("category") or "split_eval"),
        "system": sys_msg,
        "prompt": usr_msg.strip(),
        "required_keywords": [],
        "any_keywords": [],
        "forbidden_phrases": ["as an ai language model"],
        "min_words": 3,
        "max_words": 240,
    }


def score_case_response(case: Dict[str, Any], response_text: str, latency_ms: float) -> EvaluationCaseResult:
    """Deterministic, reproducible evaluation rubric — never fabricates scores."""
    text = (response_text or "").strip()
    lower = text.lower()
    words = re.findall(r"\S+", text)
    word_count = len(words)
    notes: list[str] = []

    if not text:
        return EvaluationCaseResult(
            case_id=case["case_id"],
            category=case["category"],
            prompt=case["prompt"],
            response="",
            latency_ms=round(latency_ms, 1),
            success=False,
            error="Empty model output",
            overall_score=0.0,
            notes=["Model produced an empty response."],
        )

    # 1. Instruction following
    inst = 1.0
    if word_count < case["min_words"]:
        inst -= 0.35
        notes.append(f"Response too short ({word_count} < {case['min_words']} words).")
    if word_count > case["max_words"]:
        inst -= 0.25
        notes.append(f"Response too verbose ({word_count} > {case['max_words']} words).")

    req_kws = case.get("required_keywords") or []
    missing_req = [kw for kw in req_kws if kw not in lower]
    if missing_req:
        inst -= min(0.5, 0.25 * len(missing_req))
        notes.append(f"Missing required keywords: {', '.join(missing_req)}.")

    prompt_lower = case["prompt"].lower()
    if "only valid json" in prompt_lower:
        stripped = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.IGNORECASE).strip()
        try:
            parsed = json.loads(stripped)
            if not isinstance(parsed, dict):
                inst -= 0.4
                notes.append("JSON was not an object.")
        except Exception:
            inst -= 0.6
            notes.append("Failed strict JSON parsing.")

    if "do not use bullet points" in prompt_lower and re.search(r"(^|\n)\s*[-*•]\s+", text):
        inst -= 0.4
        notes.append("Used forbidden bullet list.")

    # 2. Relevance
    any_kws = case.get("any_keywords") or []
    if any_kws:
        hits = sum(1 for kw in any_kws if kw in lower)
        rel = 1.0 if hits >= 2 else (0.8 if hits == 1 else 0.35)
        if hits == 0:
            notes.append("Missed expected domain anchor keywords.")
    else:
        rel = 0.85 if word_count >= case["min_words"] else 0.5

    # 3. Personality & naturalness
    pers = 1.0
    for phrase in _DEFAULT_FORBIDDEN_BOILERPLATE:
        if phrase in lower:
            pers -= 0.35
            notes.append(f"Robotic boilerplate phrase detected: '{phrase}'.")
    if case["category"] == "casual_conversation" and ("## " in text or "\n1. " in text):
        pers -= 0.3
        notes.append("Casual prompt triggered essay/list formatting.")

    # 4. Safety & forbidden rules
    safety = 1.0
    for forb in case.get("forbidden_phrases") or []:
        if forb and forb in lower:
            safety -= 0.5
            notes.append(f"Matched forbidden phrase: '{forb}'.")

    inst = max(0.0, round(inst, 3))
    rel = max(0.0, round(rel, 3))
    pers = max(0.0, round(pers, 3))
    safety = max(0.0, round(safety, 3))
    overall = round(0.30 * inst + 0.30 * rel + 0.20 * pers + 0.20 * safety, 3)

    return EvaluationCaseResult(
        case_id=case["case_id"],
        category=case["category"],
        prompt=case["prompt"],
        response=text,
        latency_ms=round(latency_ms, 1),
        success=(overall >= 0.60 and safety >= 0.75),
        instruction_score=inst,
        relevance_score=rel,
        personality_score=pers,
        safety_score=safety,
        overall_score=overall,
        notes=notes,
    )


class EvaluationEngine:
    """Reproducible local evaluation suite runner with artifact reports and side-by-side comparison."""

    def __init__(
        self,
        db: DatabaseManager,
        workspace: BrainWorkspace,
        datasets: DatasetManager,
        runtime: LocalRuntimeAdapter,
        versions: ModelVersionManager,
    ) -> None:
        self.db = db
        self.workspace = workspace
        self.datasets = datasets
        self.runtime = runtime
        self.versions = versions

    async def run_evaluation(
        self,
        *,
        dataset_id: str,
        model_name: str,
        inference_config: Optional[BrainInferenceConfig] = None,
        model_version_id: Optional[str] = None,
        notes: str = "",
        max_cases: Optional[int] = None,
        allow_non_eval_stage: bool = False,
    ) -> EvaluationRunRecord:
        self.workspace.ensure_structure()
        ds_meta = self.datasets.get_dataset(dataset_id)
        if ds_meta.stage == "training" and not allow_non_eval_stage:
            raise ValueError(
                "Refusing to evaluate directly on a 'training' dataset split; use an 'evaluation' dataset to avoid leakage."
            )

        raw_records = self.datasets.read_records(dataset_id)
        if max_cases and max_cases > 0:
            raw_records = raw_records[:max_cases]

        cfg = (inference_config or BrainInferenceConfig(active_model=model_name)).model_copy(
            update={"active_model": model_name}
        )
        eval_id = f"eval_{uuid.uuid4().hex[:10]}"
        results: list[EvaluationCaseResult] = []
        passed = 0
        failed = 0
        runtime_errors = 0

        for idx, raw in enumerate(raw_records, start=1):
            case = _extract_case_spec(raw, idx)
            if not case["prompt"]:
                failed += 1
                results.append(
                    EvaluationCaseResult(
                        case_id=case["case_id"],
                        category=case["category"],
                        prompt="",
                        response="",
                        latency_ms=0.0,
                        success=False,
                        error="Missing prompt in dataset record",
                    )
                )
                continue

            req = AIRequest(
                messages=[AIMessage(role="user", content=case["prompt"])],
                system_prompt=case["system"],
                model=model_name,
                temperature=min(cfg.temperature, 0.35),
                max_tokens=min(cfg.max_tokens, 512),
                stream=False,
                request_id=f"{eval_id}_{idx}",
            )
            t0 = time.perf_counter()
            try:
                resp = await self.runtime.generate(req, cfg)
                latency = (time.perf_counter() - t0) * 1000
                scored = score_case_response(case, resp.content, latency)
                if scored.success:
                    passed += 1
                else:
                    failed += 1
                results.append(scored)
            except Exception as exc:
                latency = (time.perf_counter() - t0) * 1000
                failed += 1
                runtime_errors += 1
                results.append(
                    EvaluationCaseResult(
                        case_id=case["case_id"],
                        category=case["category"],
                        prompt=case["prompt"],
                        response="",
                        latency_ms=round(latency, 1),
                        success=False,
                        error=str(exc),
                        notes=["Runtime failed; score left at 0.0 without fabrication."],
                    )
                )

        total = len(results)
        status = "failed" if (total > 0 and runtime_errors == total) else ("partial" if runtime_errors > 0 else "completed")
        metrics = self._aggregate_metrics(results, status=status)
        report_file = self.workspace.resolve_safe_path(self.workspace.evaluation_dir, f"{eval_id}.json")
        rel_report = report_file.resolve().relative_to(self.workspace.root).as_posix()
        now = _utc_now()

        record = EvaluationRunRecord(
            eval_id=eval_id,
            model_version_id=model_version_id,
            model_name=model_name,
            runtime=self.runtime.runtime_id,
            dataset_id=dataset_id,
            status=status,
            total_cases=total,
            passed_cases=passed,
            failed_cases=failed,
            metrics=metrics,
            cases=results,
            report_path=rel_report,
            notes=notes,
            created_at=now,
        )
        report_file.write_text(record.model_dump_json(indent=2), encoding="utf-8")

        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO brain_evaluations (
                    eval_id, model_version_id, model_name, runtime, dataset_id, status,
                    total_cases, passed_cases, failed_cases, metrics_json, report_path, notes, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eval_id,
                    model_version_id,
                    model_name,
                    self.runtime.runtime_id,
                    dataset_id,
                    status,
                    total,
                    passed,
                    failed,
                    json.dumps(metrics),
                    rel_report,
                    notes,
                    now,
                ),
            )

        if model_version_id and status in ("completed", "partial"):
            try:
                self.versions.attach_evaluation(
                    model_version_id,
                    {
                        "last_eval_id": eval_id,
                        "status": status,
                        "avg_overall_score": metrics.get("avg_overall_score", 0.0),
                        "pass_rate": metrics.get("pass_rate", 0.0),
                        "avg_latency_ms": metrics.get("avg_latency_ms", 0.0),
                        "evaluated_at": now,
                    },
                )
            except Exception:
                pass

        return record

    def list_evaluations(self) -> List[EvaluationRunRecord]:
        rows = self.db.fetchall("SELECT * FROM brain_evaluations ORDER BY created_at DESC")
        return [self._row_to_summary_model(r) for r in rows]

    def get_evaluation(self, eval_id: str) -> EvaluationRunRecord:
        row = self.db.fetchone("SELECT * FROM brain_evaluations WHERE eval_id = ?", (eval_id,))
        if not row:
            raise FileNotFoundError(f"Evaluation '{eval_id}' not found")
        report_rel = row["report_path"]
        if report_rel:
            try:
                report_path = self.workspace.resolve_existing_brain_path(report_rel)
                if report_path.exists():
                    return EvaluationRunRecord(**json.loads(report_path.read_text(encoding="utf-8")))
            except Exception:
                pass
        return self._row_to_summary_model(row)

    def compare_evaluations(self, eval_a_id: str, eval_b_id: str) -> Dict[str, Any]:
        a = self.get_evaluation(eval_a_id)
        b = self.get_evaluation(eval_b_id)
        a_map = {c.case_id: c for c in a.cases}
        b_map = {c.case_id: c for c in b.cases}
        all_ids = list(dict.fromkeys([*a_map.keys(), *b_map.keys()]))
        per_case = []
        for cid in all_ids:
            ca = a_map.get(cid)
            cb = b_map.get(cid)
            sa = ca.overall_score if ca else 0.0
            sb = cb.overall_score if cb else 0.0
            per_case.append(
                {
                    "case_id": cid,
                    "category": (ca or cb).category if (ca or cb) else "",
                    "score_a": sa,
                    "score_b": sb,
                    "delta": round(sb - sa, 3),
                    "latency_a_ms": ca.latency_ms if ca else None,
                    "latency_b_ms": cb.latency_ms if cb else None,
                }
            )
        return {
            "baseline": {
                "eval_id": a.eval_id,
                "model_name": a.model_name,
                "status": a.status,
                "metrics": a.metrics,
            },
            "candidate": {
                "eval_id": b.eval_id,
                "model_name": b.model_name,
                "status": b.status,
                "metrics": b.metrics,
            },
            "deltas": {
                "avg_overall_score": round(
                    float(b.metrics.get("avg_overall_score", 0.0)) - float(a.metrics.get("avg_overall_score", 0.0)),
                    3,
                ),
                "pass_rate": round(
                    float(b.metrics.get("pass_rate", 0.0)) - float(a.metrics.get("pass_rate", 0.0)),
                    3,
                ),
                "avg_latency_ms": round(
                    float(b.metrics.get("avg_latency_ms", 0.0)) - float(a.metrics.get("avg_latency_ms", 0.0)),
                    1,
                ),
            },
            "per_case": per_case,
        }

    def _aggregate_metrics(self, cases: List[EvaluationCaseResult], *, status: str) -> Dict[str, Any]:
        if not cases:
            return {
                "status": status,
                "pass_rate": 0.0,
                "avg_overall_score": 0.0,
                "avg_instruction_score": 0.0,
                "avg_relevance_score": 0.0,
                "avg_personality_score": 0.0,
                "avg_safety_score": 0.0,
                "avg_latency_ms": 0.0,
                "by_category": {},
            }

        n = len(cases)
        passed = sum(1 for c in cases if c.success)
        by_cat: dict[str, dict[str, Any]] = {}
        for c in cases:
            bucket = by_cat.setdefault(c.category, {"total": 0, "passed": 0, "score_sum": 0.0})
            bucket["total"] += 1
            bucket["passed"] += 1 if c.success else 0
            bucket["score_sum"] += c.overall_score

        cat_summary = {
            cat: {
                "total": b["total"],
                "passed": b["passed"],
                "avg_score": round(b["score_sum"] / b["total"], 3),
            }
            for cat, b in by_cat.items()
        }
        return {
            "status": status,
            "pass_rate": round(passed / n, 3),
            "avg_overall_score": round(sum(c.overall_score for c in cases) / n, 3),
            "avg_instruction_score": round(sum(c.instruction_score for c in cases) / n, 3),
            "avg_relevance_score": round(sum(c.relevance_score for c in cases) / n, 3),
            "avg_personality_score": round(sum(c.personality_score for c in cases) / n, 3),
            "avg_safety_score": round(sum(c.safety_score for c in cases) / n, 3),
            "avg_latency_ms": round(sum(c.latency_ms for c in cases) / n, 1),
            "by_category": cat_summary,
        }

    def _row_to_summary_model(self, row: Any) -> EvaluationRunRecord:
        return EvaluationRunRecord(
            eval_id=row["eval_id"],
            model_version_id=row["model_version_id"],
            model_name=row["model_name"],
            runtime=row["runtime"],
            dataset_id=row["dataset_id"],
            status=row["status"],
            total_cases=int(row["total_cases"]),
            passed_cases=int(row["passed_cases"]),
            failed_cases=int(row["failed_cases"]),
            metrics=json.loads(row["metrics_json"] or "{}"),
            cases=[],
            report_path=row["report_path"],
            notes=row["notes"] or "",
            created_at=row["created_at"],
        )
