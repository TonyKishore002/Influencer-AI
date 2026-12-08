from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from app.brain.models import DatasetStage, ModelVersionStatus, TrainingConfigSpec
from app.core.container import AppContainer
from app.core.exceptions import ProviderNotConfiguredError, ProviderRequestError, SandboxViolationError
from .deps import get_container

router = APIRouter(prefix="/api/brain", tags=["staincy_brain"])


class BrainConfigUpdateRequest(BaseModel):
    runtime: Optional[str] = None
    active_model: Optional[str] = None
    fallback_model: Optional[str] = None
    num_ctx: Optional[int] = Field(default=None, ge=512, le=32768)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    max_tokens: Optional[int] = Field(default=None, ge=64, le=8192)
    repeat_penalty: Optional[float] = Field(default=None, ge=0.5, le=2.0)
    connect_timeout_seconds: Optional[float] = Field(default=None, ge=1.0, le=30.0)
    first_token_timeout_seconds: Optional[float] = Field(default=None, ge=5.0, le=300.0)
    stream_idle_timeout_seconds: Optional[float] = Field(default=None, ge=5.0, le=180.0)
    total_timeout_seconds: Optional[float] = Field(default=None, ge=15.0, le=600.0)
    timeout_seconds: Optional[float] = Field(default=None, ge=10.0, le=600.0)
    local_only_mode: Optional[bool] = None
    activate: Optional[bool] = None


class ActivateBrainRequest(BaseModel):
    model: Optional[str] = None


class PullRuntimeModelRequest(BaseModel):
    model_name: str
    confirm: bool = False


class DatasetImportRequest(BaseModel):
    name: str
    content: str
    stage: DatasetStage = "curated"
    input_format: Literal["auto", "messages_jsonl", "alpaca", "sharegpt", "eval_jsonl", "json"] = "auto"
    description: str = ""
    source_label: str = "manual_import"
    version: str = "v1"


class DatasetRecordEditRequest(BaseModel):
    record: Dict[str, Any]


class DatasetSplitRequest(BaseModel):
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    eval_ratio: float = 0.15
    seed: int = 42


class DatasetVersionBumpRequest(BaseModel):
    new_version: Optional[str] = None
    target_stage: Optional[DatasetStage] = None


class CreateExperimentRequest(BaseModel):
    name: str
    train_dataset_id: Optional[str] = None
    val_dataset_id: Optional[str] = None
    training_config: Optional[TrainingConfigSpec] = None


class RunEvaluationRequest(BaseModel):
    dataset_id: str = "sample_eval_benchmark_v1"
    model_name: Optional[str] = None
    model_version_id: Optional[str] = None
    notes: str = ""
    max_cases: Optional[int] = Field(default=None, ge=1, le=200)
    allow_non_eval_stage: bool = False


class CreateModelVersionRequest(BaseModel):
    model_name: str
    base_model: str
    runtime: str = "ollama"
    quantization: str = "Q4_K_M"
    status: ModelVersionStatus = "Experimental"
    config: Dict[str, Any] = Field(default_factory=dict)
    dataset_versions: List[str] = Field(default_factory=list)
    training_config: Dict[str, Any] = Field(default_factory=dict)
    artifact_location: str = ""
    experiment_id: Optional[str] = None
    notes: str = ""
    version_id: Optional[str] = None


class TransitionVersionStatusRequest(BaseModel):
    status: ModelVersionStatus
    notes: Optional[str] = None


@router.get("/status")
async def get_brain_status(
    include_runtime: bool = Query(default=True),
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    return await container.brain_core.get_overview(
        registry=container.provider_registry,
        include_runtime=include_runtime,
    )


@router.get("/health")
async def get_brain_health(container: AppContainer = Depends(get_container)) -> Dict[str, Any]:
    runtime_status = await container.brain_core.get_runtime_status()
    adapter = container.provider_registry.build_adapter("staincy_brain")
    return {
        "healthy": runtime_status.reachable and runtime_status.active_model_installed,
        "provider_configured": adapter.is_configured(),
        "local_only_effective": container.brain_core.get_local_only_effective(),
        "runtime": runtime_status.model_dump(),
        "config": container.brain_core.get_inference_config().model_dump(),
    }


@router.get("/models")
async def list_brain_models(container: AppContainer = Depends(get_container)) -> Dict[str, Any]:
    runtime_status = await container.brain_core.get_runtime_status()
    return {
        "catalog": [m.model_dump() for m in container.brain_core.catalog()],
        "installed_runtime_models": [m.model_dump() for m in runtime_status.installed_models],
        "active_model": container.brain_core.get_inference_config().active_model,
    }


@router.get("/runtime")
async def get_runtime_status(container: AppContainer = Depends(get_container)) -> Dict[str, Any]:
    status = await container.brain_core.get_runtime_status()
    return {"runtime": status.model_dump()}


@router.get("/runtime/inspect/{model_name:path}")
async def inspect_runtime_model(
    model_name: str,
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    info = await container.brain_core.runtime.inspect_model(model_name)
    if info is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found or Ollama unreachable.")
    return {"model": info.model_dump()}


@router.post("/runtime/pull")
async def pull_runtime_model(
    body: PullRuntimeModelRequest,
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    """Explicit user-confirmed Ollama model pull. Never auto-downloads unconfirmed models."""
    try:
        result = await container.brain_core.runtime.pull_model(body.model_name, confirm=body.confirm)
        container.db.log_activity(
            category="brain",
            action="runtime_model_pulled",
            message=f"Pulled local Ollama model '{body.model_name}'",
        )
        return {"pull": result}
    except (ValueError, ProviderNotConfiguredError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ProviderRequestError as exc:
        raise HTTPException(status_code=exc.status_code or 502, detail=exc.message) from exc


@router.post("/runtime/warmup")
async def warmup_runtime_model(
    body: ActivateBrainRequest | None = None,
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    """Explicitly warm up the configured local model into Ollama memory."""
    cfg = container.brain_core.get_inference_config()
    target = (body.model if body and body.model else cfg.active_model).strip()
    try:
        res = await container.brain_core.runtime.warmup_model(target)
        return res
    except (ValueError, ProviderRequestError) as exc:
        raise HTTPException(status_code=getattr(exc, "status_code", None) or 502, detail=str(exc)) from exc


@router.get("/config")
async def get_brain_config(container: AppContainer = Depends(get_container)) -> Dict[str, Any]:
    return {
        "config": container.brain_core.get_inference_config().model_dump(),
        "local_only_effective": container.brain_core.get_local_only_effective(),
        "external_ai_allowed": container.brain_core.is_external_ai_allowed(),
    }


@router.patch("/config")
async def update_brain_config(
    body: BrainConfigUpdateRequest,
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    patch = body.model_dump(exclude_none=True)
    activate = patch.pop("activate", None)
    updated = container.brain_core.update_inference_config(
        patch,
        registry=container.provider_registry,
        activate=activate,
    )
    active_pid, active_model = container.provider_registry.get_active_selection()
    container.db.log_activity(
        category="brain",
        action="brain_config_updated",
        message=f"Updated STAINCY Brain config (model={updated.active_model}, local_only={updated.local_only_mode}, active_provider={active_pid})",
    )
    return {
        "config": updated.model_dump(),
        "local_only_effective": container.brain_core.get_local_only_effective(),
        "external_ai_allowed": container.brain_core.is_external_ai_allowed(),
        "active_provider": active_pid,
        "active_provider_model": active_model,
        "active_provider_is_brain": active_pid == "staincy_brain",
    }


@router.post("/activate")
async def activate_brain_provider(
    body: ActivateBrainRequest,
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    res = container.brain_core.activate_as_provider(container.provider_registry, model=body.model)
    return res


@router.get("/datasets")
async def list_datasets(
    stage: Optional[DatasetStage] = Query(default=None),
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    items = container.brain_core.datasets.list_datasets(stage=stage)
    return {"datasets": [d.model_dump() for d in items]}


@router.post("/datasets/import")
async def import_dataset(
    body: DatasetImportRequest,
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    try:
        meta, report = container.brain_core.datasets.import_content(
            name=body.name,
            raw_content=body.content,
            stage=body.stage,
            input_format=body.input_format,
            description=body.description,
            source_label=body.source_label,
            version=body.version,
        )
        return {"dataset": meta.model_dump(), "validation": report.model_dump()}
    except (ValueError, SandboxViolationError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/datasets/{dataset_id}/preview")
async def preview_dataset(
    dataset_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=25, ge=1, le=100),
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    try:
        return container.brain_core.datasets.preview_records(dataset_id, offset=offset, limit=limit)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/datasets/{dataset_id}/validate")
async def validate_dataset(
    dataset_id: str,
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    try:
        report = container.brain_core.datasets.validate_dataset(dataset_id)
        return {"validation": report.model_dump()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/datasets/{dataset_id}/records")
async def add_dataset_record(
    dataset_id: str,
    body: DatasetRecordEditRequest,
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    try:
        report = container.brain_core.datasets.add_record(dataset_id, body.record)
        return {"validation": report.model_dump(), "dataset": container.brain_core.datasets.get_dataset(dataset_id).model_dump()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.put("/datasets/{dataset_id}/records/{index}")
async def update_dataset_record(
    dataset_id: str,
    index: int,
    body: DatasetRecordEditRequest,
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    try:
        report = container.brain_core.datasets.update_record(dataset_id, index, body.record)
        return {"validation": report.model_dump(), "dataset": container.brain_core.datasets.get_dataset(dataset_id).model_dump()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (IndexError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/datasets/{dataset_id}/records/{index}")
async def delete_dataset_record(
    dataset_id: str,
    index: int,
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    try:
        report = container.brain_core.datasets.delete_record(dataset_id, index)
        return {"validation": report.model_dump(), "dataset": container.brain_core.datasets.get_dataset(dataset_id).model_dump()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except IndexError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/datasets/{dataset_id}/split")
async def split_dataset(
    dataset_id: str,
    body: DatasetSplitRequest,
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    try:
        parts = container.brain_core.datasets.split_dataset(
            dataset_id,
            train_ratio=body.train_ratio,
            val_ratio=body.val_ratio,
            eval_ratio=body.eval_ratio,
            seed=body.seed,
        )
        return {"splits": {k: v.model_dump() for k, v in parts.items()}}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/datasets/{dataset_id}/version")
async def bump_dataset_version(
    dataset_id: str,
    body: DatasetVersionBumpRequest,
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    try:
        ds = container.brain_core.datasets.bump_version(
            dataset_id,
            new_version=body.new_version,
            target_stage=body.target_stage,
        )
        return {"dataset": ds.model_dump()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/datasets/{dataset_id}/export")
async def export_dataset(
    dataset_id: str,
    fmt: Literal["jsonl", "json"] = Query(default="jsonl"),
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    try:
        content, filename, mime = container.brain_core.datasets.export_dataset(dataset_id, fmt=fmt)
        return {"filename": filename, "mime_type": mime, "content": content}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/training/environment")
async def get_training_environment(container: AppContainer = Depends(get_container)) -> Dict[str, Any]:
    return container.brain_core.training.assess_environment()


@router.get("/training/experiments")
async def list_training_experiments(container: AppContainer = Depends(get_container)) -> Dict[str, Any]:
    items = container.brain_core.training.list_experiments()
    return {"experiments": [e.model_dump() for e in items]}


@router.post("/training/experiments")
async def create_training_experiment(
    body: CreateExperimentRequest,
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    try:
        exp = container.brain_core.training.create_experiment(
            name=body.name,
            train_dataset_id=body.train_dataset_id,
            val_dataset_id=body.val_dataset_id,
            training_config=body.training_config,
        )
        return {"experiment": exp.model_dump()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/training/experiments/{experiment_id}/prepare")
async def prepare_training_experiment(
    experiment_id: str,
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    try:
        exp = container.brain_core.training.prepare_experiment(experiment_id)
        return {"experiment": exp.model_dump()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/training/experiments/{experiment_id}/start")
async def start_training_experiment(
    experiment_id: str,
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    try:
        exp = container.brain_core.training.start_training(experiment_id)
        return {"experiment": exp.model_dump()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/training/experiments/{experiment_id}")
async def get_training_experiment(
    experiment_id: str,
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    try:
        exp = container.brain_core.training.get_experiment(experiment_id)
        return {"experiment": exp.model_dump()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/training/experiments/{experiment_id}/cancel")
async def cancel_training_experiment(
    experiment_id: str,
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    try:
        exp = container.brain_core.training.cancel_training(experiment_id)
        return {"experiment": exp.model_dump()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/training/experiments/{experiment_id}/logs")
async def get_training_experiment_logs(
    experiment_id: str,
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    try:
        return container.brain_core.training.get_training_logs(experiment_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/evaluations")
async def list_evaluations(container: AppContainer = Depends(get_container)) -> Dict[str, Any]:
    items = container.brain_core.evaluation.list_evaluations()
    return {"evaluations": [e.model_dump() for e in items]}


@router.get("/evaluations/compare")
async def compare_evaluations(
    eval_a: str = Query(...),
    eval_b: str = Query(...),
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    try:
        return container.brain_core.evaluation.compare_evaluations(eval_a, eval_b)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/evaluations/{eval_id}")
async def get_evaluation(
    eval_id: str,
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    try:
        ev = container.brain_core.evaluation.get_evaluation(eval_id)
        return {"evaluation": ev.model_dump()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/evaluations/run")
async def run_evaluation(
    body: RunEvaluationRequest,
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    cfg = container.brain_core.get_inference_config()
    model_name = (body.model_name or cfg.active_model).strip()
    try:
        ev = await container.brain_core.evaluation.run_evaluation(
            dataset_id=body.dataset_id,
            model_name=model_name,
            inference_config=cfg,
            model_version_id=body.model_version_id,
            notes=body.notes,
            max_cases=body.max_cases,
            allow_non_eval_stage=body.allow_non_eval_stage,
        )
        return {"evaluation": ev.model_dump()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/versions")
async def list_model_versions(container: AppContainer = Depends(get_container)) -> Dict[str, Any]:
    items = container.brain_core.versions.list_versions()
    return {"versions": [v.model_dump() for v in items]}


@router.post("/versions")
async def create_model_version(
    body: CreateModelVersionRequest,
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    try:
        v = container.brain_core.versions.create_version(**body.model_dump())
        return {"version": v.model_dump()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.patch("/versions/{version_id}/status")
async def transition_model_version_status(
    version_id: str,
    body: TransitionVersionStatusRequest,
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    try:
        v = container.brain_core.versions.transition_status(
            version_id,
            body.status,
            notes=body.notes,
        )
        return {"version": v.model_dump()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/logs")
async def get_brain_inference_logs(
    limit: int = Query(default=30, ge=1, le=200),
    container: AppContainer = Depends(get_container),
) -> Dict[str, Any]:
    return container.brain_core.get_inference_logs(limit=limit)
