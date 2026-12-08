"""Standalone resource-guarded pure-PyTorch CPU LoRA training worker for STAINCY Brain V0.2.

Runs in a separate OS subprocess so FastAPI / Electron never freeze, enforces strict CPU thread
and RAM ceilings via psutil, supports cooperative cancellation & checkpointing, and never fabricates
metrics or weights.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for attempt in range(5):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.02)


def _append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


class ResourceGuardError(RuntimeError):
    """Raised cleanly when process RSS or low free system RAM crosses safety thresholds."""


class CooperativeCancelError(RuntimeError):
    """Raised cleanly when STOP_REQUESTED sentinel file is detected."""


class LoraLinear(nn.Module):
    """Pure-PyTorch low-rank adapter wrapper requiring zero CUDA/bitsandbytes/PEFT dependencies."""

    def __init__(self, base: nn.Linear, r: int = 4, alpha: int = 8, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = max(1, int(r))
        self.scaling = float(alpha) / float(self.r)
        self.drop = nn.Dropout(p=float(dropout)) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty((self.r, base.in_features), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, self.r), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * self.scaling
        return out + delta


def inject_lora_adapters(
    model: nn.Module,
    *,
    target_names: List[str],
    r: int,
    alpha: int,
    dropout: float,
) -> tuple[int, int, int]:
    """Freeze base parameters and wrap matching nn.Linear modules with trainable LoRA layers."""
    for p in model.parameters():
        p.requires_grad = False

    wrapped = 0
    targets = set(target_names or ["q_proj", "v_proj"])
    for _mod_name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in targets:
                setattr(module, child_name, LoraLinear(child, r=r, alpha=alpha, dropout=dropout))
                wrapped += 1

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return wrapped, trainable_params, total_params


def save_lora_checkpoint(
    model: nn.Module,
    ckpt_dir: Path,
    metadata: Dict[str, Any],
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state: Dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if param.requires_grad and ("lora_A" in name or "lora_B" in name):
            state[name] = param.detach().cpu().contiguous()

    weights_path: Path
    try:
        from safetensors.torch import save_file

        weights_path = ckpt_dir / "adapter_model.safetensors"
        save_file(state, str(weights_path))
    except Exception:
        weights_path = ckpt_dir / "adapter_model.pt"
        torch.save(state, weights_path)

    (ckpt_dir / "adapter_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return weights_path


class MicroCausalTransformer(nn.Module):
    """Tiny offline PyTorch CausalLM (~0.45M params) used when verifying the local CPU LoRA pipeline."""

    def __init__(self, vocab_size: int = 259, d_model: int = 96, nhead: int = 4, seq_len: int = 128) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.ln1 = nn.LayerNorm(d_model)
        self.mlp_up = nn.Linear(d_model, d_model * 2)
        self.mlp_down = nn.Linear(d_model * 2, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.nhead = nhead
        self.d_head = d_model // nhead

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq = input_ids.shape
        pos = torch.arange(seq, device=input_ids.device).unsqueeze(0).expand(bsz, seq)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        h = self.ln1(x)
        q = self.q_proj(h).view(bsz, seq, self.nhead, self.d_head).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq, self.nhead, self.d_head).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq, self.nhead, self.d_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        mask = torch.triu(torch.ones((seq, seq), device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
        probs = torch.softmax(att, dim=-1)
        attn_out = (probs @ v).transpose(1, 2).contiguous().view(bsz, seq, -1)
        x = x + self.o_proj(attn_out)
        h2 = self.ln2(x)
        x = x + self.mlp_down(F.gelu(self.mlp_up(h2)))
        return self.lm_head(x)


def _format_record_text(rec: Dict[str, Any]) -> str:
    msgs = rec.get("messages")
    if isinstance(msgs, list) and msgs:
        parts = []
        for m in msgs:
            role = str(m.get("role") or "user").capitalize()
            content = str(m.get("content") or "").strip()
            if content:
                parts.append(f"{role}: {content}")
        return "\n".join(parts)
    return str(rec.get("prompt") or "")


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        items.append(json.loads(s))
    return items


def _bytes_encode(text: str, max_len: int) -> List[int]:
    # Reserve 0=pad, 1=bos, 2=eos, bytes mapped to 3..258
    encoded = [1] + [min(258, b + 3) for b in text.encode("utf-8", errors="replace")][: max_len - 2] + [2]
    return encoded


def run_worker(experiment_dir: Path) -> int:
    proc = psutil.Process(os.getpid())
    try:
        if sys.platform == "win32":
            proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            os.nice(10)
    except Exception:
        pass

    cfg_path = experiment_dir / "config.json"
    cfg_bundle = json.loads(cfg_path.read_text(encoding="utf-8"))
    exp_id = str(cfg_bundle["experiment_id"])
    tcfg = cfg_bundle["training_config"]
    brain_root = experiment_dir.parent.parent

    status_file = experiment_dir / "status.json"
    progress_file = experiment_dir / "progress.jsonl"
    metrics_file = experiment_dir / "metrics.json"
    stop_file = experiment_dir / "STOP_REQUESTED"

    max_threads = min(4, max(1, int(tcfg.get("max_cpu_threads", 4))))
    torch.set_num_threads(max_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(int(tcfg.get("seed", 42)))

    max_ram_mb = float(tcfg.get("max_ram_mb", 1800))
    min_free_ram_mb = float(tcfg.get("min_free_ram_mb", 1024))
    max_steps = max(1, int(tcfg.get("max_steps", 24)))
    ckpt_every = max(1, int(tcfg.get("checkpoint_every_steps", 8)))
    max_seq_len = min(256, max(48, int(tcfg.get("max_seq_length", 160))))
    backend_pref = str(tcfg.get("model_backend") or "auto")
    base_repo = str(tcfg.get("base_model_repo") or "HuggingFaceTB/SmolLM2-135M-Instruct")
    allow_download = bool(tcfg.get("allow_download", False))

    t0 = time.perf_counter()

    def _metrics_snapshot() -> Dict[str, float]:
        rss_mb = round(proc.memory_info().rss / (1024 ** 2), 1)
        avail_mb = round(psutil.virtual_memory().available / (1024 ** 2), 1)
        return {"rss_mb": rss_mb, "system_available_mb": avail_mb, "elapsed_seconds": round(time.perf_counter() - t0, 2)}

    def _emit_status(
        state: str,
        *,
        step: int = 0,
        total_steps: int = max_steps,
        epoch: float = 0.0,
        train_loss: Optional[float] = None,
        val_loss: Optional[float] = None,
        checkpoint_path: str = "",
        error: str = "",
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        snap = _metrics_snapshot()
        pct = round(min(100.0, (step / max(1, total_steps)) * 100.0), 1) if state != "completed" else 100.0
        payload: Dict[str, Any] = {
            "experiment_id": exp_id,
            "pid": os.getpid(),
            "status": state,
            "progress_pct": pct,
            "current_step": step,
            "total_steps": total_steps,
            "epoch": round(epoch, 2),
            "train_loss": round(train_loss, 5) if train_loss is not None else None,
            "val_loss": round(val_loss, 5) if val_loss is not None else None,
            "checkpoint_path": checkpoint_path,
            "error": error,
            **snap,
            "updated_at": _utc_now(),
        }
        if extra:
            payload.update(extra)
        _write_json_atomic(status_file, payload)
        _append_jsonl(progress_file, payload)

    def _guard_step() -> None:
        if stop_file.exists():
            raise CooperativeCancelError("Training worker cancelled cleanly via STOP_REQUESTED.")
        snap = _metrics_snapshot()
        if snap["rss_mb"] > max_ram_mb:
            raise ResourceGuardError(
                f"Worker RSS ({snap['rss_mb']} MB) exceeded max_ram_mb safety cap ({max_ram_mb:.0f} MB)."
            )
        if snap["system_available_mb"] < min_free_ram_mb:
            raise ResourceGuardError(
                f"System free RAM ({snap['system_available_mb']} MB) dropped below min_free_ram_mb safety threshold ({min_free_ram_mb:.0f} MB)."
            )

    model: Optional[nn.Module] = None
    last_ckpt_rel = ""
    backend_used = ""
    loss_history: List[float] = []
    wrapped_layers = 0
    trainable_params = 0
    total_params = 0

    try:
        _emit_status("initializing")
        _guard_step()

        train_rel = Path(str(cfg_bundle.get("train_dataset_path") or "datasets/curated/sample_personality_v1.jsonl"))
        train_path = train_rel if train_rel.is_absolute() else (brain_root / train_rel)
        train_records = _load_jsonl(train_path)
        if not train_records:
            raise ValueError(f"Training dataset is empty: {train_path}")

        val_records: List[Dict[str, Any]] = []
        val_rel_raw = cfg_bundle.get("val_dataset_path")
        if val_rel_raw:
            vp = Path(str(val_rel_raw))
            val_path = vp if vp.is_absolute() else (brain_root / vp)
            if val_path.exists():
                val_records = _load_jsonl(val_path)

        use_hf = backend_pref == "hf_causal_lm" or (backend_pref == "auto" and "smollm2-135m" in base_repo.lower())
        tokenizer = None

        if use_hf:
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer

                _emit_status("loading_model", extra={"model_repo": base_repo})
                if allow_download:
                    from huggingface_hub import snapshot_download

                    local_snapshot = snapshot_download(
                        repo_id=base_repo,
                        allow_patterns=["*.json", "model.safetensors", "*.txt", "*.model"],
                    )
                    source_ref = local_snapshot
                else:
                    source_ref = base_repo

                tokenizer = AutoTokenizer.from_pretrained(source_ref, local_files_only=not allow_download)
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                model = AutoModelForCausalLM.from_pretrained(
                    source_ref,
                    local_files_only=not allow_download,
                    dtype=torch.float32,
                    low_cpu_mem_usage=True,
                )
                backend_used = f"hf_causal_lm:{base_repo}"
                target_modules = list(tcfg.get("target_modules") or ["q_proj", "v_proj", "o_proj"])
            except Exception as exc:
                if backend_pref == "hf_causal_lm":
                    raise RuntimeError(f"Could not load Hugging Face model '{base_repo}' locally: {exc}") from exc
                use_hf = False

        if not use_hf:
            model = MicroCausalTransformer(seq_len=max_seq_len)
            backend_used = "local_micro_lm"
            target_modules = ["q_proj", "v_proj", "o_proj"]

        assert model is not None
        wrapped_layers, trainable_params, total_params = inject_lora_adapters(
            model,
            target_names=target_modules,
            r=int(tcfg.get("lora_r", 4)),
            alpha=int(tcfg.get("lora_alpha", 8)),
            dropout=float(tcfg.get("lora_dropout", 0.05)),
        )
        if trainable_params == 0:
            raise RuntimeError("No target modules matched for LoRA adapter injection.")

        _guard_step()

        def _tokenize_samples(recs: List[Dict[str, Any]]) -> List[torch.Tensor]:
            tensors: list[torch.Tensor] = []
            for rec in recs:
                if use_hf and tokenizer is not None:
                    msgs = rec.get("messages")
                    if isinstance(msgs, list) and hasattr(tokenizer, "apply_chat_template"):
                        try:
                            text = tokenizer.apply_chat_template(msgs, tokenize=False)
                        except Exception:
                            text = _format_record_text(rec)
                    else:
                        text = _format_record_text(rec)
                    ids = tokenizer(
                        text,
                        truncation=True,
                        max_length=max_seq_len,
                        return_tensors="pt",
                    )["input_ids"][0]
                else:
                    raw_ids = _bytes_encode(_format_record_text(rec), max_seq_len)
                    ids = torch.tensor(raw_ids, dtype=torch.long)
                if ids.numel() >= 4:
                    tensors.append(ids)
            return tensors

        train_tensors = _tokenize_samples(train_records)
        val_tensors = _tokenize_samples(val_records) if val_records else train_tensors[-min(2, len(train_tensors)) :]

        def _eval_validation_loss() -> Tuple[float, float]:
            assert model is not None
            model.eval()
            losses: list[float] = []
            with torch.no_grad():
                for seq in val_tensors[:6]:
                    inp = seq.unsqueeze(0)
                    if use_hf:
                        out = model(input_ids=inp, labels=inp)
                        losses.append(float(out.loss.item()))
                    else:
                        logits = model(inp[:, :-1])
                        loss_v = F.cross_entropy(logits.reshape(-1, logits.size(-1)), inp[:, 1:].reshape(-1))
                        losses.append(float(loss_v.item()))
            mean_loss = sum(losses) / max(1, len(losses))
            ppl = round(math.exp(min(20.0, mean_loss)), 3)
            return round(mean_loss, 5), ppl

        val_loss_before, ppl_before = _eval_validation_loss()
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=float(tcfg.get("learning_rate", 5e-4)),
            weight_decay=0.01,
        )

        batch_size = max(1, min(2, int(tcfg.get("per_device_train_batch_size", 1))))
        ckpt_base_dir = experiment_dir / "lora_adapter"

        _emit_status(
            "running",
            step=0,
            total_steps=max_steps,
            val_loss=val_loss_before,
            extra={
                "model_backend": backend_used,
                "wrapped_lora_layers": wrapped_layers,
                "trainable_params": trainable_params,
                "total_params": total_params,
                "val_loss_before": val_loss_before,
                "val_ppl_before": ppl_before,
            },
        )

        sample_idx = 0
        for step_idx in range(1, max_steps + 1):
            _guard_step()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            step_losses: list[float] = []
            for _ in range(batch_size):
                seq = train_tensors[sample_idx % len(train_tensors)]
                sample_idx += 1
                inp = seq.unsqueeze(0)
                if use_hf:
                    out = model(input_ids=inp, labels=inp)
                    loss = out.loss / batch_size
                else:
                    logits = model(inp[:, :-1])
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), inp[:, 1:].reshape(-1)) / batch_size
                loss.backward()
                step_losses.append(float(loss.item() * batch_size))

            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            cur_loss = sum(step_losses) / max(1, len(step_losses))
            loss_history.append(round(cur_loss, 5))

            if step_idx % ckpt_every == 0 or step_idx == max_steps:
                ckpt_file = save_lora_checkpoint(
                    model,
                    ckpt_base_dir,
                    {
                        "experiment_id": exp_id,
                        "model_backend": backend_used,
                        "base_model_repo": base_repo,
                        "lora_r": int(tcfg.get("lora_r", 4)),
                        "lora_alpha": int(tcfg.get("lora_alpha", 8)),
                        "target_modules": target_modules,
                        "step": step_idx,
                        "trainable_params": trainable_params,
                        "total_params": total_params,
                    },
                )
                last_ckpt_rel = ckpt_file.resolve().relative_to(brain_root).as_posix()

            _emit_status(
                "running",
                step=step_idx,
                total_steps=max_steps,
                epoch=sample_idx / max(1, len(train_tensors)),
                train_loss=cur_loss,
                val_loss=val_loss_before,
                checkpoint_path=last_ckpt_rel,
                extra={"model_backend": backend_used},
            )

        _emit_status(
            "validating",
            step=max_steps,
            total_steps=max_steps,
            train_loss=loss_history[-1] if loss_history else None,
            checkpoint_path=last_ckpt_rel,
        )
        val_loss_after, ppl_after = _eval_validation_loss()

        sample_generation = ""
        if use_hf and tokenizer is not None:
            model.eval()
            with torch.no_grad():
                prompt_text = "User: Hey Staincy, rough morning over here.\nAssistant:"
                inp = tokenizer(prompt_text, return_tensors="pt")["input_ids"]
                gen = model.generate(
                    inp,
                    max_new_tokens=36,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
                sample_generation = tokenizer.decode(gen[0][inp.shape[1] :], skip_special_tokens=True).strip()

        snap = _metrics_snapshot()
        final_metrics = {
            "model_backend": backend_used,
            "steps_completed": len(loss_history),
            "wrapped_lora_layers": wrapped_layers,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "trainable_pct": round((trainable_params / max(1, total_params)) * 100.0, 4),
            "train_loss_start": loss_history[0] if loss_history else None,
            "train_loss_end": loss_history[-1] if loss_history else None,
            "loss_history": loss_history,
            "val_loss_before": val_loss_before,
            "val_loss_after": val_loss_after,
            "val_ppl_before": ppl_before,
            "val_ppl_after": ppl_after,
            "peak_rss_mb": snap["rss_mb"],
            "elapsed_seconds": snap["elapsed_seconds"],
            "checkpoint_path": last_ckpt_rel,
            "sample_generation": sample_generation,
        }
        _write_json_atomic(metrics_file, final_metrics)
        _emit_status(
            "completed",
            step=max_steps,
            total_steps=max_steps,
            epoch=sample_idx / max(1, len(train_tensors)),
            train_loss=loss_history[-1] if loss_history else None,
            val_loss=val_loss_after,
            checkpoint_path=last_ckpt_rel,
            extra={"metrics": final_metrics, "model_backend": backend_used},
        )
        return 0

    except CooperativeCancelError as exc:
        if model is not None and trainable_params > 0:
            ckpt_file = save_lora_checkpoint(
                model,
                experiment_dir / "lora_adapter_interrupted",
                {"experiment_id": exp_id, "cancelled_at_step": len(loss_history), "model_backend": backend_used},
            )
            last_ckpt_rel = ckpt_file.resolve().relative_to(brain_root).as_posix()
        _emit_status(
            "cancelled",
            step=len(loss_history),
            total_steps=max_steps,
            train_loss=loss_history[-1] if loss_history else None,
            checkpoint_path=last_ckpt_rel,
            error=str(exc),
        )
        return 0
    except ResourceGuardError as exc:
        _emit_status(
            "aborted_memory_guard",
            step=len(loss_history),
            total_steps=max_steps,
            train_loss=loss_history[-1] if loss_history else None,
            checkpoint_path=last_ckpt_rel,
            error=str(exc),
        )
        return 2
    except Exception as exc:
        _emit_status(
            "failed",
            step=len(loss_history),
            total_steps=max_steps,
            train_loss=loss_history[-1] if loss_history else None,
            checkpoint_path=last_ckpt_rel,
            error=str(exc),
        )
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="STAINCY Brain CPU-safe LoRA training worker")
    parser.add_argument("--experiment-dir", required=True, help="Path to isolated experiment directory")
    args = parser.parse_args()
    return run_worker(Path(args.experiment_dir).resolve())


if __name__ == "__main__":
    raise SystemExit(main())
