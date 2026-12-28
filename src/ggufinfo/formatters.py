"""Output formatters: ANSI/plain text, JSON, and Markdown."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

from .parser import GGUFModelInfo
from .vram import GIB, VRAMPlan

SCHEMA_VERSION = "1.0"


class _Palette:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def _wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def green(self, text: str) -> str:
        return self._wrap("32", text)

    def red(self, text: str) -> str:
        return self._wrap("31", text)

    def cyan(self, text: str) -> str:
        return self._wrap("36", text)

    def yellow(self, text: str) -> str:
        return self._wrap("33", text)


def format_bytes(n: Optional[int]) -> str:
    if n is None:
        return "unknown"
    if n < 1024:
        return f"{n} B"
    if n < 1024 ** 2:
        return f"{n / 1024:.1f} KiB"
    if n < 1024 ** 3:
        return f"{n / (1024 ** 2):.2f} MiB"
    return f"{n / GIB:.2f} GiB"


def format_ctx(ctx: int) -> str:
    if ctx % 1024 == 0 and ctx >= 1024:
        return f"{ctx // 1024}k"
    return str(ctx)


def format_params(n: Optional[int]) -> str:
    if n is None:
        return "unknown"
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def build_json_payload(info: GGUFModelInfo, plan: VRAMPlan, verbose: bool = False) -> Dict[str, Any]:
    """Serialize a single inspection result matching docs/SCHEMA.md."""
    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "source": info.source,
        "is_remote": info.is_remote,
        "filename": info.filename,
        "file_size_bytes": info.file_size_bytes,
        "file_size_gib": round(info.file_size_bytes / GIB, 4) if info.file_size_bytes is not None else None,
        "gguf_version": info.version,
        "tensor_count": info.tensor_count,
        "kv_count": info.kv_count,
        "io": {
            "header_bytes_read": info.header_bytes_read,
            "bytes_fetched": info.bytes_fetched,
            "http_requests": info.http_requests,
            "fetched_pct_of_file": (
                round((info.bytes_fetched / info.file_size_bytes) * 100.0, 4)
                if info.file_size_bytes and info.file_size_bytes > 0
                else None
            ),
        },
        "model": {
            "name": info.model_name,
            "architecture": info.architecture,
            "size_label": info.size_label,
            "total_params": info.total_params,
            "quantization": info.quantization,
            "quantization_source": info.quantization_source,
            "file_type_id": info.file_type_id,
            "license": info.license,
            "context_length": info.context_length,
            "embedding_length": info.embedding_length,
            "block_count": info.block_count,
            "feed_forward_length": info.feed_forward_length,
            "head_count": info.head_count,
            "head_count_kv": info.head_count_kv,
            "key_length": info.key_length,
            "value_length": info.value_length,
            "rope_freq_base": info.rope_freq_base,
            "expert_count": info.expert_count,
            "expert_used_count": info.expert_used_count,
        },
        "tensors": {
            "parsed_count": info.tensors_parsed,
            "total_bytes": info.tensor_bytes,
            "quant_breakdown": info.quant_breakdown,
        },
        "vram": {
            "kv_type": plan.kv_type,
            "weights_bytes": plan.weights_bytes,
            "weights_gib": round(plan.weights_bytes / GIB, 4),
            "weights_source": plan.weights_source,
            "overhead_bytes": plan.overhead_bytes,
            "overhead_gib": round(plan.overhead_bytes / GIB, 4),
            "kv_bytes_per_token": plan.kv_bytes_per_token,
            "kv_assumed": plan.kv_assumed,
            "gpu_vram_check_gb": plan.gpu_vram_check_gb,
            "estimates": [asdict(e) for e in plan.estimates],
            "gpu_tiers": [asdict(t) for t in plan.gpu_tiers],
        },
        "notes": info.notes,
    }
    if verbose:
        payload["metadata"] = info.metadata
        payload["truncated_arrays"] = info.truncated_arrays
    return payload


def render_json(
    results: List[Tuple[GGUFModelInfo, VRAMPlan]],
    verbose: bool = False,
) -> str:
    if len(results) == 1:
        info, plan = results[0]
        return json.dumps(build_json_payload(info, plan, verbose=verbose), indent=2)
    return json.dumps(
        {
            "schema_version": SCHEMA_VERSION,
            "models": [
                build_json_payload(info, plan, verbose=verbose)
                for info, plan in results
            ],
        },
        indent=2,
    )


def render_text_single(
    info: GGUFModelInfo,
    plan: VRAMPlan,
    *,
    color: bool = False,
    verbose: bool = False,
) -> str:
    p = _Palette(color)
    lines: List[str] = []

    title = info.model_name or info.filename
    lines.append(p.bold(p.cyan(f"ggufinfo - {title}")))
    lines.append(p.dim("=" * min(72, max(40, len(title) + 11))))

    kv_rows: List[Tuple[str, str]] = [
        ("File", info.filename),
        ("Source", "Remote HTTP Range" if info.is_remote else "Local file"),
        ("Size", format_bytes(info.file_size_bytes)),
        ("GGUF Version", f"v{info.version}"),
        ("Architecture", info.architecture or "unknown"),
        ("Quantization", f"{info.quantization} ({info.quantization_source})"),
        ("Parameters", format_params(info.total_params) if info.total_params else (info.size_label or "unknown")),
        ("Layers", str(info.block_count) if info.block_count is not None else "unknown"),
        ("Embedding", str(info.embedding_length) if info.embedding_length is not None else "unknown"),
        (
            "Heads (Q / KV)",
            f"{info.head_count or '?'} / {info.head_count_kv or info.head_count or '?'}",
        ),
        (
            "Trained Context",
            f"{info.context_length:,}" if info.context_length is not None else "unknown",
        ),
        ("Tensors / KVs", f"{info.tensor_count:,} / {info.kv_count:,}"),
    ]
    if info.expert_count:
        kv_rows.append(
            ("Experts (used/tot)", f"{info.expert_used_count or '?'} / {info.expert_count}")
        )
    if info.license:
        kv_rows.append(("License", info.license))
    if info.is_remote:
        pct = (
            f" ({(info.bytes_fetched / info.file_size_bytes) * 100:.2f}% of file)"
            if info.file_size_bytes
            else ""
        )
        kv_rows.append(
            (
                "Network Read",
                f"{format_bytes(info.bytes_fetched)} in {info.http_requests} req{pct}",
            )
        )

    for label, value in kv_rows:
        lines.append(f"  {p.bold(f'{label:<18}')} {value}")

    if info.notes:
        lines.append("")
        for note in info.notes:
            lines.append(f"  {p.yellow('note:')} {note}")

    lines.append("")
    lines.append(
        p.bold(f"VRAM Estimate (KV Cache: {plan.kv_type.upper()}, weights source: {plan.weights_source})")
    )
    if plan.kv_bytes_per_token is None:
        lines.append(
            f"  {p.yellow('note:')} KV cache dimensions missing in header; showing weights + overhead only."
        )
    elif plan.kv_assumed:
        lines.append(
            f"  {p.yellow('note:')} head dimension not set; assumed 128 for KV cache estimate."
        )

    has_check = plan.gpu_vram_check_gb is not None
    header = f"  {'Context':>8}  {'Weights':>9}  {'KV Cache':>9}  {'Overhead':>9}  {'Total':>9}"
    if has_check:
        check_label = f"Check ({plan.gpu_vram_check_gb:g} GB)"
        header += f"  {check_label:>18}"
    lines.append(p.bold(header))
    lines.append("  " + "-" * (len(header) - 2))
    for est in plan.estimates:
        row = (
            f"  {format_ctx(est.ctx):>8}  "
            f"{est.weights_gib:>6.2f} Gi  "
            f"{est.kv_cache_gib:>6.2f} Gi  "
            f"{est.overhead_gib:>6.2f} Gi  "
            f"{est.total_gib:>6.2f} Gi"
        )
        if has_check and est.gpu_check_fits is not None and est.gpu_check_headroom_gib is not None:
            status = p.green("FITS") if est.gpu_check_fits else p.red("OVER")
            sign = "+" if est.gpu_check_headroom_gib >= 0 else ""
            row += f"  {status} ({sign}{est.gpu_check_headroom_gib:.2f} GiB)"
        lines.append(row)

    lines.append("")
    lines.append(p.bold("Fits On GPU Tiers (from evaluated contexts)"))
    for tier in plan.gpu_tiers:
        if tier.fits_model and tier.max_ctx is not None:
            badge = p.green("FITS")
            detail = f"up to {format_ctx(tier.max_ctx)} ctx"
        else:
            badge = p.red("NO  ")
            detail = f"short by {abs(tier.headroom_at_min_ctx_gib):.2f} GiB at min ctx"
        lines.append(
            f"  {tier.vram_gb:>5g} GB  {tier.label:<26}  {badge}  {detail}"
        )

    if verbose:
        lines.append("")
        lines.append(p.bold(f"Raw Metadata ({len(info.metadata)} keys)"))
        for k in sorted(info.metadata):
            v = info.metadata[k]
            if isinstance(v, dict) and v.get("__truncated__"):
                lines.append(
                    f"  {k} = <array len={v['count']} type={v['elem_type']} sample={v['sample'][:4]}>"
                )
            else:
                text_val = repr(v)
                if len(text_val) > 100:
                    text_val = text_val[:97] + "..."
                lines.append(f"  {k} = {text_val}")
        if info.quant_breakdown:
            lines.append("")
            lines.append(p.bold("Tensor Type Breakdown"))
            for tname, count in sorted(
                info.quant_breakdown.items(), key=lambda x: -x[1]
            ):
                lines.append(f"  {tname:<12} {count:,}")

    return "\n".join(lines)


def render_text_compare(
    results: List[Tuple[GGUFModelInfo, VRAMPlan]],
    *,
    color: bool = False,
) -> str:
    p = _Palette(color)
    lines: List[str] = []
    lines.append(p.bold(p.cyan(f"ggufinfo compare ({len(results)} models)")))
    lines.append(p.dim("=" * 72))

    # Determine a representative context length (prefer 8192 if present)
    first_ctxs = [e.ctx for e in results[0][1].estimates]
    target_ctx = 8192 if 8192 in first_ctxs else first_ctxs[0]
    header = (
        f"  {'Model':<28} {'Arch':<9} {'Quant':<8} "
        f"{'Size':>9} {'Ctx':>6} {'KV':>8} {'Total':>9}"
    )
    lines.append(p.bold(header))
    lines.append("  " + "-" * (len(header) - 2))
    for info, plan in results:
        name = (info.model_name or info.filename)[:28]
        est = next(
            (e for e in plan.estimates if e.ctx == target_ctx), plan.estimates[0]
        )
        lines.append(
            f"  {name:<28} {(info.architecture or '?')[:9]:<9} "
            f"{info.quantization[:8]:<8} {format_bytes(info.file_size_bytes):>9} "
            f"{format_ctx(est.ctx):>6} {est.kv_cache_gib:>5.2f} Gi {est.total_gib:>6.2f} Gi"
        )
    return "\n".join(lines)


def render_markdown_single(info: GGUFModelInfo, plan: VRAMPlan) -> str:
    title = info.model_name or info.filename
    lines: List[str] = [
        f"### {title}",
        "",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| File | `{info.filename}` |",
        f"| Source | {'Remote HTTP Range' if info.is_remote else 'Local file'} |",
        f"| Size | {format_bytes(info.file_size_bytes)} |",
        f"| GGUF Version | v{info.version} |",
        f"| Architecture | {info.architecture or 'unknown'} |",
        f"| Quantization | `{info.quantization}` ({info.quantization_source}) |",
        f"| Parameters | {format_params(info.total_params) if info.total_params else (info.size_label or 'unknown')} |",
        f"| Layers / Emb | {info.block_count or '?'} / {info.embedding_length or '?'} |",
        f"| Heads (Q / KV) | {info.head_count or '?'} / {info.head_count_kv or info.head_count or '?'} |",
        f"| Trained Context | {f'{info.context_length:,}' if info.context_length else 'unknown'} |",
        f"| Tensors / KVs | {info.tensor_count:,} / {info.kv_count:,} |",
        "",
        f"#### VRAM Estimate (KV Cache: `{plan.kv_type.upper()}`)",
        "",
    ]

    if plan.gpu_vram_check_gb is not None:
        lines.append(f"| Context | Weights | KV Cache | Overhead | Total | {plan.gpu_vram_check_gb:g} GB Check |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | :--- |")
    else:
        lines.append("| Context | Weights | KV Cache | Overhead | Total |")
        lines.append("| ---: | ---: | ---: | ---: | ---: |")

    for est in plan.estimates:
        row = (
            f"| {format_ctx(est.ctx)} | {est.weights_gib:.2f} GiB | "
            f"{est.kv_cache_gib:.2f} GiB | {est.overhead_gib:.2f} GiB | "
            f"{est.total_gib:.2f} GiB |"
        )
        if plan.gpu_vram_check_gb is not None and est.gpu_check_fits is not None:
            sign = "+" if (est.gpu_check_headroom_gib or 0) >= 0 else ""
            verdict = "FITS" if est.gpu_check_fits else "OVER"
            row += f" {verdict} ({sign}{est.gpu_check_headroom_gib:.2f} GiB) |"
        lines.append(row)

    lines.extend(
        [
            "",
            "| GPU Tier | Hardware | Status | Max Evaluated Context |",
            "| ---: | :--- | :--- | :--- |",
        ]
    )
    for tier in plan.gpu_tiers:
        status = "FITS" if tier.fits_model else "NO"
        ctx_text = f"up to {format_ctx(tier.max_ctx)}" if tier.max_ctx else "-"
        lines.append(f"| {tier.vram_gb:g} GB | {tier.label} | {status} | {ctx_text} |")

    return "\n".join(lines)


def render_markdown_compare(results: List[Tuple[GGUFModelInfo, VRAMPlan]]) -> str:
    first_ctxs = [e.ctx for e in results[0][1].estimates]
    target_ctx = 8192 if 8192 in first_ctxs else first_ctxs[0]
    lines = [
        f"### ggufinfo Comparison ({format_ctx(target_ctx)} context)",
        "",
        "| Model | Arch | Quant | Size | KV Cache | Total VRAM |",
        "| :--- | :--- | :--- | ---: | ---: | ---: |",
    ]
    for info, plan in results:
        name = info.model_name or info.filename
        est = next(
            (e for e in plan.estimates if e.ctx == target_ctx), plan.estimates[0]
        )
        lines.append(
            f"| `{name}` | {info.architecture or '?'} | `{info.quantization}` | "
            f"{format_bytes(info.file_size_bytes)} | {est.kv_cache_gib:.2f} GiB | "
            f"{est.total_gib:.2f} GiB |"
        )
    return "\n".join(lines)
