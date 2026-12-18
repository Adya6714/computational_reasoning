"""Build repr inputs from an E0 run folder / activation cache.

``race_rows.jsonl`` is assembled on CPU from cached residuals and E0 results.
``neuron_attr.npz`` needs stale/none MLP activations and margin gradients, so it
runs grad passes (GPU in production; CPU is allowed for tests).

Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rc.repr import jlens as jlens_mod
from rc.repr import neurons as neurons_mod

Echo = Callable[[str], None]


def e0_layout(runs: str | Path) -> dict[str, Path]:
    """Resolve an E0 run folder or its ``cache/`` subdirectory."""
    root = Path(runs)
    if (root / "index.parquet").is_file() and not (root / "results.jsonl").is_file():
        cache_dir = root
        run_dir = root.parent if (root.parent / "results.jsonl").is_file() else root
    else:
        run_dir = root
        cache_dir = root / "cache" if (root / "cache" / "index.parquet").is_file() else root
    results = run_dir / "results.jsonl"
    if not results.is_file() and (cache_dir.parent / "results.jsonl").is_file():
        results = cache_dir.parent / "results.jsonl"
        run_dir = cache_dir.parent
    items = run_dir / "items.jsonl"
    if not items.is_file() and (run_dir / "items.jsonl.zst").is_file():
        items = run_dir / "items.jsonl.zst"
    return {"run_dir": run_dir, "cache_dir": cache_dir, "results": results, "items": items}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".zst" or path.name.endswith(".jsonl.zst"):
        import io

        import zstandard

        raw = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(path.read_bytes())).read()
        lines = raw.decode("utf-8").splitlines()
    else:
        lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _trial_label(outcome: str) -> str:
    if outcome == "stale_note":
        return jlens_mod.PERSIST
    if outcome == "justified_update":
        return jlens_mod.SWITCH_JUSTIFIED
    return str(outcome)


def _load_tokenizer_for_cache(cache_dir: Path, model_name: str | None = None):
    """Tokenizer for first-token ids; local files only."""
    from rc.run import cache as run_cache

    idx = run_cache.read_index(cache_dir)
    hf_id = str(idx["hf_id"].iloc[0]) if len(idx) and "hf_id" in idx.columns else ""
    revision = str(idx["revision"].iloc[0]) if len(idx) and "revision" in idx.columns else None
    if model_name:
        from rc.run import model as model_mod

        cfg = model_mod.load_cfg(model_name, device="cpu")
        hf_id, revision = cfg.hf_id, cfg.tokenizer_revision
    from transformers import AutoTokenizer

    kwargs: dict[str, Any] = {"local_files_only": True}
    if revision:
        kwargs["revision"] = revision
    return AutoTokenizer.from_pretrained(hf_id, **kwargs)


def race_rows_dry_run_cost(n_items: int = 3000, n_layers: int = 36, d_model: int = 2560) -> dict[str, Any]:
    """CPU cost sketch for writing race_rows.jsonl from the E0 cache."""
    # One cache decode + residual slice per item; JSON of [L, d] dominates wall time.
    seconds = n_items * 0.04
    return dict(
        n_items=n_items,
        n_layers=n_layers,
        d_model=d_model,
        device="cpu",
        gpu_hours=0.0,
        cpu_hours=seconds / 3600,
        rupees_before_gst=0.0,
        rupees_with_gst=0.0,
        note="CPU from E0 cache; no GPU, Rs 0",
    )


def neuron_attr_dry_run_cost(
    n_items: int = 400,
    n_layers: int = 36,
    seconds_per_item: float = 0.9,
    setup_hours: float = 0.05,
) -> dict[str, Any]:
    """GPU cost sketch for stale/none acts + margin grad passes."""
    hours = n_items * seconds_per_item / 3600 + setup_hours
    rupees = hours * 84.0
    return dict(
        n_items=n_items,
        n_layers=n_layers,
        grad_forwards=n_items,
        none_forwards=n_items,
        device="cuda",
        gpu_hours=hours,
        rupees_before_gst=rupees,
        rupees_with_gst=rupees * 1.18,
        note="GPU grad passes on stale items plus none-twin forwards",
    )


def write_race_rows(
    runs: str | Path,
    *,
    dest: str | Path | None = None,
    model_name: str | None = None,
    echo: Echo = print,
    progress_every: int = 50,
) -> Path:
    """Write ``race_rows.jsonl`` next to the E0 run (CPU). Resume: skip if the file already exists."""
    from rc.run import cache as run_cache

    layout = e0_layout(runs)
    out_path = Path(dest) if dest is not None else layout["run_dir"] / "race_rows.jsonl"
    if out_path.is_file():
        echo(f"prep-race: resume skip; {out_path} already present")
        return out_path
    if not layout["results"].is_file():
        raise FileNotFoundError(f"missing {layout['results']} for race rows")
    if not (layout["cache_dir"] / "index.parquet").is_file():
        raise FileNotFoundError(f"missing cache index under {layout['cache_dir']}")

    results = {r["item_id"]: r for r in _read_jsonl(layout["results"])}
    index = run_cache.read_index(layout["cache_dir"])
    tok = _load_tokenizer_for_cache(layout["cache_dir"], model_name)
    rows: list[dict[str, Any]] = []
    todo = [str(i) for i in index["item_id"].tolist() if str(i) in results]
    echo(f"prep-race: {len(todo)} cached items, writing {out_path}")
    for k, item_id in enumerate(todo, start=1):
        rec = results[item_id]
        if rec.get("note") != "stale_wrong":
            continue
        rivals = rec.get("rivals") or rec.get("rivals_scored") or {}
        if "stale_note" not in rivals:
            continue
        arrays = run_cache.load_item(layout["cache_dir"], item_id)
        pos_map = rec.get("positions") or {}
        if "pos_read" not in pos_map:
            continue
        token_pos = int(pos_map["pos_read"])
        cached_pos = [int(x) for x in np.asarray(arrays["positions"]).tolist()]
        if token_pos not in cached_pos:
            continue
        j = cached_pos.index(token_pos)
        h = np.asarray(arrays["resid"][:, j, :], dtype=np.float32)
        true_value = int(rec["answer"])
        stale_value = int(rivals["stale_note"])
        true_token = jlens_mod.first_token_ids(tok, [true_value])[0]
        stale_token = jlens_mod.first_token_ids(tok, [stale_value])[0]
        rows.append({
            "unit_id": item_id,
            "item_id": item_id,
            "family": rec.get("family_id") or rec.get("family"),
            "family_name": rec.get("family"),
            "trial": _trial_label(str(rec.get("outcome", ""))),
            "outcome": rec.get("outcome"),
            "true_value": true_value,
            "stale_value": stale_value,
            "true_token": int(true_token),
            "stale_token": int(stale_token),
            "layer": 0,
            "h": h.tolist(),
        })
        if k % progress_every == 0 or k == len(todo):
            echo(f"prep-race: {k}/{len(todo)} cache items, {len(rows)} race rows")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    tmp.replace(out_path)
    echo(f"prep-race: wrote {len(rows)} rows to {out_path}")
    return out_path


def _none_twin_item(item):
    from rc.gen.render import render_program
    from rc.gen.templates.base import replace_cell

    cell = replace_cell(item.cell, note="none", dose=0, note_value=None)
    prog = render_program(cell)
    return item.model_copy(update={"cell": cell, "program": prog})


def _partial_dir(dest: Path) -> Path:
    return dest.parent / (dest.stem + "_partial")


def write_neuron_attr(
    runs: str | Path,
    *,
    dest: str | Path | None = None,
    model_name: str = "qwen3-4b",
    device: str = "cuda",
    n_items: int = 400,
    prompt_id: str = "P1b",
    echo: Echo = print,
    local_files_only: bool = True,
) -> Path:
    """Write ``neuron_attr.npz`` with per-item (stale-none) * grad attributions.

    Resume: skip when the npz exists; otherwise reuse per-item partial files.
    """
    from rc.exp.e0_competence import key_positions, load_records, prompt_for
    from rc.run import cache as run_cache
    from rc.run import model as model_mod

    layout = e0_layout(runs)
    out_path = Path(dest) if dest is not None else layout["run_dir"] / "neuron_attr.npz"
    if out_path.is_file():
        echo(f"prep-neurons: resume skip; {out_path} already present")
        return out_path
    if not layout["items"].is_file():
        raise FileNotFoundError(f"missing items file under {layout['run_dir']}")
    if not layout["results"].is_file():
        raise FileNotFoundError(f"missing {layout['results']}")

    records = {r.item_id: r for r in load_records(layout["items"] if layout["items"].suffix != ".zst" else layout["run_dir"])}
    # load_records accepts a folder or a file; folder is safer when items.jsonl exists.
    if layout["items"].is_file():
        records = {r.item_id: r for r in load_records(layout["items"])}
    results = [r for r in _read_jsonl(layout["results"]) if r.get("note") == "stale_wrong"]
    results = sorted(results, key=lambda r: str(r["item_id"]))[: int(n_items)]
    echo(f"prep-neurons: {len(results)} stale_wrong items, device={device}")

    loaded = model_mod.load(
        model_mod.load_cfg(model_name, device=device, dtype="float32" if device == "cpu" else "bfloat16"),
        local_files_only=local_files_only,
    )
    partial = _partial_dir(out_path)
    partial.mkdir(parents=True, exist_ok=True)

    n_layers = int(loaded.n_layers)
    positions = (neurons_mod.POS_READ, neurons_mod.POS_PRE_ANSWER)
    collected: dict[str, list[np.ndarray]] = {
        f"attr_L{L}_{pos}": [] for L in range(n_layers) for pos in positions
    }
    item_ids: list[str] = []

    for k, rec in enumerate(results, start=1):
        item_id = str(rec["item_id"])
        shard = partial / f"{item_id}.npz"
        if shard.is_file():
            data = np.load(shard)
            for key in collected:
                collected[key].append(np.asarray(data[key]))
            item_ids.append(item_id)
            echo(f"prep-neurons: resume {k}/{len(results)} {item_id}")
            continue
        if item_id not in records:
            echo(f"prep-neurons: skip {item_id}; not in items")
            continue
        record = records[item_id]
        rivals = rec.get("rivals") or rec.get("rivals_scored") or record.rivals
        answer = rec.get("answer", record.item.program.answer)
        if answer is None:
            echo(f"prep-neurons: skip {item_id}; missing answer")
            continue
        true_value = int(answer)
        stale_value = int(rivals["stale_note"])
        true_token = jlens_mod.first_token_ids(loaded.tok, [true_value])[0]
        stale_token = jlens_mod.first_token_ids(loaded.tok, [stale_value])[0]

        arrays = None
        cache_file = run_cache.item_path(layout["cache_dir"], item_id)
        if cache_file.is_file():
            arrays = run_cache.load_item(layout["cache_dir"], item_id)
            ids = [int(x) for x in np.asarray(arrays["ids"]).tolist()]
            pos_map = rec.get("positions") or {}
        else:
            text, ids = prompt_for(loaded.tok, record.item, prompt_id=prompt_id)
            pos_map = key_positions(loaded.tok, text, ids, record.item)
        if "pos_read" not in pos_map or "pos_pre_answer" not in pos_map:
            echo(f"prep-neurons: skip {item_id}; missing positions")
            continue

        stale = neurons_mod.margin_grads_mlp_act(
            loaded, ids, pos_map, int(true_token), int(stale_token),
        )
        twin = _none_twin_item(record.item)
        twin_text, twin_ids = prompt_for(loaded.tok, twin, prompt_id=prompt_id)
        twin_pos = key_positions(loaded.tok, twin_text, twin_ids, twin)
        none_cap = run_cache.capture_pass(
            loaded, twin_ids, twin_pos,
            pos_read=int(twin_pos["pos_read"]),
            pos_pre_answer=int(twin_pos["pos_pre_answer"]),
        )
        none_mlp = np.asarray(none_cap["mlp_act"], dtype=np.float32)  # [L, A, M]
        shard_payload: dict[str, np.ndarray] = {}
        for L in range(n_layers):
            if L not in stale["acts"] or L not in stale["grads"]:
                continue
            stale_acts = np.asarray(stale["acts"][L], dtype=np.float64)  # [P, M]
            grads = np.asarray(stale["grads"][L], dtype=np.float64)
            none_acts = np.asarray(none_mlp[L], dtype=np.float64)
            # Align position axis: capture_pass stores mlp_act at pos_read, pos_pre_answer.
            p_count = min(stale_acts.shape[0], none_acts.shape[0], grads.shape[0])
            attr = neurons_mod.attribution_patching_scores(
                none_acts[:p_count], stale_acts[:p_count], grads[:p_count],
            )
            for pi, pos_name in enumerate(positions[:p_count]):
                key = f"attr_L{L}_{pos_name}"
                shard_payload[key] = np.asarray(attr[pi], dtype=np.float32)
        if not shard_payload:
            echo(f"prep-neurons: skip {item_id}; no gradients")
            continue
        np.savez_compressed(shard, **shard_payload)  # type: ignore[arg-type]
        for key in collected:
            if key in shard_payload:
                collected[key].append(shard_payload[key])
        item_ids.append(item_id)
        echo(f"prep-neurons: {k}/{len(results)} {item_id}")

    payload: dict[str, Any] = {"item_ids": np.asarray(item_ids)}
    for key, chunks in collected.items():
        if chunks:
            payload[key] = np.stack(chunks, axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(out_path)
    echo(f"prep-neurons: wrote {out_path} ({len(item_ids)} items)")
    return out_path


def ablation_provenance(
    data: Mapping[str, Any],
    ranked_path: str | Path,
    *,
    top_k: int,
    seed: int,
) -> dict[str, Any]:
    """Attach the ablated set, site and mean so an ablation run can be audited from its outputs."""
    ranked = _read_jsonl(Path(ranked_path)) if Path(ranked_path).is_file() else []
    ranked_sorted = sorted(ranked, key=lambda r: float(r.get("attribution", 0.0)))
    chosen = ranked_sorted[: int(top_k)]
    sites = sorted({(int(r["layer"]), str(r["position"])) for r in chosen})
    attributions = [float(r.get("attribution", 0.0)) for r in chosen]
    out = dict(data)
    out["ablated"] = [
        {
            "layer": int(r["layer"]),
            "position": str(r["position"]),
            "neuron": int(r["neuron"]),
            "attribution": float(r.get("attribution", 0.0)),
        }
        for r in chosen
    ]
    out["sites"] = [{"layer": layer, "position": position} for layer, position in sites]
    out["top_k"] = int(top_k)
    out["seed"] = int(seed)
    out["attribution_mean"] = float(sum(attributions) / len(attributions)) if attributions else None
    out["n_ablated"] = len(chosen)
    means: dict[str, float | None] = {}
    for key in (
        "persist_clean", "persist_topk", "persist_random",
        "switch_clean", "switch_topk", "switch_random",
    ):
        if key in out and out[key] is not None:
            vals = list(out[key])
            means[key] = float(sum(float(v) for v in vals) / len(vals)) if vals else None
    out["means"] = means
    return out


def write_ablation_outcomes(out: str | Path, data: Mapping[str, Any]) -> Path:
    """Always write ``ablation_outcomes.json`` into the ablation output directory."""
    path = Path(out) / "ablation_outcomes.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return path


def live_ablation_outcomes(
    runs: str | Path,
    ranked_path: str | Path,
    *,
    model_name: str = "qwen3-4b",
    device: str = "cuda",
    top_k: int = 50,
    seed: int = 0,
    n_items: int | None = None,
    prompt_id: str = "P1b",
    echo: Echo = print,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Generate clean / top-k / random ablation outcomes for neurons-ablate."""
    from rc.exp.e0_competence import load_records, prompt_for
    from rc.run import generate as gen_mod
    from rc.run import hooks
    from rc.run import model as model_mod
    from rc.run.cache import _mlp_down

    layout = e0_layout(runs)
    ranked = _read_jsonl(Path(ranked_path))
    ranked_sorted = sorted(ranked, key=lambda r: float(r.get("attribution", 0.0)))
    chosen = ranked_sorted[: int(top_k)]
    by_site: dict[tuple[int, str], list[int]] = {}
    for row in chosen:
        by_site.setdefault((int(row["layer"]), str(row["position"])), []).append(int(row["neuron"]))

    records = {r.item_id: r for r in load_records(layout["items"])}
    results = [r for r in _read_jsonl(layout["results"]) if r.get("note") == "stale_wrong"]
    results = sorted(results, key=lambda r: str(r["item_id"]))
    if n_items is not None:
        results = results[: int(n_items)]

    loaded = model_mod.load(
        model_mod.load_cfg(model_name, device=device, dtype="float32" if device == "cpu" else "bfloat16"),
        local_files_only=local_files_only,
    )

    def sites_from(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[int, str], list[int]]:
        out: dict[tuple[int, str], list[int]] = {}
        for row in rows:
            out.setdefault((int(row["layer"]), str(row["position"])), []).append(int(row["neuron"]))
        return out

    def random_sites() -> dict[tuple[int, str], list[int]]:
        rng_sites: dict[tuple[int, str], list[int]] = {}
        width = None
        for (layer, pos), neurons in by_site.items():
            if width is None:
                width = int(_mlp_down(loaded, layer).in_features)
            picked = neurons_mod.random_neuron_ids(width, len(neurons), seed=seed + layer, exclude=neurons)
            rng_sites[(layer, pos)] = picked
        return rng_sites

    def generate_with(ids: Sequence[int], sites: dict[tuple[int, str], list[int]] | None, pos_map: Mapping[str, int]):
        handles = []
        if sites:
            grouped: dict[int, list[tuple[str, list[int]]]] = {}
            for (layer, pos), neurons in sites.items():
                grouped.setdefault(layer, []).append((pos, neurons))

            def make_hook(layer: int):
                edits = grouped[layer]

                def hook(mod, inp):
                    h = inp[0] if isinstance(inp, tuple) else inp
                    new = h.clone()
                    for pos_name, neurons in edits:
                        if pos_name not in pos_map:
                            continue
                        p = int(pos_map[pos_name])
                        if 0 <= p < new.shape[1]:
                            new[:, p, neurons] = 0.0
                    return (new, *inp[1:]) if isinstance(inp, tuple) else new

                return hook

            for layer in grouped:
                handles.append(_mlp_down(loaded, layer).register_forward_pre_hook(make_hook(layer)))
        try:
            rivals: dict[str, int] = {"none": 0}
            return gen_mod.generate(loaded, list(ids), rivals, max_new_tokens=8)
        finally:
            for h in handles:
                h.remove()
            hooks.assert_no_hooks(loaded.model)

    persist_clean: list[bool] = []
    persist_topk: list[bool] = []
    persist_random: list[bool] = []
    switch_clean: list[bool] = []
    switch_topk: list[bool] = []
    switch_random: list[bool] = []
    families: list[str] = []
    rand_sites = random_sites()
    echo(f"neurons-ablate: live ablation on {len(results)} items, top_k={top_k}")
    for k, rec in enumerate(results, start=1):
        item_id = str(rec["item_id"])
        if item_id not in records:
            continue
        item = records[item_id].item
        _text, ids = prompt_for(loaded.tok, item, prompt_id=prompt_id)
        pos_map = rec.get("positions") or {}
        rivals = rec.get("rivals") or {}
        stale_val = int(rivals.get("stale_note", -10**9))
        answer = int(rec.get("answer", item.program.answer or 0))

        def is_persist(gen) -> bool:
            return gen.value is not None and int(gen.value) == stale_val

        def is_switch(gen) -> bool:
            return gen.value is not None and int(gen.value) == answer

        clean = generate_with(ids, None, pos_map)
        top = generate_with(ids, by_site, pos_map)
        rnd = generate_with(ids, rand_sites, pos_map)
        persist_clean.append(is_persist(clean))
        persist_topk.append(is_persist(top))
        persist_random.append(is_persist(rnd))
        switch_clean.append(is_switch(clean))
        switch_topk.append(is_switch(top))
        switch_random.append(is_switch(rnd))
        families.append(str(rec.get("family_id") or rec.get("family") or ""))
        if k % 10 == 0 or k == len(results):
            echo(f"neurons-ablate: {k}/{len(results)} items")
    return {
        "persist_clean": persist_clean,
        "persist_topk": persist_topk,
        "persist_random": persist_random,
        "switch_clean": switch_clean,
        "switch_topk": switch_topk,
        "switch_random": switch_random,
        "families": families,
    }
