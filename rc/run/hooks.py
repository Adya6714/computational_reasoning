"""Capture and patch hooks on the residual stream and on attention and MLP outputs, as context managers.

Sites, by layer index L (0-based, the same index everywhere in rc.run):
  resid  output of decoder layer L (the residual stream after block L); L == -1 is the token embedding
         output, the residual stream before layer 0.
  attn   output of layer L's attention module, before it is added to the residual stream.
  mlp    output of layer L's MLP, before it is added to the residual stream.
GPT-NeoX (Pythia) uses a parallel residual, x + attn(ln1(x)) + mlp(ln2(x)), so there is no residual
site between attention and MLP; Qwen3 is sequential. The three sites above exist in both.

Positions are absolute token indices into the sequence being run. A patch whose positions do not fit
the sequence raises instead of silently doing nothing. Patched values are written in the model dtype;
subspace and random edits are computed in float32 first. Every hook is removed on exit, also on error.

Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from typing import Any

SITES = ("resid", "attn", "mlp")
COMPONENTS = ("attn", "mlp")
N_CONTROL_SEEDS = 20


def _is_library_hook(hook) -> bool:
    """transformers attaches its own output-recording hooks when hidden states are requested."""
    return getattr(hook, "__module__", "").startswith("transformers")


def count_hooks(model) -> int:
    """Number of forward, pre-forward and backward hooks on ``model`` not owned by transformers."""
    n = 0
    for m in model.modules():
        for hooks in (m._forward_hooks, m._forward_pre_hooks, m._backward_hooks):
            n += sum(not _is_library_hook(h) for h in hooks.values())
    return n


def assert_no_hooks(model) -> None:
    """Fail if any rc hook is still attached to ``model``."""
    n = count_hooks(model)
    assert n == 0, f"hook leak: {n} hooks remain attached"


def site_module(loaded, site: str, layer: int):
    """The module whose output is ``site`` at ``layer``."""
    if site == "resid":
        return loaded.embed() if layer == -1 else loaded.layers[layer]
    if site == "attn":
        return loaded.attn(layer)
    if site == "mlp":
        return loaded.mlp(layer)
    raise ValueError(f"unknown site {site!r}; expected one of {SITES}")


def _first(out):
    return out[0] if isinstance(out, tuple) else out


@contextmanager
def _edit_output(module, edit) -> Iterator[None]:
    """Replace a module's (first) output tensor h [B, T, d] with ``edit(h)`` while the context is open."""

    def hook(mod, inp, out):
        new = edit(_first(out))
        return (new, *out[1:]) if isinstance(out, tuple) else new

    handle = module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def _check_positions(h, positions: Sequence[int], dim: int = 1) -> list[int]:
    pos = [int(p) for p in positions]
    T = h.shape[dim]
    if not pos:
        raise ValueError("positions must be non-empty")
    if max(pos) >= T or min(pos) < -T:
        raise IndexError(f"positions {pos} do not fit a sequence of length {T}")
    return pos


def _at_positions(positions: Sequence[int], f):
    """edit(h) that sets h[:, positions] = f(h[:, positions]) in the model dtype, on a copy of h."""

    def edit(h):
        pos = _check_positions(h, positions)
        new = h.clone()
        new[:, pos] = f(h[:, pos]).to(h.dtype)
        return new

    return edit


def _per_row(values, h):
    """Broadcast values [P, d] or [B, P, d] to the batch of ``h`` [B, P, d]."""
    v = values.to(device=h.device)
    if v.dim() == 2:
        v = v.unsqueeze(0).expand(h.shape[0], -1, -1)
    if v.shape != h.shape:
        raise ValueError(f"patch values {tuple(values.shape)} do not match site slice {tuple(h.shape)}")
    return v


def _patch(module, positions, values):
    return _edit_output(module, _at_positions(positions, lambda h: _per_row(values, h).to(h.dtype)))


@contextmanager
def capture(loaded, site: str, layers: Sequence[int], store: dict, positions: Sequence[int] | None = None):
    """Record ``site`` outputs: ``store[(site, L)]`` is a detached CPU copy [B, P or T, d] in the model dtype."""

    def recorder(L):
        def hook(mod, inp, out):
            h = _first(out)
            if positions is not None:
                h = h[:, _check_positions(h, positions)]
            store[(site, L)] = h.detach().to("cpu", copy=True)

        return hook

    with ExitStack() as stack:
        for L in layers:
            handle = site_module(loaded, site, L).register_forward_hook(recorder(L))
            stack.callback(handle.remove)
        yield store


@contextmanager
def capture_attn_rows(loaded, layers: Sequence[int], store: dict, positions: Sequence[int]):
    """Record attention probabilities from query ``positions``: ``store[("attn_rows", L)]`` is [B, H, P, T].

    Needs an attention implementation that returns weights (eager)."""

    def recorder(L):
        def hook(mod, inp, out):
            w = out[1] if isinstance(out, tuple) and len(out) > 1 else None
            if w is None:
                raise RuntimeError("attention weights unavailable; load the model with attn_implementation='eager'")
            store[("attn_rows", L)] = w[:, :, _check_positions(w, positions, dim=2)].detach().to("cpu", copy=True)

        return hook

    with ExitStack() as stack:
        for L in layers:
            handle = loaded.attn(L).register_forward_hook(recorder(L))
            stack.callback(handle.remove)
        yield store


def sham(loaded, site: str, layer: int, positions: Sequence[int]):
    """Attach a patch hook at ``site`` of ``layer`` that writes the positions back unchanged (sham control)."""
    return _edit_output(site_module(loaded, site, layer), _at_positions(positions, lambda h: h))


def patch_resid(loaded, layer: int, positions: Sequence[int], values):
    """Replace the residual stream after ``layer`` (-1: embeddings) at ``positions`` with ``values`` [P|B,P, d]."""
    return _patch(site_module(loaded, "resid", layer), positions, values)


def patch_component(loaded, layer: int, component: str, positions: Sequence[int], values):
    """Replace the attention or MLP output of ``layer`` at ``positions`` with ``values`` [P|B,P, d]."""
    if component not in COMPONENTS:
        raise ValueError(f"component must be one of {COMPONENTS}, got {component!r}")
    return _patch(site_module(loaded, component, layer), positions, values)


def _subspace_swap(h, source, R):
    """h + (source - h) R R^T in float32: the span of R's columns takes source's coordinates."""
    hf = h.float()
    return hf + ((source.float() - hf) @ R) @ R.transpose(-1, -2)


def patch_subspace(loaded, layer: int, positions: Sequence[int], R, source):
    """Interchange the subspace spanned by orthonormal ``R`` [d, k] of the residual after ``layer``.

    At ``positions`` the residual becomes h + (source - h) R R^T. ``source`` is [P|B,P, d]. Gradients flow
    to ``R`` when it requires grad (used by rc.run.das)."""

    def f(h):
        return _subspace_swap(h, _per_row(source, h), R.to(h.device))

    return _edit_output(site_module(loaded, "resid", layer), _at_positions(positions, f))


def random_directions(d: int, n_positions: int, seeds: Sequence[int]):
    """Unit vectors [S, P, d], one Gaussian draw per seed from its own torch.Generator."""
    import torch

    out = []
    for s in seeds:
        g = torch.Generator().manual_seed(int(s))
        u = torch.randn(n_positions, d, generator=g)
        out.append(u / u.norm(dim=-1, keepdim=True))
    return torch.stack(out)


def random_subspaces(d: int, rank: int, seeds: Sequence[int]):
    """Orthonormal bases [S, d, rank], QR of one Gaussian draw per seed."""
    import torch

    out = []
    for s in seeds:
        g = torch.Generator().manual_seed(int(s))
        q, _ = torch.linalg.qr(torch.randn(d, rank, generator=g))
        out.append(q)
    return torch.stack(out)


@contextmanager
def random_control(
    loaded,
    layer: int,
    positions: Sequence[int],
    source,
    n_seeds: int = N_CONTROL_SEEDS,
    seed: int = 0,
    rank: int | None = None,
    site: str = "resid",
) -> Iterator[dict[str, Any]]:
    """Random-control patches for ``n_seeds`` seeds in one batch, at ``site`` of ``layer`` (default: the residual).

    The batch must be ``n_seeds`` equal groups, seed-major: rows [i*m, (i+1)*m) use seed ``seed + i``.
    With ``rank=None`` each row moves by a random direction with the norm of (source - h) at each
    position (a norm-matched random displacement). With ``rank=k`` each row gets a subspace interchange
    from ``source`` through a random orthonormal basis of rank k (the control for patch_subspace).
    Yields ``{"seeds": [...], "draws": tensor}`` so callers can record what was applied."""
    import torch

    seeds = [seed + i for i in range(n_seeds)]
    n_pos = len(list(positions))
    if rank is None:
        draws = random_directions(loaded.d_model, n_pos, seeds)
    else:
        draws = random_subspaces(loaded.d_model, rank, seeds)

    def f(h):
        B = h.shape[0]
        if B % n_seeds:
            raise ValueError(f"batch {B} is not a multiple of n_seeds={n_seeds}")
        m = B // n_seeds
        src = _per_row(source, h).float()
        d = draws.to(h.device).repeat_interleave(m, dim=0)
        hf = h.float()
        if rank is None:
            return hf + d * (src - hf).norm(dim=-1, keepdim=True)
        return hf + torch.einsum("bpd,bdk,bek->bpe", src - hf, d, d)

    with _edit_output(site_module(loaded, site, layer), _at_positions(positions, f)):
        yield {"seeds": seeds, "draws": draws}
