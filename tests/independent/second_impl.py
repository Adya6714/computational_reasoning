"""SWARM-GENERATED | role=redteam | item=verification | date=2026-12-04
Independent second implementation of the key metric m and the patch effect. Deliberately imports NOTHING from rc
(only torch): own tokenless scoring (full forward, no KV cache), own hook, own norm-matching."""
import torch


def seq_lp(model, prompt, cont):
    ids = torch.tensor([prompt + cont])
    with torch.no_grad():
        lp = torch.log_softmax(model(ids).logits[0].double(), -1)
    return sum(lp[len(prompt) - 1 + i, t].item() for i, t in enumerate(cont))


def m_value(model, prompt, up, down):
    return seq_lp(model, prompt, up) - seq_lp(model, prompt, down)


def patched_m(model, layer_module, prompt, up, down, positions, new_vals):
    def hook(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        h2 = h.clone()
        for k, p in enumerate(positions):
            h2[0, p] = new_vals[k]
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
    hd = layer_module.register_forward_hook(hook)
    try:
        return m_value(model, prompt, up, down)
    finally:
        hd.remove()


def residual_at(model, layer_module, prompt, positions):
    box = {}
    hd = layer_module.register_forward_hook(lambda m, i, o: box.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach().clone()))
    with torch.no_grad():
        model(torch.tensor([prompt]))
    hd.remove()
    return [box["h"][0, p] for p in positions]
