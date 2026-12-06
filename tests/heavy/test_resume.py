import hashlib, os, tempfile
import torch
from transformers import AutoTokenizer, GPTNeoXConfig, GPTNeoXForCausalLM
from rc.train.sft_resumable import train_resumable

def _h(m):
    return hashlib.sha256(b"".join(v.detach().numpy().tobytes() for _, v in sorted(m.state_dict().items()))).hexdigest()

def _model():
    torch.manual_seed(0)
    cfg = GPTNeoXConfig(vocab_size=50304, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, max_position_embeddings=128)
    return GPTNeoXForCausalLM(cfg)

def test_interrupted_and_resumed_equals_uninterrupted():
    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m-deduped", revision="e93a9faa9c77e5d09219f6c868bfc7a1bd65593c", local_files_only=True)
    ex = [(f"Prompt number {i} about entity E{i % 5}.", f" action {i % 3}\n") for i in range(48)]
    d = tempfile.mkdtemp(); rp = os.path.join(d, "r.pt")
    a = _model(); train_resumable(a, tok, ex, 3, None, epochs=4, save_every=5)
    b = _model(); stopped = train_resumable(b, tok, ex, 3, rp, epochs=4, save_every=5, stop_after=7)   # saved at step 5, killed at 7
    assert stopped == 7
    c = _model(); train_resumable(c, tok, ex, 3, rp, epochs=4, save_every=5)       # fresh process analogue: resume from step 5
    assert _h(a) == _h(c)
