"""Sentence encoders and the cross-encoder, all on CPU."""
import hashlib, os, pathlib
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer
ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"; CACHE.mkdir(exist_ok=True)
NAMES = {"minilm": "all-MiniLM-L6-v2", "bge": "bge-small-en-v1.5", "me5": "multilingual-e5-small", "potion": "potion-base-32M"}
_loaded = {}

def _load(name):
    if name not in _loaded:
        d = ROOT / "models" / name; tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        if name == "potion":
            from safetensors.numpy import load_file
            t = load_file(str(d / "model.safetensors")); tok.no_padding(); tok.no_truncation(); _loaded[name] = (tok, t)
        else:
            pad = tok.token_to_id("<pad>") if name == "me5" else 0
            tok.enable_truncation(128); tok.enable_padding(pad_id=pad, pad_token="<pad>" if name == "me5" else "[PAD]")
            o = ort.SessionOptions(); o.log_severity_level = 3; o.intra_op_num_threads = int(os.environ.get("SCR_THREADS", 0))
            _loaded[name] = (tok, ort.InferenceSession(str(d / "model.onnx"), o, providers=["CPUExecutionProvider"]))
    return _loaded[name]

def _feed(sess, enc):
    f = {"input_ids": np.array([e.ids for e in enc], np.int64), "attention_mask": np.array([e.attention_mask for e in enc], np.int64),
         "token_type_ids": np.array([e.type_ids for e in enc], np.int64)}
    want = {i.name for i in sess.get_inputs()}
    return {k: v for k, v in f.items() if k in want}

def embed(name, texts, batch=64, cache=True):
    """L2-normalised embeddings. e5 gets its 'query: ' prefix, bge uses the CLS token, MiniLM and e5 use mean pooling."""
    texts = [str(t) for t in texts]
    key = CACHE / f"{name}_{hashlib.sha1(chr(0).join(texts).encode()).hexdigest()[:16]}.npy"
    if cache and key.exists(): return np.load(key)
    tok, m = _load(name); out = np.zeros((len(texts), 512 if name == "potion" else 384), np.float32)
    if name == "potion":
        E = m["embeddings"]; w = m.get("weights"); mp = m.get("mapping"); unk = tok.token_to_id("[UNK]")
        for i, e in enumerate(tok.encode_batch(texts, add_special_tokens=False)):
            ids = np.array([t for t in e.ids if t != unk], int)
            if len(ids) == 0: continue
            v = E[mp[ids] if mp is not None else ids]
            if w is not None: v = v * np.asarray(w)[ids][:, None]
            out[i] = v.mean(0)
    else:
        order = np.argsort([len(t) for t in texts])
        for s in range(0, len(texts), batch):
            idx = order[s:s + batch]; enc = tok.encode_batch([("query: " if name == "me5" else "") + texts[i] for i in idx])
            f = _feed(m, enc); h = m.run(None, f)[0]
            if name == "bge": v = h[:, 0]
            else:
                a = f["attention_mask"][..., None]; v = (h * a).sum(1) / a.sum(1)
            out[idx] = v
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    if cache: np.save(key, out)
    return out

def cross_score(pairs, batch=64):
    """Relevance score of ms-marco-MiniLM-L-6-v2 for (query, cached query) pairs."""
    tok, m = _load("crossenc"); out = np.zeros(len(pairs), np.float32); order = np.argsort([len(a) + len(b) for a, b in pairs])
    for s in range(0, len(pairs), batch):
        idx = order[s:s + batch]; out[idx] = m.run(None, _feed(m, tok.encode_batch([tuple(pairs[i]) for i in idx])))[0][:, 0]
    return out
