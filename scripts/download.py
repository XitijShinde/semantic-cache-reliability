"""Fetch models (npm tarballs, SHA-256 checked) and datasets (GitHub). No package code is executed."""
import hashlib, io, json, pathlib, tarfile, urllib.request
ROOT = pathlib.Path(__file__).resolve().parents[1]
M, D = ROOT / "models", ROOT / "data"
MODELS = {  # local name: (npm package, version, path of weights, sha256, path of tokenizer)
 "minilm": ("@maycombhq/embed-model", "2.0.0-beta.1", "package/model.onnx", "759c3cd2b7fe7e93933ad23c4c9181b7396442a2ed746ec7c1d46192c469c46e", "package/tokenizer.json"),
 "bge": ("@coree-ai/coree-model-bge-small-en-v1.5", "1.0.2", "package/model/models--Xenova--bge-small-en-v1.5/snapshots/ea104dacec62c0de699686887e3f920caeb4f3e3/onnx/model.onnx", "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35", "package/model/models--Xenova--bge-small-en-v1.5/snapshots/ea104dacec62c0de699686887e3f920caeb4f3e3/tokenizer.json"),
 "me5": ("researchbook-e5-multi", "1.0.0", "package/model_quantized.onnx", "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193", "package/tokenizer.json"),
 "potion": ("@yarflam/potion-base-32m", "1.1.5", "package/models/model.safetensors", "99f6c33204c9231a7391871b7a3c91409b532c8f587a9ea44fc282303d8dec28", "package/models/tokenizer.json"),
 "crossenc": ("kontexta-reranker-model", "1.1.0", "package/models/Xenova/ms-marco-MiniLM-L-6-v2/onnx/model.onnx", "c623d0bcb99f4622beb413eaef00cfbe5db20df9f1dd982da4b4f26022881870", "package/models/Xenova/ms-marco-MiniLM-L-6-v2/tokenizer.json"),
}
GH = "https://raw.githubusercontent.com/"
DATA = {
 "banking_train.csv": GH + "PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv",
 "banking_test.csv": GH + "PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv",
 "clinc_full.json": GH + "clinc/oos-eval/master/data/data_full.json",
 "hwu.csv": GH + "xliuhw/NLU-Evaluation-Data/master/AnnotatedData/NLU-Data-Home-Domain-Annotated-All.csv",
 **{f"hinglish_{s}.tsv": GH + f"google-research-datasets/Hinglish-TOP-Dataset/main/Dataset/Human%20Annotated%20Data/{s}.tsv" for s in ("train", "validation", "test")},
}
def get(u):
    with urllib.request.urlopen(u, timeout=600) as r: return r.read()
def main():
    M.mkdir(exist_ok=True); D.mkdir(exist_ok=True)
    for name, (pkg, ver, w, sha, tok) in MODELS.items():
        out = M / name; ext = pathlib.Path(w).suffix
        if (out / ("model" + ext)).exists(): continue
        meta = json.loads(get(f"https://registry.npmjs.org/{pkg.replace('/', '%2F')}/{ver}"))
        with tarfile.open(fileobj=io.BytesIO(get(meta["dist"]["tarball"]))) as t:
            weights = t.extractfile(w).read(); tokb = t.extractfile(tok).read()
        got = hashlib.sha256(weights).hexdigest()
        assert got == sha, f"{name}: checksum mismatch {got}"
        out.mkdir(exist_ok=True); (out / ("model" + ext)).write_bytes(weights); (out / "tokenizer.json").write_bytes(tokb)
        print("model", name, "ok")
    for f, u in DATA.items():
        if not (D / f).exists(): (D / f).write_bytes(get(u)); print("data", f, "ok")
if __name__ == "__main__": main()
