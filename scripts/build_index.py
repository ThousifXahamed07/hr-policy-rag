"""Chunk and embed the policies. Run after changing data/ or the chunkers."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hrrag.embed import embed_cached
from hrrag.ingest import ROOT, naive_chunks, structured_chunks

out = ROOT / "index"
out.mkdir(exist_ok=True)
for name, chunks in (("naive", naive_chunks()), ("structured", structured_chunks())):
    vecs = embed_cached([c.pop("embed") for c in chunks], ROOT / ".cache" / f"{name}.npz")
    np.save(out / f"{name}.npy", vecs.astype(np.float16))
    (out / f"{name}.json").write_text(json.dumps(chunks, ensure_ascii=False))
    print(name, len(chunks), "chunks")
