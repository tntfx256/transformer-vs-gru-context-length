"""Download WikiText-103 (raw) and encode it with a byte-level BPE vocabulary of 9,998 entries.

The tokenizer is trained on the training split only. Each non-empty line ends with an
end-of-line token, as in the word-level corpora. Output: data/wt103_bpe/{train,valid,test}.npy
(uint16 token ids), tokenizer.json and meta.json (sizes and SHA-256 of the source files).
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import urllib.request

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

PROJECT = pathlib.Path(__file__).resolve().parents[1]
RAW = PROJECT / "data" / "wt103_raw"
OUT = PROJECT / "data" / "wt103_bpe"
BASE = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/"
FILES = {
    "train": ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"],
    "valid": ["validation-00000-of-00001.parquet"],
    "test": ["test-00000-of-00001.parquet"],
}
VOCAB = 9998
EOL = "<eol>"


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lines(split: str) -> list[str]:
    out = []
    for name in FILES[split]:
        for t in pq.read_table(RAW / name, columns=["text"]).column("text").to_pylist():
            t = t.strip()
            if t:
                out.append(t)
    return out


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for names in FILES.values():
        for name in names:
            if not (RAW / name).exists():
                print("downloading", name, flush=True)
                urllib.request.urlretrieve(BASE + name, RAW / name)
    text = {s: lines(s) for s in FILES}

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=["<unk>", EOL],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(text["train"], trainer=trainer, length=len(text["train"]))
    tok.save(str(OUT / "tokenizer.json"))
    eol = tok.token_to_id(EOL)

    sizes = {}
    for split, ls in text.items():
        ids = []
        for enc in tok.encode_batch(ls):
            ids.extend(enc.ids)
            ids.append(eol)
        arr = np.asarray(ids, dtype=np.uint16)
        np.save(OUT / f"{split}.npy", arr)
        sizes[split] = int(arr.size)
        print(split, arr.size, "tokens", flush=True)

    meta = {
        "source": BASE,
        "sha256": {n: sha256(RAW / n) for names in FILES.values() for n in names},
        "vocab_size": tok.get_vocab_size(),
        "tokenizer": "byte-level BPE (HuggingFace tokenizers), trained on the training split",
        "tokens": sizes,
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
