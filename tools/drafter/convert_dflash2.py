#!/usr/bin/env python3
"""Convert the RadixArk DFlash2 drafter between the serving format vLLM loads and SpecForge's canonical format.

  import  serving dir (config.json "specforge_artifact": {"format": "sglang"}, flat names fc.*, layers.*, ...)
          -> canonical SpecForge draft dir (model_type specforge_draft; backbone.layers.*, fusion.*, ...).
          SpecForge refuses serving artifacts as training input ("SGLang artifacts are serving-only"), so this
          strips the serving-only fields after checking each holds exactly the value SpecForge's own SGLang
          exporter writes back, then runs SpecForge's historical-checkpoint converter
          (scripts/convert_legacy_checkpoint.py) on the result. Weights keep their bytes; only names change.
  export  canonical dir or training run/checkpoint -> serving dir, via SpecForge's exporter (--converter sglang),
          i.e. what `specforge export --converter sglang` writes, with config.json conformed to the reference
          artifact (--like, default the RadixArk dir): drops the exporter's extra "quantization_config": null and
          keeps the reference key order, so the file is byte-identical when nothing else changed.
  verify  compare two serving dirs: config.json (parsed, and key order) and every tensor (name, dtype, shape,
          bytes). Exit 1 on any difference.
  roundtrip  import + export + verify against the source, in a scratch dir.

The trainer must run from the SpecForge venv: ~/ai/drafter-env/.venv/bin/python tools/drafter/convert_dflash2.py ...

usage: convert_dflash2.py import  --src ~/ai/models/qwen4-35b-a3b-dflash2 --out DIR [--target TARGET_DIR]
       convert_dflash2.py export  --ckpt CANONICAL_OR_RUN_DIR --out DIR [--like REFERENCE_SERVING_DIR]
       convert_dflash2.py verify  A_DIR B_DIR
       convert_dflash2.py roundtrip --src ~/ai/models/qwen4-35b-a3b-dflash2 --work DIR
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

HOME = os.path.expanduser("~")
SPECFORGE = os.environ.get("SPECFORGE_DIR", f"{HOME}/ai/drafter-env/SpecForge")
DEFAULT_TARGET = f"{HOME}/ai/models/qwen4-35b-a3b-w4a16-fp8ple"

# Serving-only fields of the SGLang DFlash2 config that SpecForge's legacy reader does not accept, with the value
# SpecForge's SGLang exporter (specforge/checkpoint/formats/sglang/converters.py, pinned SGLang c19e9c7d) emits.
# Stripping is lossless only if the source holds exactly these values; anything else aborts the import.
SERVING_ONLY_TOP = {
    "use_gemma_norm": False,
    "rope_is_neox_style": True,
    "is_neox_style": True,
    "attention_sink_bias": False,
    "has_embed_tokens": False,
    "quantization_config": None,
    "num_target_layers": None,
}
SERVING_ONLY_DFLASH = {
    "num_target_layers": None,
    "mask_token": "<|MASK|>",
    "attention_sink_bias": False,
    "attention_value_scale": None,
}


def _specforge_path():
    for p in (SPECFORGE, os.path.join(SPECFORGE, "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)


def legacy_payload(cfg):
    cfg = dict(cfg)
    art = cfg.pop("specforge_artifact", None)
    if art is not None and art.get("format") != "sglang":
        raise ValueError(f"unexpected artifact metadata {art}")
    for k, v in SERVING_ONLY_TOP.items():
        if k in cfg and cfg.pop(k) != v:
            raise ValueError(f"{k}={cfg.get(k)!r}: not the value the SGLang export writes ({v!r}); refusing")
    dfc = dict(cfg.get("dflash_config") or {})
    for k, v in SERVING_ONLY_DFLASH.items():
        if k in dfc and dfc.pop(k) != v:
            raise ValueError(f"dflash_config.{k} != {v!r}; refusing")
    cfg["dflash_config"] = dfc
    for k in ("rope_scaling", "rope_parameters"):  # the exporter adds use_fope=False to default RoPE
        if isinstance(cfg.get(k), dict) and "use_fope" in cfg[k]:
            rope = dict(cfg[k])
            if rope.pop("use_fope") is not False or rope.get("rope_type") != "default":
                raise ValueError(f"{k}.use_fope set on a non-default RoPE; refusing")
            cfg[k] = rope
    return cfg, art


def cmd_import(src, out, target):
    _specforge_path()
    from convert_legacy_checkpoint import convert_checkpoint

    src = Path(src).expanduser().resolve()
    cfg = json.loads((src / "config.json").read_text())
    payload, art = legacy_payload(cfg)
    with tempfile.TemporaryDirectory(prefix="dflash2-legacy-", dir=Path(out).expanduser().resolve().parent) as tmp:
        tmp = Path(tmp)
        (tmp / "config.json").write_text(json.dumps(payload, indent=2) + "\n")
        for f in src.iterdir():
            if f.name.endswith(".safetensors") or f.name == "model.safetensors.index.json":
                os.symlink(f, tmp / f.name)
        convert_checkpoint(str(tmp), str(Path(out).expanduser()), target_model=target)
    print(f"canonical draft written to {out} (source artifact: {art})")


def conform_config(out, like):
    """Make config.json byte-compatible with the reference artifact vLLM already serves: SpecForge's exporter
    adds "quantization_config": null, which the RadixArk artifact omits (vLLM reads absent and null alike), and
    the key order follows the reference. Any other difference is left in place for `verify` to report."""
    path = Path(out) / "config.json"
    cfg = json.loads(path.read_text())
    ref = json.loads((Path(like) / "config.json").read_text())
    for k in [k for k in cfg if k not in ref and cfg[k] is None]:
        del cfg[k]
    ordered = {k: cfg[k] for k in ref if k in cfg} | {k: v for k, v in cfg.items() if k not in ref}
    path.write_text(json.dumps(ordered, indent=2) + "\n")


def cmd_export(ckpt, out, target=None, like=None):
    _specforge_path()
    from specforge.export.model import export_draft

    export_draft(ckpt, out, converter="sglang", target_model=target)
    if like:
        conform_config(out, like)
    for f in Path(out).iterdir():  # SpecForge stages through mkdtemp + safetensors: 0600 files, 0700 dir
        f.chmod(0o644)
    Path(out).chmod(0o755)
    print(f"serving dir written to {out}")


def cmd_verify(a, b):
    from safetensors import safe_open

    ok = True
    ca = json.loads((Path(a) / "config.json").read_text())
    cb = json.loads((Path(b) / "config.json").read_text())
    if ca != cb:
        ok = False
        for k in sorted(set(ca) | set(cb)):
            if ca.get(k, "<absent>") != cb.get(k, "<absent>"):
                print(f"config {k}: {ca.get(k, '<absent>')!r} != {cb.get(k, '<absent>')!r}")
    elif list(ca) != list(cb):
        print("config.json: same content, different key order (JSON-equal; loaders do not care)")
    else:
        print("config.json: identical (content and key order)")

    def index(d):
        res = {}
        for f in sorted(Path(d).glob("*.safetensors")):
            with safe_open(str(f), framework="pt") as fh:
                meta = fh.metadata()
                for k in fh.keys():
                    res[k] = (f, meta)
        return res

    ia, ib = index(a), index(b)
    if set(ia) != set(ib):
        ok = False
        print("tensor names differ:", sorted(set(ia) ^ set(ib))[:10])
    n = nbytes = 0
    digest_a, digest_b = hashlib.sha256(), hashlib.sha256()
    for k in sorted(set(ia) & set(ib)):
        with safe_open(str(ia[k][0]), framework="pt") as fa, safe_open(str(ib[k][0]), framework="pt") as fb:
            ta, tb = fa.get_tensor(k), fb.get_tensor(k)
        if ta.dtype != tb.dtype or ta.shape != tb.shape:
            ok = False
            print(f"{k}: {ta.dtype}{tuple(ta.shape)} != {tb.dtype}{tuple(tb.shape)}")
            continue
        ba = ta.contiguous().view(-1).view(dtype=__import__("torch").uint8).numpy().tobytes()
        bb = tb.contiguous().view(-1).view(dtype=__import__("torch").uint8).numpy().tobytes()
        digest_a.update(k.encode() + ba)
        digest_b.update(k.encode() + bb)
        if ba != bb:
            ok = False
            print(f"{k}: bytes differ")
        n += 1
        nbytes += len(ba)
    meta_a = {m.get("format") if m else None for _, m in ia.values()}
    meta_b = {m.get("format") if m else None for _, m in ib.values()}
    if meta_a != meta_b:
        print(f"note: safetensors header metadata differs: {meta_a} vs {meta_b}")
    print(f"tensors compared: {n}, {nbytes / 1e6:.1f} MB, sha256 {digest_a.hexdigest()[:16]} vs "
          f"{digest_b.hexdigest()[:16]}: {'bit-identical' if ok else 'DIFFERENT'}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("import")
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--target", default=DEFAULT_TARGET)
    p = sub.add_parser("export")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--like", default=f"{HOME}/ai/models/qwen4-35b-a3b-dflash2",
                   help="reference serving dir whose config.json layout to keep ('' = SpecForge's raw output)")
    p = sub.add_parser("verify")
    p.add_argument("a")
    p.add_argument("b")
    p = sub.add_parser("roundtrip")
    p.add_argument("--src", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--target", default=DEFAULT_TARGET)
    a = ap.parse_args()
    if a.cmd == "import":
        cmd_import(a.src, a.out, a.target)
    elif a.cmd == "export":
        cmd_export(a.ckpt, a.out, like=a.like or None)
    elif a.cmd == "verify":
        return cmd_verify(a.a, a.b)
    else:
        work = Path(a.work).expanduser()
        work.mkdir(parents=True, exist_ok=True)
        canon, back = work / "canonical", work / "serving"
        for d in (canon, back):
            if d.exists():
                shutil.rmtree(d)
        cmd_import(a.src, canon, a.target)
        cmd_export(canon, back, like=a.src)
        rc = cmd_verify(Path(a.src).expanduser(), back)
        same = (Path(a.src).expanduser() / "config.json").read_bytes() == (back / "config.json").read_bytes()
        print(f"config.json byte-identical: {same}")
        return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
