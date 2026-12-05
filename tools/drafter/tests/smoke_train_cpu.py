#!/usr/bin/env python3
"""CPU smoke test of the real training entry point (`specforge train`) on a scaled-down DFlash2.

Same architecture and config as tools/drafter/configs/qwen4-w4a16-dflash2-ft.yaml (DFlash2DraftModel, causal
sliding GQA, grouped convs, selector, taps [19,23,27,31,35], frozen codebooks, CE + selector CE, exponential
gamma 7, cosine LR, fsdp2 runtime, offline features from build_dataset.py), but hidden 64 / 2 layers /
vocab 1024 / selector rank 8 top-4 so Adam state fits a few hundred MB. A tiny fake "target" directory supplies
the bound embed_tokens + lm_head under our target's key names. Device: CPU (SPECFORGE_DEVICE=cpu, gloo); the
GPUs are never touched (CUDA_VISIBLE_DEVICES="").

Checks: training runs to the end with finite losses; the frozen codebooks are bit-identical to the initial
checkpoint while every other trainable tensor moved; the final checkpoint exports through
convert_dflash2.py export to the serving layout (same config keys and tensor-name pattern as the RadixArk
artifact vLLM loads) and imports back bit-identically.

usage: ~/ai/drafter-env/.venv/bin/python tools/drafter/tests/smoke_train_cpu.py [--keep]
"""
import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys

HOME = os.path.expanduser("~")
HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(TOOLS))
SPECFORGE = f"{HOME}/ai/drafter-env/SpecForge"
VENV = f"{HOME}/ai/drafter-env/.venv/bin"
REAL_CANON = f"{HOME}/ai/data/drafter/ckpt/qwen4-dflash2-canonical"
REAL_SERVING = f"{HOME}/ai/models/qwen4-35b-a3b-dflash2"
H, V, MASK = 64, 1024, 1000


def tiny_draft_payload():
    p = json.load(open(os.path.join(REAL_CANON, "config.json")))
    p.pop("specforge_artifact", None)
    p.pop("dtype", None)
    p.pop("transformers_version", None)
    p.update(hidden_size=H, vocab_size=V, draft_vocab_size=V, max_position_embeddings=4096, num_hidden_layers=2,
             layer_types=p["layer_types"][:2])
    att = p["attention_configs"]["sliding_attention"]
    att.update(num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    p["mlp_configs"]["default"]["intermediate_size"] = 128
    p["spec_config"]["target_features"].update(hidden_size=H, mask_token_id=MASK)
    p["spec_config"].update(selector_rank=8, selector_top_k=4)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--work", default=f"{HOME}/ai/data/drafter/smoke_tmp")
    ap.add_argument("--runtime", default="fsdp2")
    ap.add_argument("--attention-backend", default="sdpa")
    ap.add_argument("--real", action="store_true",
                    help="real dims: the converted RadixArk checkpoint + our target's embed/lm_head; layers 1-4 also "
                         "frozen so AdamW state fits ~6 GB (backward still runs through all five full-size layers)")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["SPECFORGE_DEVICE"] = "cpu"
    sys.path[:0] = [SPECFORGE, TOOLS]
    import torch
    import yaml
    from safetensors import safe_open
    from safetensors.torch import save_file

    from build_dataset import convert
    from specforge.checkpoint.draft_dir import save_draft
    from specforge.config.draft.codec import parse_draft
    from specforge.modeling import build_draft_model

    work = a.work
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    torch.manual_seed(0)

    if a.real:
        return run_real(a, work)

    # tiny target: config + the two bound tables under our target's key names
    target = os.path.join(work, "target")
    os.makedirs(target)
    json.dump({"architectures": ["Qwen4ExpForConditionalGeneration"], "model_type": "qwen4_exp",
               "tie_word_embeddings": False,
               "text_config": {"hidden_size": H, "vocab_size": V, "num_hidden_layers": 40,
                               "tie_word_embeddings": False}}, open(os.path.join(target, "config.json"), "w"))
    save_file({"model.language_model.embed_tokens.weight": (torch.randn(V, H) * 0.5).to(torch.bfloat16),
               "lm_head.weight": (torch.randn(V, H) * 0.1).to(torch.bfloat16)},
              os.path.join(target, "model.safetensors"), metadata={"format": "pt"})

    # tiny initial checkpoint (non-zero selector/conv so "frozen" and "moved" are meaningful)
    target_cfg = json.load(open(os.path.join(target, "config.json")))["text_config"]
    draft = parse_draft(tiny_draft_payload(), target_config=target_cfg)
    model = build_draft_model(draft, device="cpu", dtype=torch.bfloat16)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.requires_grad or "codebook" in name:
                if "codebook" in name or "kernel_projection" in name:
                    p.copy_(torch.randn_like(p) * 0.05)
    init_dir = os.path.join(work, "init")
    save_draft(model, init_dir)
    with safe_open(os.path.join(init_dir, "model.safetensors"), framework="pt") as f:
        init_state = {k: f.get_tensor(k) for k in f.keys()}

    # synthetic tap dumps -> trainer files through the real builder
    for split, n in (("train", 24), ("eval", 6)):
        dumps, ds = os.path.join(work, "dumps", split), os.path.join(work, "ds", split)
        os.makedirs(dumps)
        os.makedirs(ds)
        for i in range(n):
            T = int(torch.randint(120, 300, ()).item())
            pl = int(torch.randint(20, 60, ()).item())
            ids = torch.randint(0, 990, (T,), dtype=torch.int32)
            hid = torch.randn(T, 5 * H).to(torch.bfloat16)
            src = os.path.join(dumps, f"s{i:03d}.safetensors")
            save_file({"input_ids": ids, "hidden_states": hid}, src,
                      metadata={"prompt_len": str(pl), "domain": "chat", "thinking": "False", "tap_mode": "mix",
                                "layers": "[19, 23, 27, 31, 35]"})
            convert(src, os.path.join(ds, f"s{i:03d}.ckpt"), max_len=512, hidden_width=5 * H, min_supervised=16,
                    check_finite=True)

    cfg = yaml.safe_load(open(os.path.join(TOOLS, "configs", "qwen4-w4a16-dflash2-ft.yaml")))
    cfg["model"].update(target_model_path=target, use_liger_kernel=False, use_fused_conv=False)
    cfg["initialization"]["checkpoint"] = init_dir
    cfg["data"].update(hidden_states_path=os.path.join(work, "ds", "train"),
                       eval_hidden_states_path=os.path.join(work, "ds", "eval"), max_length=512,
                       dataloader_num_workers=0)
    t = cfg["training"]
    t["loss"]["execution"]["chunk_size"] = 16
    t["objective_options"]["num_anchors"] = 32
    t.update(accumulation_steps=2, attention_backend=a.attention_backend, runtime=a.runtime, eval_interval=6,
             save_interval=6, log_interval=1, learning_rate=2e-3)
    cfg["tracking"]["report_to"] = "none"
    cfg["run_id"] = "smoke"
    cfg["output_dir"] = os.path.join(work, "run")
    cfg["deployment"]["trainer"]["nproc_per_node"] = 1
    smoke_yaml = os.path.join(work, "smoke.yaml")
    yaml.safe_dump(cfg, open(smoke_yaml, "w"), sort_keys=False)

    log = os.path.join(work, "train.log")
    with open(log, "w") as fh:
        r = subprocess.run([f"{VENV}/specforge", "train", "-c", smoke_yaml], cwd=work, stdout=fh,
                           stderr=subprocess.STDOUT)
    text = open(log).read()
    print(text[-3000:])
    if r.returncode != 0:
        raise SystemExit(f"specforge train failed ({r.returncode}); log: {log}")
    losses = [float(x) for x in re.findall(r"'loss': ([-+0-9.eE]+|nan|inf)", text)]
    evals = [float(x) for x in re.findall(r"'eval/avg_loss': ([-+0-9.eE]+|nan|inf)", text)]
    print("train losses:", losses, "eval losses:", evals)
    assert losses and all(map(lambda x: x == x and abs(x) != float("inf"), losses + evals))

    # the final training checkpoint (training_state.pt + config.json) -> serving layout via SpecForge's exporter
    final = os.path.join(cfg["output_dir"], "smoke-latest")
    assert os.path.exists(os.path.join(final, "training_state.pt")), os.listdir(cfg["output_dir"])
    exp = lambda ckpt, out, like: subprocess.run(
        [f"{VENV}/python", os.path.join(TOOLS, "convert_dflash2.py"), "export", "--ckpt", ckpt, "--out", out,
         "--like", like], check=True)
    serving, serving_init = os.path.join(work, "serving"), os.path.join(work, "serving_init")
    exp(final, serving, REAL_SERVING)
    exp(init_dir, serving_init, REAL_SERVING)
    load = lambda d: {k: f.get_tensor(k) for f in [safe_open(os.path.join(d, "model.safetensors"), framework="pt")]
                      for k in f.keys()}
    final_state, init_serving = load(serving), load(serving_init)
    assert final_state.keys() == init_serving.keys()
    frozen_same = {k: torch.equal(final_state[k], init_serving[k]) for k in final_state if "codebook" in k}
    moved = {k: not torch.equal(final_state[k], init_serving[k]) for k in final_state if "codebook" not in k}
    assert frozen_same and all(frozen_same.values()), frozen_same
    stuck = [k for k, v in moved.items() if not v]
    assert not stuck, f"trainable tensors that did not move: {stuck}"
    assert all(torch.isfinite(v.float()).all() for v in final_state.values())
    sc, rc = json.load(open(os.path.join(serving, "config.json"))), json.load(open(os.path.join(REAL_SERVING, "config.json")))
    assert list(sc) == list(rc), (set(sc) ^ set(rc), "key order")
    assert set(sc["dflash_config"]) == set(rc["dflash_config"])
    pat = lambda names: {re.sub(r"layers\.\d+\.", "layers.N.", n) for n in names}
    with safe_open(os.path.join(REAL_SERVING, "model.safetensors"), framework="pt") as f:
        r_names = set(f.keys())
    assert pat(final_state) == pat(r_names), pat(final_state) ^ pat(r_names)
    assert {str(v.dtype) for v in final_state.values()} == {"torch.bfloat16"}
    back = os.path.join(work, "reimport")
    subprocess.run([f"{VENV}/python", os.path.join(TOOLS, "convert_dflash2.py"), "import", "--src", serving,
                    "--out", back, "--target", target], check=True)
    again = os.path.join(work, "serving_again")
    exp(back, again, REAL_SERVING)
    rc2 = subprocess.run([f"{VENV}/python", os.path.join(TOOLS, "convert_dflash2.py"), "verify", serving, again])
    assert rc2.returncode == 0, "re-import/re-export not bit-identical"
    print(json.dumps({"PASS": True, "steps_logged": len(losses), "first_loss": losses[:1], "last_loss": losses[-1:],
                      "eval_losses": evals, "frozen_codebooks_unchanged": len(frozen_same),
                      "trainable_tensors_moved": len(moved), "final_checkpoint": final}))
    if not a.keep:
        shutil.rmtree(work, ignore_errors=True)


def rss_watch(proc, out):
    """Peak RSS (MB) of a process tree, sampled every 0.5 s."""
    import time

    peak = 0
    while proc.poll() is None:
        total = 0
        try:
            pids = [proc.pid] + [int(x) for x in subprocess.run(["pgrep", "-P", str(proc.pid)], capture_output=True,
                                                               text=True).stdout.split()]
            for pid in pids:
                for line in open(f"/proc/{pid}/status"):
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1]) // 1024
        except (FileNotFoundError, ProcessLookupError, ValueError):
            pass
        peak = max(peak, total)
        out["peak_rss_mb"] = peak
        time.sleep(0.5)


def run_real(a, work):
    """Real-dims forward/backward/optimizer steps through `specforge train` on CPU."""
    import threading

    import torch
    import yaml
    from safetensors import safe_open
    from safetensors.torch import save_file

    from build_dataset import convert

    target = f"{HOME}/ai/models/qwen4-35b-a3b-w4a16-fp8ple"
    for split, n in (("train", 4), ("eval", 2)):
        dumps, ds = os.path.join(work, "dumps", split), os.path.join(work, "ds", split)
        os.makedirs(dumps)
        os.makedirs(ds)
        for i in range(n):
            T = int(torch.randint(400, 600, ()).item())
            pl = int(torch.randint(40, 120, ()).item())
            src = os.path.join(dumps, f"s{i:03d}.safetensors")
            save_file({"input_ids": torch.randint(0, 200000, (T,), dtype=torch.int32),
                       "hidden_states": (torch.randn(T, 5 * 2048) * 2).to(torch.bfloat16)}, src,
                      metadata={"prompt_len": str(pl), "domain": "chat", "thinking": "False", "tap_mode": "mix",
                                "layers": "[19, 23, 27, 31, 35]"})
            convert(src, os.path.join(ds, f"s{i:03d}.ckpt"), max_len=1024, hidden_width=5 * 2048, min_supervised=16,
                    check_finite=True)
            os.unlink(src)
    cfg = yaml.safe_load(open(os.path.join(TOOLS, "configs", "qwen4-w4a16-dflash2-ft.yaml")))
    cfg["model"].update(use_liger_kernel=False, use_fused_conv=False)
    cfg["data"].update(hidden_states_path=os.path.join(work, "ds", "train"),
                       eval_hidden_states_path=os.path.join(work, "ds", "eval"), max_length=1024,
                       dataloader_num_workers=0)
    t = cfg["training"]
    t["loss"]["execution"]["chunk_size"] = 16
    t["objective_options"]["num_anchors"] = 32
    t["frozen"] = t["frozen"] + [f"backbone.layers.{i}" for i in range(1, 5)]
    t.update(accumulation_steps=2, attention_backend=a.attention_backend, runtime=a.runtime, eval_interval=2,
             save_interval=0, log_interval=1)
    cfg["tracking"]["report_to"] = "none"
    cfg["run_id"] = "real"
    cfg["output_dir"] = os.path.join(work, "run")
    cfg["deployment"]["trainer"]["nproc_per_node"] = 1
    real_yaml = os.path.join(work, "real.yaml")
    yaml.safe_dump(cfg, open(real_yaml, "w"), sort_keys=False)
    log = os.path.join(work, "train.log")
    mem = {}
    with open(log, "w") as fh:
        proc = subprocess.Popen([f"{VENV}/specforge", "train", "-c", real_yaml], cwd=work, stdout=fh,
                                stderr=subprocess.STDOUT)
        w = threading.Thread(target=rss_watch, args=(proc, mem), daemon=True)
        w.start()
        proc.wait()
        w.join(timeout=2)
    text = open(log).read()
    print(text[-2500:])
    if proc.returncode != 0:
        raise SystemExit(f"specforge train failed ({proc.returncode}); log: {log}")
    losses = [float(x) for x in re.findall(r"'loss': ([-+0-9.eE]+|nan|inf)", text)]
    evals = [float(x) for x in re.findall(r"'eval/avg_loss': ([-+0-9.eE]+|nan|inf)", text)]
    assert losses and all(x == x and abs(x) != float("inf") for x in losses + evals), (losses, evals)
    final = os.path.join(cfg["output_dir"], "real-latest")
    serving = os.path.join(work, "serving")
    subprocess.run([f"{VENV}/python", os.path.join(TOOLS, "convert_dflash2.py"), "export", "--ckpt", final,
                    "--out", serving], check=True)
    changed, same = [], []
    with safe_open(os.path.join(serving, "model.safetensors"), framework="pt") as f, \
            safe_open(os.path.join(REAL_SERVING, "model.safetensors"), framework="pt") as g:
        assert set(f.keys()) == set(g.keys())
        for k in sorted(f.keys()):
            (same if torch.equal(f.get_tensor(k), g.get_tensor(k)) else changed).append(k)
    trainable = lambda k: k.startswith(("layers.0.", "fc.", "hidden_norm.", "norm.", "candidate_selector.hidden"))
    assert all(trainable(k) for k in changed), [k for k in changed if not trainable(k)]
    # Must move: the big projections. May stay bit-equal after 2 steps at lr 2e-4: RMSNorm weights (~1.0, below
    # one bf16 ulp) and the selector projection (random tokens: the gold token is never in the unary top-16 of
    # 248k, so the strict selector CE is zero by construction).
    must = ["fc.weight"] + [f"layers.0.{m}" for m in (
        "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
        "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
        "attention_conv.kernel_projection.weight", "mlp_conv.kernel_projection.weight")]
    assert not [k for k in must if k not in changed], [k for k in must if k not in changed]
    unchanged_trainable = [k for k in same if trainable(k)]
    same_cfg = open(os.path.join(serving, "config.json")).read() == open(os.path.join(REAL_SERVING, "config.json")).read()
    print(json.dumps({"PASS": True, "mode": "real", "losses": losses, "eval_losses": evals,
                      "tensors_changed": len(changed), "tensors_identical": len(same),
                      "trainable_but_bit_equal": unchanged_trainable,
                      "config_json_byte_identical": same_cfg, "peak_rss_mb": mem.get("peak_rss_mb")}))
    if not a.keep:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
