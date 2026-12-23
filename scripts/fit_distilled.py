#!/usr/bin/env python3
"""UAF 单头纯栈 DistilledPolicy (v4) 离线拟合脚本（ListNet / PKPO + Adam）。

用法：
    python scripts/fit_distilled.py --input data/distill_samples.jsonl --output data/distilled_apex.toml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

VERSION = 4
STATE_DIM = 24
CAND_DIM = 18
GROUPS = 10
HIDDEN = 32
RESIDUAL_CLAMP = 1500.0


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x)
    e = np.exp(np.clip(z, -60.0, 60.0))
    return e / np.sum(e)


def load_samples(path: Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            cands = row.get("candidates", [])
            if len(cands) < 2:
                continue
            target_ce = np.array([c["target_ce"] for c in cands], dtype=np.float64)
            if not np.all(np.isfinite(target_ce)):
                continue
            samples.append(
                {
                    "state": np.array(row["state"], dtype=np.float64),
                    "cand": np.array([c["cand"] for c in cands], dtype=np.float64),
                    "group": np.array([c["group"] for c in cands], dtype=np.int64),
                    "base": np.array([c["base_score"] for c in cands], dtype=np.float64),
                    "target_ce": target_ce,
                }
            )
    if not samples:
        raise RuntimeError(f"未读取到有效蒸馏样本: {path}")
    return samples


def fit(
    samples: list[dict[str, Any]],
    epochs: int,
    lr: float,
    l2: float,
    temp_target: float,
    temp_pred: float,
    seed: int,
) -> dict[str, np.ndarray | float]:
    rng = np.random.default_rng(seed)
    params: dict[str, np.ndarray] = {
        "w_state": rng.normal(0.0, 0.05, size=(HIDDEN, STATE_DIM)),
        "w_cand": rng.normal(0.0, 0.05, size=(HIDDEN, CAND_DIM)),
        "group_bias": np.zeros((GROUPS, HIDDEN), dtype=np.float64),
        "b1": np.zeros(HIDDEN, dtype=np.float64),
        "w2": rng.normal(0.0, 0.05, size=(HIDDEN,)),
        "b2": np.zeros(1, dtype=np.float64),
    }
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(samples))
        total_loss = 0.0
        top1_hits = 0

        for idx in order:
            s = samples[int(idx)]
            state = s["state"]
            cand = s["cand"]  # (M, CAND_DIM)
            group = s["group"]  # (M,)
            base = s["base"]  # (M,)
            target_ce = s["target_ce"]  # (M,)

            # 前向：h = ReLU(b1 + W_state @ state + group_bias[g] + cand @ W_cand^T)
            h_state = params["b1"] + params["w_state"] @ state  # (H,)
            pre = h_state[None, :] + params["group_bias"][group] + cand @ params["w_cand"].T  # (M, H)
            act = np.maximum(pre, 0.0)
            raw_res = act @ params["w2"] + params["b2"][0]  # (M,)
            res = np.clip(raw_res, -RESIDUAL_CLAMP, RESIDUAL_CLAMP)
            pred_scores = base + res

            p_target = softmax(target_ce / temp_target)
            p_pred = softmax(pred_scores / temp_pred)

            loss = -float(np.sum(p_target * np.log(np.clip(p_pred, 1e-12, 1.0))))
            total_loss += loss
            if int(np.argmax(pred_scores)) == int(np.argmax(target_ce)):
                top1_hits += 1

            # 反向传播（ListNet / PKPO 交叉熵梯度）
            d_res = (p_pred - p_target) / temp_pred
            d_res *= (np.abs(raw_res) < RESIDUAL_CLAMP).astype(np.float64)

            grads: dict[str, np.ndarray] = {
                "w2": act.T @ d_res + l2 * params["w2"],
                "b2": np.array([np.sum(d_res)], dtype=np.float64),
            }
            d_pre = (d_res[:, None] * params["w2"][None, :]) * (pre > 0.0)  # (M, H)
            d_h_state = np.sum(d_pre, axis=0)  # (H,)

            grads["b1"] = d_h_state
            grads["w_state"] = np.outer(d_h_state, state) + l2 * params["w_state"]
            grads["w_cand"] = d_pre.T @ cand + l2 * params["w_cand"]
            gb_grad = np.zeros_like(params["group_bias"])
            np.add.at(gb_grad, group, d_pre)
            grads["group_bias"] = gb_grad + l2 * params["group_bias"]

            step += 1
            for k in params:
                m[k] = beta1 * m[k] + (1.0 - beta1) * grads[k]
                v[k] = beta2 * v[k] + (1.0 - beta2) * (grads[k] ** 2)
                m_hat = m[k] / (1.0 - beta1**step)
                v_hat = v[k] / (1.0 - beta2**step)
                params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

        if epoch == 1 or epoch == epochs or epoch % max(1, epochs // 5) == 0:
            print(
                f"epoch {epoch:>3}/{epochs}  loss={total_loss / len(samples):.4f}  "
                f"top1={top1_hits / len(samples) * 100:.1f}%"
            )

    return {
        "w_state": params["w_state"],
        "w_cand": params["w_cand"],
        "group_bias": params["group_bias"],
        "b1": params["b1"],
        "w2": params["w2"],
        "b2": float(params["b2"][0]),
    }


def fmt_vec(arr: np.ndarray) -> str:
    return "[" + ", ".join(f"{float(x):.6f}" for x in arr) + "]"


def fmt_mat(mat: np.ndarray) -> str:
    rows = ",\n".join("  " + fmt_vec(row) for row in mat)
    return "[\n" + rows + "\n]"


def export_toml(weights: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        f"version = {VERSION}\n"
        f"hidden = {HIDDEN}\n"
        f"w_state = {fmt_mat(weights['w_state'])}\n"
        f"w_cand = {fmt_mat(weights['w_cand'])}\n"
        f"group_bias = {fmt_mat(weights['group_bias'])}\n"
        f"b1 = {fmt_vec(weights['b1'])}\n"
        f"w2 = {fmt_vec(weights['w2'])}\n"
        f"b2 = {weights['b2']:.6f}\n"
    )
    out_path.write_text(text, encoding="utf-8")
    print(f"已导出蒸馏权重: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="拟合 UAF DistilledPolicy (v4)")
    parser.add_argument("--input", type=Path, default=Path("data/distill_samples.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/distilled_apex.toml"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--l2", type=float, default=1e-4)
    parser.add_argument("--temp-target", type=float, default=250.0)
    parser.add_argument("--temp-pred", type=float, default=250.0)
    parser.add_argument("--seed", type=int, default=20261223)
    args = parser.parse_args()

    samples = load_samples(args.input)
    print(f"载入有效样本: {len(samples)}")
    weights = fit(
        samples,
        epochs=args.epochs,
        lr=args.lr,
        l2=args.l2,
        temp_target=args.temp_target,
        temp_pred=args.temp_pred,
        seed=args.seed,
    )
    export_toml(weights, args.output)


if __name__ == "__main__":
    main()
