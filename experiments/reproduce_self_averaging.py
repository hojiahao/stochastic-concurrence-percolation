"""Reproduce the original deterministic Bethe self-averaging baseline."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.self_averaging import TABLE3, finite_depth, threshold


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    started = time.perf_counter()
    destination = ROOT / "results" / "self_averaging_v1"
    destination.mkdir(parents=True, exist_ok=True)
    rows = [threshold(k) for k in TABLE3]
    assert all(abs(row["table3_difference"]) <= 5.0001e-5 for row in rows)
    assert all(abs(row["fixed_point_residual"]) < 1e-12 for row in rows)
    assert all(abs(row["cavity_derivative"] - 1) < 2e-6 for row in rows)
    assert min(rows, key=lambda row: row["threshold"])["degree"] == 6
    write_csv(destination / "thresholds.csv", rows)

    c_values = np.linspace(0, 1, 1001)
    depths = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
    curves = []
    for k in TABLE3:
        for depth in depths:
            csc = finite_depth(c_values, k, depth)
            assert np.all(np.isfinite(csc))
            assert np.all((csc >= 0) & (csc <= 1))
            assert csc[0] == 0 and csc[-1] == 1
            curves.extend({"degree": k, "depth": depth, "c": float(c),
                           "csc_s46": float(value)} for c, value in zip(c_values, csc))
    write_csv(destination / "finite_depth_s46.csv", curves)

    sources = []
    for path in sorted((ROOT / "sources").glob("commphys_supporting_information.*")):
        sources.append({"path": str(path.relative_to(ROOT)),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    metadata = {
        "purpose": "Reproduce the published self-averaging approximation, not an exact stochastic model",
        "paper": "A counter-intuitive low entanglement percolation threshold in mixed-state quantum networks",
        "doi": "10.1038/s42005-025-02459-6",
        "source_url": "https://www.nature.com/articles/s42005-025-02459-6",
        "supplement_url": "https://static-content.springer.com/esm/art%3A10.1038%2Fs42005-025-02459-6/MediaObjects/42005_2025_2459_MOESM2_ESM.pdf",
        "source_files": sources, "equations": ["S45", "S46", "S47", "S48"],
        "c_grid": {"minimum": 0, "maximum": 1, "points": len(c_values)},
        "depths": depths, "finite_depth_rows": len(curves), "thresholds": rows,
        "maximum_table3_rounding_error": max(abs(r["table3_difference"]) for r in rows),
        "root_caution": "S46 uses g(y,k*p_k(y)); S47--S48 use g(y,1+(k-1)*p_{k-1}(y)) at a cavity fixed point. Both are reported, not equated.",
        "elapsed_seconds": time.perf_counter() - started,
        "numpy_version": np.__version__, "gpu_used": False}
    (destination / "audit.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    table_lines = ["| k | Table 3 | 本次最小值 | 最小点 y | S46 根输出 | S47 根输出 |",
                   "|---:|---:|---:|---:|---:|---:|"]
    table_lines.extend(f"| {r['degree']} | {r['table3']:.4f} | {r['threshold']:.9f} | {r['y_at_minimum']:.6f} | {r['root_s46_at_saddle']:.6f} | {r['root_s47_at_saddle']:.6f} |" for r in rows)
    note = """# 自平均 Bethe 基线复现记录

本次只复现王海港等 Communications Physics 9, 28 (2026) 的确定性自平均近似，**不代表真实随机网络的精确计算，也不构成新的相变结论**。

原文：https://www.nature.com/articles/s42005-025-02459-6 。公式依据为补充材料 S45–S48，来源文件 SHA-256 见 audit.json。

## 计算口径

令 m=k−1，p_m(y)=((1+y)^m+(1−y)^m)/2^m，g(y,n)=tanh(n atanh(y))，空腔递推为 x→g(cx,m p_m(cx))。无限深度近似阈值由 c(y)=y/g(y,m p_m(y)) 的数值最小值获得；先进行 20001 点网格扫描，再局部细化，尚未进行区间认证。

有限深度数据严格采用 S46：从完美边界消息 1 开始，执行 l−1 次 k−1 分支空腔更新，再使用 k 分支根更新。深度 l 为根到边界的边数，不是节点数。

## 结果

""" + "\n".join(table_lines) + """

所有阈值均与正文 Table 3 的四位小数相符（差值绝对值不超过 0.00005）；最小阈值出现在 k=6。临界非零空腔解满足固定点条件，导数接近 1，符合此确定性映射中的鞍结结构。

**需保留的两个口径问题：**

1. S46 的根公式 g(y,k p_k(y)) 与 S47–S48 在固定点处给出的 g(y,1+(k−1)p_{k−1}(y)) 不同。上表分别报告两者；不能默认为同一个 CSC 跳跃高度。它们共享空腔阈值，不意味着根输出相同。
2. y=2/3 是补充材料阈值近似的代入点，不是所有度数的精确最小点。本次 y 随 k 变化约从 0.645 至 0.712。此处只记录近似偏差，不据此评价随机协议。

finite_depth_s46.csv 含 k=3…11、l=1,2,4,8,16,32,64,128,256,512 及 c∈[0,1] 的 0.001 步长曲线。靠近阈值时有限深度收敛慢，不能把有限深度曲线的视觉跳跃直接作为无限系统严格相变证明。

## 下一步及限制

下一步是先定义资源不重叠、失败分支有明确处置的随机操作协议，再做小规模精确枚举。不能将上述非整数有效分支数直接解释为独立删边概率，也不能把随机协议结果未经对应关系证明就称为 S46 的精确解。

本次使用 CPU；未使用 GPU。复现命令：`python experiments/reproduce_self_averaging.py`。测试命令：`python -m pytest tests/test_self_averaging.py -q`。
"""
    (destination / "RESULTS_ZH.md").write_text(note, encoding="utf-8")
    print(json.dumps({"maximum_table3_rounding_error": metadata["maximum_table3_rounding_error"],
                      "finite_depth_rows": len(curves), "elapsed_seconds": metadata["elapsed_seconds"]}))


if __name__ == "__main__":
    main()
