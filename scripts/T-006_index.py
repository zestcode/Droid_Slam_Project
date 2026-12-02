"""T-006: research/tickets/T-006/figures/index.html (one section per figure; numbers taken from metrics.json)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TD = ROOT / "research" / "tickets" / "T-006"
FIG = TD / "figures"


def main():
    m = json.loads((TD / "metrics.json").read_text(encoding="utf-8"))
    s = m["summary"]
    dt = s["detail"]
    tags = dt["tags"]
    lf = dt["fe_edge_lifetime"]
    er = dt["fe_edges_by_end_reason"]
    fr = dt["frames"]
    dg = dt["diagnostics"]
    rows_html = "".join(
        f"<tr><td>{t}</td><td>{v['call']}</td><td>{v['gid']}</td><td>{v['phase']}</td><td>{v['step']}</td><td>{v['iter']}</td>"
        f"<td>{v['n_kf']}</td><td>{v['n_active']}</td><td>{v['n_new']}</td><td>{v['n_inactive_used']}</td>"
        f"<td>[{v['t0']}, {v['t1']})</td><td>{v['window_fid'][0]}..{v['window_fid'][1]}</td><td>{v['span_max']}</td>"
        f"<td>{v['n_long_range']}</td></tr>" for t, v in tags.items())
    g1 = "".join(f'<figure><img src="G1_graph_{t}.png" alt="G1 {t}"><figcaption>G1_graph_{t}.png</figcaption></figure>'
                 for t in tags)
    adj = [p.name for p in sorted(FIG.glob("G2_adjacency_*.png"))]
    g2 = "".join(f'<figure><img src="{a}" alt="{a}"><figcaption>{a}</figcaption></figure>' for a in adj)
    inv_ok = all(s[k] == 0 for k in ["n_replay_mismatch", "n_endpoint_violation", "n_duplicate_edges", "n_kf_order_violation"])

    page = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8"><title>T-006 帧图结构可视化（V1_01_easy，T-004 probe_r0）</title>
<style>
body{{font-family:"Microsoft YaHei",Segoe UI,Arial,sans-serif;max-width:1500px;margin:16px auto;padding:0 12px;color:#222;line-height:1.55}}
img{{max-width:100%;border:1px solid #ddd}} figure{{margin:10px 0}} figcaption{{font-size:12px;color:#666}}
table{{border-collapse:collapse;font-size:13px}} td,th{{border:1px solid #ccc;padding:2px 6px;text-align:right}}
code{{background:#f3f3f3;padding:0 3px}} h2{{border-bottom:2px solid #ddd;margin-top:34px}} .ok{{color:#2a7a2a;font-weight:bold}}
</style></head><body>
<h1>T-006 帧图（frame graph）结构可视化</h1>
<p>输入：<code>results/T-004/probe_r0/probe/</code>（V1_01_easy 单目，probe L1，probe_spec v1）。只读分析，没有重跑 SLAM。
脚本：<code>scripts/T-006_lib.py</code>（读取、回放、不变量）、<code>T-006_analyze.py</code>（metrics.json）、
<code>T-006_figures.py</code>（静态图和动画）、<code>T-006_viewer.py</code>（交互查看器）、<code>T-006_index.py</code>（本页）。</p>

<h2>不变量（graph.jsonl 全部 {s['n_rows_checked']} 行）</h2>
<table><tr><th>不变量</th><th>违反的行数</th></tr>
<tr><td style="text-align:left">1 回放：按 gid 回放 edge_add / edge_rm，与该行 active 完全一致</td><td>{s['n_replay_mismatch']}</td></tr>
<tr><td style="text-align:left">2 端点：每条 active 边的两个 fid 都在该行 kf 列表里</td><td>{s['n_endpoint_violation']}</td></tr>
<tr><td style="text-align:left">3 无重复边</td><td>{s['n_duplicate_edges']}</td></tr>
<tr><td style="text-align:left">4 kf 列表按 fid 严格递增（只查 fe / be1 / be2 的 {dg['n_rows_order_checked']} 行；补全图 fill&lt;b&gt; 按设计不排序，其中 {dg['n_fill_rows_kf_unsorted']} 行确实不是递增）</td><td>{s['n_kf_order_violation']}</td></tr>
</table>
<p class="ok">{'四个计数全为 0，按 ticket 判据为 support。' if inv_ok else '有不变量计数大于 0，按 ticket 判据为 refute。'}</p>
<p>额外的一致性检查（不属于 4 个不变量，只作旁证）：回放中"加入已存在的边" {dg['add_already_live']} 次、"删除不存在的边" {dg['rm_not_live']} 次；
按源码规则 <code>ii_inac &gt;= t0-3 且 jj_inac &gt;= t0-3</code> 从回放出的 inactive 仓库重建每个 fe 行的 inactive_used，不一致的行数 {dg['n_fe_rows_inactive_selection_mismatch']}；
inactive_used 端点不在 kf 列表里的行数 {dg['n_rows_inactive_endpoint_violation']}；前端结束时保留的关键帧集合与 <code>state/frontend_end.npz</code> 一致：{'是' if dg['kept_keyframes_match_frontend_end'] else '否'}。</p>

<h2>关键时刻</h2>
<p>前端共 {dt['n_fe_steps']} 个 step（_update 调用 0..{dt['n_fe_steps'] - 1}）；fe25/fe50/fe75 取 step = floor(q × {dt['n_fe_steps']}) = {dt['tag_steps']['fe25']} / {dt['tag_steps']['fe50']} / {dt['tag_steps']['fe75']} 的最后一次 BA；
init = 初始化的最后一次 BA；frontend_end = 前端最后一次 BA；be1 / be2 = 两次后端各自的第一次 BA。</p>
<table><tr><th>tag</th><th>call</th><th>gid</th><th>phase</th><th>step</th><th>iter</th><th>kf 数</th><th>active</th><th>其中本步新加</th>
<th>inactive used</th><th>窗口 [t0,t1)</th><th>窗口 fid</th><th>最大 kf 跨度</th><th>跨度&gt;20 的边</th></tr>{rows_html}</table>

<h2>G1 弧线图（7 个关键时刻）</h2>
<p><b>怎么读：</b>横轴是关键帧 fid（输入图像序号，也就是时间）；每条边 (i, j) 是一条半圆弧，i&lt;j 画在上方，i&gt;j 画在下方，所以一对双向边上下对称。
颜色 = 边龄（加入后经历的 BA 次数，viridis 色标 0..{s['fe_max_age']}）；<span style="color:#e31a1c">红色</span> = 本单元新加的边（前端：同一个 step；init、后端、补全：整张图在本单元一次建好，所以全部是红色）；
灰色 = 这次 BA 用到的 inactive 边；线宽 ∝ weight_mean；蓝色阴影 = 这次 BA 的优化窗口 [t0, t1)（窗口内的节点也画成蓝色，t0 之前的关键帧位姿固定）。
前端时刻的图分上下两栏：上栏是整段序列的概览（虚线框 = 下栏的放大范围），下栏是放大后的活动区域，刻度标出每个关键帧的 fid。</p>
<ul>
<li><b>init</b>：初始化用的 {tags['init']['n_kf']} 个关键帧（fid 0 之后相机几乎静止，下一个关键帧是 108），{tags['init']['n_active']} 条 neighborhood 边（下标差 ≤ 3），最后一次 BA 时边龄都是 {tags['init']['max_age']}。</li>
<li><b>fe25 / fe50 / fe75 / frontend_end</b>：前端图始终只覆盖最新的一小段：active 边 {tags['fe25']['n_active']} / {tags['fe50']['n_active']} / {tags['fe75']['n_active']} / {tags['frontend_end']['n_active']} 条，
其中红色（本 step 新加）{tags['fe25']['n_new']} / {tags['fe50']['n_new']} / {tags['fe75']['n_new']} / {tags['frontend_end']['n_new']} 条；窗口外侧（左边）的灰色弧是被移出活动集合、但仍参与 BA 的 inactive 边。</li>
<li><b>be1 / be2</b>：后端在全部 {dt['be1_n_kf']} 个关键帧上重新建图（proximity），{s['be1_n_edges']} / {s['be2_n_edges']} 条边，其中 kf 下标跨度 &gt; 20 的长程边 {s['be1_n_long_range_edges']} / {dt['be2_n_long_range_edges']} 条，最大跨度 {dt['be1_span_max']}（几乎首尾相连：V1_01_easy 在同一个房间里反复经过同一区域）。</li>
</ul>
{g1}
<h3>G1_graph_anim.gif（前端全过程动画）</h3>
<p>每 4 个前端 step 取该 step 的最后一次 BA 作为一帧（共 129 帧，最后一帧是 step {dt['tag_steps']['frontend_end']}）。上栏是整段序列，下栏跟随活动区域放大。可以看到前端图像一个滑动窗口一样沿时间轴前进，新边（红）总出现在最右端，旧边变黄后被删或转为 inactive（灰）。</p>
<figure><img src="G1_graph_anim.gif" alt="G1 animation"><figcaption>G1_graph_anim.gif</figcaption></figure>

<h2>G2 邻接矩阵</h2>
<p>行 = 源关键帧 i，列 = 目标关键帧 j（单元格 = buffer 中的关键帧下标，刻度标 fid）；颜色 = 该 active 边的 weight_mean，灰色单元格 = 这次 BA 用到的 inactive 边。
前端时刻：左图是 buffer 里全部关键帧（边全挤在右下角），右图放大到有边的那一块，可以看到对角线附近的带状结构，以及窗口左侧成片的灰色 inactive 边。
后端时刻：右图换成边跨度的直方图（对数纵轴），红色虚线是"长程边"的阈值 20；邻接矩阵里远离对角线的条带就是回访同一区域时建立的长程边。</p>
{g2}

<h2>G2_edge_lifetime.png（前端图每条边的寿命）</h2>
<p>前端图（gid fe）一共加过 {dt['fe_edges_added']} 条边（neighborhood {dt['fe_edges_by_source'].get('neighborhood', 0)} 条，proximity {dt['fe_edges_by_source'].get('proximity', 0)} 条）。每条边一根横条，从加入的时刻画到删除的时刻；
横轴是前端 step，小数部分 = 事件在该 step 的几次 BA 之间的位置（init 记为 step -1）。颜色 = 删除原因：
age {er['age']} 条、max_factors {er['max_factors']} 条、kf_removed {er['kf_removed']} 条、bad {er['bad']} 条、init_warmup {er['init_warmup']} 条，前端结束时仍然活着 {er['alive_at_end']} 条。
上左图是全部边（每个 step 只活几步，所以整体是一条细对角带）；下左图放大 step 250..257 加入的边，标签是 fid_i&gt;fid_j。
右侧是寿命直方图：按 step 数（上）和按参与的 BA 次数（下）。因 age 被删的边都活了 {lf['age']['n_ba']['min']:.0f}..{lf['age']['n_ba']['max']:.0f} 次 BA（max_age = 20，step 开始时 age &gt; 20 才删）；
因关键帧被删而消失的边全部只活 1..3 个 step（删的是倒数第三个关键帧，它的边最多存在 3 个 step）。</p>
<figure><img src="G2_edge_lifetime.png" alt="edge lifetime"><figcaption>G2_edge_lifetime.png</figcaption></figure>

<h2>G3_keyframe_timeline.png（每个输入帧的去向）</h2>
<p>tracking 用 stride 2，共送进 {fr['n_frames_in']} 帧：运动滤波拒绝 {fr['n_rejected']} 帧，接收 {fr['n_accepted']} 帧成为关键帧；其中 {fr['n_kf_removed']} 帧之后被前端删掉，{fr['n_kf_kept']} 帧保留到前端结束（= n_kf_final）。
上：三条泳道。中：运动滤波的 flow_mean（对数纵轴），虚线 = filter_thresh {fr['flow_thresh']}，高于它的帧被接收；序列开头 fid 0..约 100（前约 50 个输入帧）相机几乎不动，flow_mean 只有 0.13 左右。
下：被删关键帧在删除检查时的 video.distance（红叉），虚线 = 2 × keyframe_thresh = {fr['kf_remove_thresh']}，低于它就删；绿色短竖线是保留下来的关键帧。</p>
<figure><img src="G3_keyframe_timeline.png" alt="keyframe timeline"><figcaption>G3_keyframe_timeline.png</figcaption></figure>

<h2>G5_graph_stats.png（前端图统计，随 BA 调用变化）</h2>
<p>gid fe 的每次 BA 一个点（共 {dt['n_rows_by_gid_kind']['fe']} 次，横轴同 G2_edge_lifetime）。
(1) 活动边数（前端阶段最大 {dt['fe_frontend_max_active_edges']} = max_factors，中位数 {dt['fe_frontend_median_active_edges']:.0f}；全部 fe 行的最大值 {s['fe_max_active_edges']} 出现在 init）、本次 BA 用到的 inactive 边数，
以及右轴的 inactive 仓库大小（由 store=True 的 edge_rm 回放、减去被删关键帧的边重建；它只增不减，前端结束时为 {dt['fe_frontend_inactive_store']['max']:.0f}）；
(2) BA 窗口大小 t1 − t0（中位数 {dt['fe_frontend_window_size_kf']['median']:.0f}，最大 {dt['fe_frontend_window_size_kf']['max']:.0f} 个关键帧）和 active 边涉及的关键帧数；
(3) active 边的 kf 下标跨度的均值和最大值（前端阶段最大跨度 {dt['fe_frontend_span_max']['max']:.0f}）；(4) 每次 BA 中最大的边龄（最大 {s['fe_max_age']}）。竖虚线标出 fe25 / fe50 / fe75 / frontend_end。</p>
<figure><img src="G5_graph_stats.png" alt="graph stats"><figcaption>G5_graph_stats.png</figcaption></figure>

<h2>graph_viewer.html（交互查看器）</h2>
<p><a href="graph_viewer.html">打开 graph_viewer.html</a>：单文件，数据内嵌，不需要网络。滑块（或左右方向键，Shift = 10 步）切换任意一次 BA 调用（全部 {s['n_rows_checked']} 次，包括 init、前端、两次后端和 182 批补全图），
下拉框可以跳到 7 个关键时刻或各阶段的开头；点节点显示它的 fid、buffer 下标和所有边（方向、对端 fid、跨度、边龄、weight_mean、是否本步新加，以及用到的 inactive 边），选中的 fid 在切换 BA 时保持。
滚轮缩放、拖动平移、双击复原。图例与 G1 相同；补全图里橙色节点是临时放在 buffer 末尾的非关键帧，[f, f] 边画成节点上方的小圈。
也可以用网址后缀直接定位，例如 <code>graph_viewer.html#tag=be1&amp;fid=1500</code> 或 <code>#call=959</code>。</p>
</body></html>
"""
    (FIG / "index.html").write_text(page, encoding="utf-8")
    print("wrote", FIG / "index.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
