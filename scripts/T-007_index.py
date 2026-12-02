"""T-007 figures/index.html: one section per figure with a Chinese explanation (numbers read from metrics.json)."""
import html
import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location("t007lib", Path(__file__).with_name("T-007_lib.py"))
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)


def f4(x):
    return f"{x:.4f}"


def main():
    M = json.load(open(L.TD / "metrics.json", encoding="utf-8"))
    A = json.load(open(L.OUT / "analysis.json", encoding="utf-8"))
    s = M["summary"]
    rows_stage = []
    prev = None
    for t in L.STAGES:
        a = s[f"ate_{t}_m"]
        rows_stage.append(f"<tr><td style='text-align:left'>{t}</td><td>{a:.6f}</td>"
                          f"<td>{'' if prev is None else f'{a - prev:+.6f}'}</td><td>{s['n_poses'][t]}</td></tr>")
        prev = a
    rows_ba = []
    for ph in L.PHASES:
        d = A["ba_resid_by_phase"][ph]
        rows_ba.append(f"<tr><td style='text-align:left'>{ph}</td><td>{d['n']}</td><td>{d['n_decrease']}</td>"
                       f"<td>{s[f'ba_resid_decrease_frac_{ph}']:.6f}</td><td>{d['resid_w_before_median']:.4f}</td>"
                       f"<td>{d['resid_w_after_median']:.4f}</td></tr>")
    rows_top = []
    for x in s["top_error_frames"]:
        fl = x["flags"]
        cell = lambda v: "<b>True</b>" if v else "False"  # noqa: E731
        ke = x.get("nearest_kf_stage_err_m", {})
        rows_top.append(
            f"<tr><td>{x['fid']}</td><td>{x['err_m']:.5f}</td><td>{x['nearest_kf']}</td><td>{x['bracket_kf'][0]}..{x['bracket_kf'][1]}"
            f" ({x['gap']})</td><td>{x['kf_n_edges']}</td><td>{x['kf_conf']:.2e}</td><td>{x['n_ba_gt_worse']}/{x['n_ba_calls_with_gt']}</td>"
            f"<td>{cell(fl['motion_filter_gap'])}</td><td>{cell(fl['low_confidence'])}</td><td>{cell(fl['ba_gt_worse'])}</td>"
            f"<td>{cell(fl['few_edges'])}</td><td>{ke.get('frontend_end', float('nan')):.4f} / {ke.get('backend2_end', float('nan')):.4f}</td></tr>")
    b3 = sorted(p.name for p in L.FIG.glob("B3_disp_change_*.png"))
    gtph = s["ba_gt_by_phase"]
    sections = [
        ("B1_resid_scatter.png", "B1 每次 BA 的加权残差：前 vs 后",
         f"每个点是一次 <code>video.ba</code> 调用（ba.jsonl 全部 {s['n_ba_calls']} 次），横轴 BA 前、纵轴 BA 后的加权残差 "
         f"<code>resid_w</code>（net px，对数坐标），颜色是 phase，虚线是对角线（after = before）。点在对角线下方表示这次 BA 让残差下降。"
         f"总体下降比例 <code>ba_resid_decrease_frac</code> = {s['ba_resid_decrease_frac']:.6f}（{s['n_ba_resid_decrease']}/{s['n_ba_calls']}）。"
         f"黑圈是没有下降的 {s['n_ba_resid_not_decrease']} 次调用（call 号见图例），它们都贴着对角线，前后差不到 2%。"),
        ("B1_resid_timeline.png", "B1 加权残差随 BA 调用序号的变化",
         "上：灰点是 BA 前、彩色点是 BA 后（按 phase 着色），背景色块标出各 phase 的调用区间（init → frontend → backend1 → backend2 → filler）。"
         "下：after / before 的比值，红线 = 1。前端每个 step 的第 1 次 BA 前残差较大（新关键帧刚加入），随后几次迭代逐步下降；"
         "filler 的每批第 1 次 BA 前残差也较大（线性插值初值）。"),
        ("B2_pose_correction_heatmap.png", "B2 前端每次 BA 对每个关键帧的平移修正",
         "行 = gid fe 的 BA 调用（最上面的 16 行是 init，青色横线以下是 frontend 的 1913 行），列 = 关键帧 fid（含后来被删掉的关键帧，"
         "顶部红色刻度 = 后来被 kf_remove 删除，绿色 = 最终保留）。颜色 = ba.jsonl 中 <code>dpose</code> 的平移量 "
         "|T_after·T_before⁻¹| 的平移部分（前端尺度单位，对数色标），空白 = 该关键帧不在这次 BA 的窗口里。"
         "对角线上的亮色是新关键帧刚进窗口时的大修正，向下拖出的暗色竖条是窗口里较老的关键帧，修正逐渐变小。"),
        ("B2_backend_correction.png", "B2 全局 BA 对每个关键帧的位姿修正（frontend_end → backend2_end）",
         f"先把 frontend_end 的相机中心用 Umeyama Sim3 对齐到 backend2_end（不用 GT），再逐关键帧算位置差和旋转差。"
         f"位置差用 backend2_end → GT 的 Sim3 尺度换算成米。平移修正中位数 {s['backend_corr_trans_m_median'] * 100:.2f} cm，"
         f"最大 {s['backend_corr_trans_m_max'] * 100:.2f} cm；旋转修正中位数 {s['backend_corr_rot_deg_median']:.3f}°，"
         f"最大 {s['backend_corr_rot_deg_max']:.3f}°。"),
    ]
    for name in b3:
        c = int(name.split("call")[1].split(".")[0])
        sections.append((name, f"B3 逆深度 前 / 后 / 相对变化（call {c}）",
                         "来自 L1 稠密导出 <code>dense/ba_&lt;call&gt;.npz</code> 的 <code>disp_before</code> / <code>disp_after</code>"
                         "（40×64 网格）。每行一个窗口内的关键帧；有 <code>feat_&lt;fid&gt;.npz</code> 的关键帧另附原图（只有加入时 kf 序号 % 10 == 0 的关键帧有图）。"
                         "第 3 列（或第 4 列）是 |d_after − d_before| / d_before。前端窗口里最新的关键帧 BA 前是常数"
                         "（DROID 用上一关键帧逆深度的均值初始化），所以它的相对变化最大。"))
    for t in L.STAGES:
        sections.append((f"B4_stage_traj_{t}.png", f"B4 阶段轨迹俯视图：{t}",
                         f"灰线 = GT 相机中心（GT 世界系 x-y 平面）；彩色点 = 该阶段的相机中心经 Sim3 对齐后的位置，颜色 = 逐位姿误差（cm）。"
                         f"ATE = {s[f'ate_{t}_m']:.4f} m（{s['n_poses'][t]} 个位姿）。"
                         + ("该阶段用 traj_est.tum 全部帧，ATE 用 evo（与 ate.json 相同）。" if t == "full" else
                            "关键帧阶段用 Umeyama Sim3，按纳秒时间戳精确匹配 GT。")
                         + ("kf_init 是每个关键帧刚加入时的位姿（运动模型给的初值，即上一关键帧的位姿；init 的 15 个关键帧是单位阵），"
                            "只取最终保留的 205 个关键帧（removed=False）。" if t == "kf_init" else "")))
    sections += [
        ("B4_stage_ate.png", "B4 五个阶段的 ATE",
         f"柱 = 各阶段 ATE（m）。虚线 = 论文 V101 完整 SLAM {L.PAPER_REF['full_m']} m，点线 = 论文只跑前端（odometry）{L.PAPER_REF['odometry_m']} m。"
         f"本 run：frontend_end {s['ate_frontend_end_m']:.4f} m（论文前端值的 {s['ate_frontend_end_over_paper_odometry']:.3f} 倍），"
         f"full {s['ate_full_m']:.4f} m（论文完整值的 {s['ate_full_over_paper_full']:.3f} 倍）。"),
        ("B5_error_timeline.png", "B5 误差时间线（横轴 fid）",
         "第 1 行：最终逐帧误差（绿线，full）和各阶段关键帧误差（各阶段各自 Sim3 对齐），黑色三角 = 误差最大的 10 帧，灰色竖带标出它们的 fid 范围。"
         "第 2 行：运动滤波 flow_mean（蓝 = 接收、灰 = 拒绝，红线 = 阈值），底部绿色刻度 = 最终关键帧。"
         "第 3 行：每个最终关键帧在其最后一次前端 BA（gid fe 中它仍是活动边端点的最后一次 BA）时的活动边数（蓝点）和这些边 weight_mean 的均值（橙点），"
         "点线 = 全体第 10 百分位（few_edges / low_confidence 的阈值）；浅色线是它在整个前端生命期内的中位数，仅作参照。"
         f"第 4 行：BA 的 GT 效果，只对 dump 中有完整 BA 前后位姿的 {s['ba_gt_n_calls']} 次调用（dense/ba_*.npz）：窗口内相邻关键帧对的平均旋转 RPE，"
         "after / before 比值，线段 = BA 窗口的 fid 范围，红虚线 = 1.05（超过记为 ba_gt_worse），黑边圆点 = ba_gt_worse。"
         "第 5 行：T-005 的对极误差采样点（只取 init / frontend 的边）：灰点 = 每条边的加权中位数，横线 = 每个采样调用的加权中位数。"),
        ("B5_error_budget.png", "B5 误差总账（瀑布图）",
         f"kf_init → frontend_end → backend1_end → backend2_end → full。绿色 = 该阶段使 ATE 下降，红色 = 上升。"
         f"backend_reduction_frac = 1 − be2/fe = {s['backend_reduction_frac']:.4f}；filler_delta_m = full − be2 = {s['filler_delta_m']:+.5f} m。"
         "注意 full 是全部帧（另做一次 Sim3），前四个阶段只算关键帧。"),
    ]
    body = []
    for name, title, text in sections:
        body.append(f"<h2>{html.escape(title)}</h2>\n<figure><img src=\"{name}\" alt=\"{name}\">"
                    f"<figcaption>{name}</figcaption></figure>\n<p>{text}</p>")
    page = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8"><title>T-007 BA 前后修正与误差总账（V1_01_easy，T-004 probe_r0）</title>
<style>
body{{font-family:"Microsoft YaHei",Segoe UI,Arial,sans-serif;max-width:1500px;margin:16px auto;padding:0 12px;color:#222;line-height:1.55}}
img{{max-width:100%;border:1px solid #ddd}} figure{{margin:10px 0}} figcaption{{font-size:12px;color:#666}}
table{{border-collapse:collapse;font-size:13px}} td,th{{border:1px solid #ccc;padding:2px 6px;text-align:right}}
code{{background:#f3f3f3;padding:0 3px}} h2{{border-bottom:2px solid #ddd;margin-top:34px}}
</style></head><body>
<h1>T-007 BA 前后修正与误差总账</h1>
<p>输入：<code>results/T-004/probe_r0/</code>（V1_01_easy 单目，probe L1，probe_spec v1）。只读分析，没有重跑 SLAM。
GT：<code>tools/droid_probe/gt.py</code> 默认约定 <code>droid_cam0</code>（probe_spec 勘误 v1.1）。ATE 一律是相机中心对 GT 文件的 x y z（Sim3 对齐，纳秒时间戳精确匹配）；
full 用 evo APE（translation_part，align=True，correct_scale=True），与 ate.json 相同。
脚本：<code>scripts/T-007_lib.py</code>、<code>T-007_analyze.py</code>（metrics.json、error_budget.csv）、<code>T-007_figures.py</code>（图）、<code>T-007_index.py</code>（本页）、<code>T-007_job.sh</code>。</p>
<p>判据（ticket）：support = 加权 BA 残差在 ≥ 95% 的 BA 调用中下降，且最终轨迹能由导出重建（≤ 1e-4）。
本 run：<code>ba_resid_decrease_frac</code> = {s['ba_resid_decrease_frac']:.6f}，重建 <code>recon_ok</code> = {s['recon_ok']}
（fill.npz 的 T_cw_final 对 traj_est.tum 位置最大差 {s['recon_max_abs_pos_diff']:.2e}）→ verdict = <b>{s['verdict']}</b>。</p>
<h2>误差总账（error_budget.csv）</h2>
<table><tr><th>stage</th><th>ate_rmse_m</th><th>delta_from_prev_m</th><th>n_poses</th></tr>
{''.join(rows_stage)}</table>
<p>backend_reduction_frac = {s['backend_reduction_frac']:.4f}，filler_delta_m = {s['filler_delta_m']:+.6f}，
论文参考 full {L.PAPER_REF['full_m']} m / odometry {L.PAPER_REF['odometry_m']} m。</p>
<h2>BA 残差下降（按 phase）</h2>
<table><tr><th>phase</th><th>BA 次数</th><th>下降次数</th><th>ba_resid_decrease_frac</th><th>resid_w 前 中位数</th><th>resid_w 后 中位数</th></tr>
{''.join(rows_ba)}</table>
<p>BA 的 GT 效果（旋转 RPE，相邻关键帧对，只在有完整前后位姿的 {s['ba_gt_n_calls']} 次调用上）：ba_gt_worse_frac = {s['ba_gt_worse_frac']:.4f}
（{s['ba_gt_n_worse']} 次）；按 phase：{html.escape(', '.join(f"{k} {v['n_worse']}/{v['n']}" for k, v in gtph.items()))}。</p>
<h2>误差最大的 10 帧与模块标记</h2>
<p>最近关键帧 = 最终关键帧中 fid 最接近的一个（距离相同取较早的）；包围区间 = [≤ fid 的最后一个关键帧, > fid 的第一个关键帧]。
motion_filter_gap 阈值 = 2 × 关键帧间隔中位数 = {s['kf_gap_threshold_fid']:.0f}；few_edges 阈值（活动边数 p10）= {s['kf_n_edges_p10']:.1f}；
low_confidence 阈值（weight_mean 均值 p10）= {s['kf_conf_p10']:.2e}；ba_gt_worse 看包含最近关键帧的有 GT 效果的 BA 调用。</p>
<table><tr><th>fid</th><th>err_m</th><th>最近 kf</th><th>包围区间（间隔）</th><th>最后前端 BA 活动边</th><th>weight_mean 均值</th><th>worse/调用</th>
<th>motion_filter_gap</th><th>low_confidence</th><th>ba_gt_worse</th><th>few_edges</th><th>最近 kf 误差 fe / be2 (m)</th></tr>
{''.join(rows_top)}</table>
{chr(10).join(body)}
</body></html>
"""
    (L.FIG / "index.html").write_text(page, encoding="utf-8")
    print("wrote index.html with", len(sections), "figures")


if __name__ == "__main__":
    main()
