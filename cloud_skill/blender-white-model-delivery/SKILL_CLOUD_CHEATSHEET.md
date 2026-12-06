# Blender 白模云端速查卡（V12.10｜零降质全红线）

> 默认先读本卡（省 ~3.5 万 Token、防降智），**保留全红线与 V12.9 API**；特例见文末索引。

## 1. 0-Token 解耦流水线（勿在 Agent 内渲染封包）
1. **看预跑图**：已 0-Token 跑完 `v125_prepass.py` + `scaffold_build.py`（存 `_scratch/build_scene.py`）+ 640p `_scratch/scaffold_preview/preview_*.jpg`。先 `read_file` `ref_grid_12f.png`（暗景加看 CLAHE）+ `preview_1.jpg`，查 `summary.warnings`。
2. **增量改 `build_scene.py`（硬上限 `≤35KB`/800行！）**：禁手写 `100KB` 巨型脚本，用 `previs_sets`/`previs_props`/字典表；禁 `pre_audit1..6` 循环（最多 1 次预检即调 `finalize_and_solve_scene`；躯干/腿重叠先拉开 XY 站距 `10–25cm`）。
3. **640p 快检（~3s）**：
   - `fast_preview.py --source <orig> --blend <bl> --out-dir <_scratch/fast_preview> --cuts "<c>" --max-frames <N> --scale 35 [--closeups] [--orbit-3d --orbit-frame F]`（卧姿必 `--orbit-3d`）
   - 局部审：`audit_blend_redlines.py --step 1 --strict --tier <T> --frame-range F0:F1`
   - **2 次熔断**：同问题微调 2 次无效即根因重构；禁 `except: pass`。
4. **过全帧硬门禁即退出**：
   - `audit_alignment_2d.py --step 1 --strict`（头`≤3%W`/肩`≤4%`/腕`≤5%`/高低零颠倒）
   - `audit_blend_redlines.py --step 1 --strict --tier <T> [--contacts-json c.json] --json-out <_scratch/audit_report.json>` → 必须 **`AUDIT_REDLINES_OK`（`error_count==0`）** 且 `read_file` 核验最新 `fast_preview` 与 3× 特写。
   - **默认 `--auto-pack`**：保存 0 错 `.blend` + 匹配 SHA 的 `audit_report.json` 后**直接退出**！外层 Python 0-Token 自动跑 `compose_videos` → `export_scene_json` → `build_and_check_package` → `qa_compare_motion` → 旗舰裁判 `visual_critic_judge.py`。

## 2. 六大红线 + Guard（`step=1 --strict` 一票否决）
- **① 零穿模**：全员/群演、动态 `hide_render` 载具/滑轮、道具陷地、家具与单网格自穿（**Guard H**）全 `0`。
- **② 零脱节**：11 项必需肢体非隐藏 + 全关节球 + 纯旋转 IK + 50° 腕锥 + `0` 空集合。
- **③ 镜头**：`setup_soft_ao_scene(..., samples=8)`，`≥1080p`，对齐黑边；切镜用 `timeline_markers` + 末帧 `CONSTANT`；固定/缓推镜 **`camera_sign_flips==0`**。
- **④ 站位流畅**：`(u,v)`/景深/朝向/`头.rot_y` 同步；**J1** 切镜首尾内帧零抽搐；**J2** 头 `≤18°/f`（平滑 `≤2.5°/f`）；**J3** 禁框高直映根骨 Y（同镜 `≥3` 次 `≥8cm` 折返拦截）。
- **⑤ 色卡**：全员 `胸口面片`/`眼睛面片` 纯白 **`ROLE_MARKER_WHITE`**；身前道具明黄 **`PROP_FRONT_YELLOW`**；五色 `ROLE_RED/BLUE/GREEN/YELLOW/PURPLE`（多人持黄道具主角避开 `ROLE_YELLOW`）。
- **⑥ 道具物理**：
  - **G/G2**：饮用杯口 `+Z` 朝脸；非切镜欧拉翻转 `≤35°`（`to_euler('XYZ', prev)`）。
  - **K1+K2**：运动手持距球手 **`≤6.0mm`**；静止物在手（`≤6.0mm`）或落桌/地（`≤2.5cm`），禁悬空。
  - **L（`cup/mug/bowl/茶碗/水杯/茶杯`）**：倾倒（`tilt≥12°`）贴脸沿低于嘴 **`>7.5cm`** 过低（**下放前先回平**）；杯口中心高于眼片 **`>0.8cm`** 或贴脸沿 **`>0.2cm`** 挡眼。

## 3. 核心 V12.9 API（禁猜参数名）
- **人偶**：`bk.create_blockman(name, body_rgba=bk.PALETTE["ROLE_BLUE"], silhouette="volumetric_v12", with_hands=True, hand_style="ball", use_arm_ik=True, hair_style="short|bob|ponytail|bun|hat|helmet")`
- **彩色 3D 场景（禁黑白灰盒）**：
  - `previs_autoset.build_auto_set(bundle, shot_key=...)`
  - 8 预设 `previs_sets.build_preset_set(name, zone_tag="S1")`：`chinese_tea_bedroom` / `colonial_banquet_courtyard` / `colonial_hotel_corridor` / `retro_hk_office` / `modern_living_room` / `coastal_highway` / `night_city_road` / `shopping_mall_atrium`
  - V12 `bmesh` 道具（禁裸方盒）：`previs_props.add_{motorcycle|car|chair|table|handheld_cup|smartphone|handheld_footwear|handheld_bag|layered_tree}_prop(...)`
- **相机/走位/群演**：`mr.apply_camera_track_to_scene(...)`；`mr.apply_pinned_walk_from_mocap_track(arm, track, f_lo, f_hi, mocap_doc=mocap, shot_f0=...)`；`path_solver_v12.solve_multi_actor_paths_qp(...)`（`d_min≥0.48m`）；`fill_track_gaps_spline(...)`；宴会/散场须 `≥8–10` 错峰路人沿真实 `-Y/+Y` 或 `X` 穿行。
- **零缝抓握 & 对位（禁 `if f<F_GRASP` 闪现）**：
  - `lm = bk.get_head_landmarks_world(arm)`（`eye_world / mouth_world / chin_world`）
  - `bk.project_world_to_uv(cam, pt, scene)` / `bk.unproject_uv_to_world(cam, u, v, depth_plane_y=...)`
  - 软体/不规则物：先 `bk.carve_palm_cradle(prop, cradle_center_local=..., hand_radius_m=0.046, clearance_m=0.0012)` 再 `bk.attach_prop_to_hand_frames(prop, arm, side="R", f_start=1, f_end=N, local_dir=(0,0,1), clearance_m=0.0008)`
  - 桌取→举口→放回：`bk.bind_prop_to_ball_hand_curve(arm, side, prop, prop_poses, f_grasp, f_release, grip_dir_local=..., grip_anchor_local=..., clearance_m=0.0008, approach_frames=14, retreat_frames=14, cap_approach_z=True, lock_approach_retreat=True)`
- **挽臂 & 卧姿**：`bk.apply_high_crossed_arm_hook(arm_a, side_a, arm_b, side_b, f_start, f_end, gap_m=0.004, hook_lift_m=0.095, fwd_bias_m=0.065)`（高于底黑边）；卧姿沿床长横/斜平贴 + 肘撑抱枕，禁侧歪 50°。
- **求解（大群演传 `active_prefixes` 快 52×）**：`bk.finalize_and_solve_scene(arm_objs, cut_frames=CUTS, contacts_spec=contacts, tier=TIER, active_prefixes=[...])`；单调臂 `f_range=(f0, f1)`。

## 4. 按需查全文索引
- 交付/18 根因/动捕细则：`blender-white-model-delivery/SKILL.md`
- 地形 `previs_terrain` / 弯曲 VFX `previs_vfx` / 特技：`blender-previs-craft/SKILL.md`
- 客户指定五指手：`blender-hand-animation/SKILL.md`（`hand_style="five_finger"`）
- 连续 2 次失败根因排查：`systematic-debugging/SKILL.md`
- 商用单：`--license-mode commercial`（`rtmw3d` + `blender-json`）
