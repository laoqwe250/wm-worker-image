# Blender 白模云端速查卡（V12.12｜真动捕只读底座 + 极速补丁层）

> **铁律（又快又像原片）**：`scaffold_build.py` 是 **SHA-256 锁定的只读真动捕底座**（已自动跑完 GVHMR 钉地步态 + SMPL-24 / RTMW3D-X 全身 3D 脊柱/头/双臂 IK + VGGT 零翻转相机 + MoGe-2 彩色场景 + 求解前防重叠推开）。**严禁修改 `scaffold_build.py` 或新建 100 KB `build_scene.py`！** 你**只编辑 `_scratch/director_patch.py`**（硬上限 `G1/G2 ≤ 14 KB`，`G3/G4 ≤ 20 KB`）。

## 1. 极速 4 步出片（勿在 Agent 内跑 1080p 渲染封包！）
1. **看预跑图（1 次并行 `read_file`）**：
   - 同时读 `ref_grid_12f.png`（暗景加看 CLAHE）+ `_scratch/scaffold_preview/preview_1.jpg` + `_scratch/director_patch.py`（内含全片 `track_id` 帧段清单）。
2. **只编辑 `_scratch/director_patch.py`（4 个钩子，~150–350 行）**：
   - `customize_cuts_and_actors(cuts, actor_specs, mocap_doc)`：补漏/合假切镜；改 `prefix/color_key/hair_style/garment/scale/enabled/add_cap`；**用 `sp["track_spans"] = [(f0, f1, track_id), ...]` 把跨切镜的同人动捕轨串起来**（保留真实 3D 动作，省 80% 代码！）。
   - `customize_scene(scene, shot_ranges, v125_dir) -> bool`：返回 `True` 用 `ps.build_preset_set(...)` / `previs_terrain` 替代默认底景，或返回 `False` 在 `previs_autoset` 上叠加 `pp.add_*_prop(...)`（禁裸灰盒/卡通空壳，贴合原片明暗质感）。
   - `customize_camera_and_acting(scene, cam_obj, actors, shot_ranges, mocap_doc, helpers)`：**在真实 3D 动捕之上**微调机位景别/头顶留白（**严禁把原片画内主角丢出画外！**），叠加关键交互（捂嘴/掐脖/扶肩/背转 180°/C² 明黄道具/弯曲 VFX 丝带），返回 `contacts_spec` 列表保护近身抓握。
   - `post_solve_polish(scene, cam_obj, actors, cuts)`：可选微量终修。
   - 执行重建：`blender -b --factory-startup -y --python-exit-code 1 -P _scratch/scaffold_build.py`（先快速看构图可加 `WM_SCAFFOLD_SKIP_SOLVE=1`，仅 ~5 秒！）。
3. **640p 快检（~3s，最多 1–2 轮）**：
   - `fast_preview.py --source <orig> --blend <bl> --out-dir <_scratch/fast_preview> --cuts "<c>" --max-frames <N> --scale 35 [--closeups] [--orbit-3d --orbit-frame F]`
   - **禁 `pre_audit1..6` 循环**；同问题微调 2 次无效即根因重构；禁 `except: pass`。
4. **全帧审计过关即退出（残余 ≤20 帧小错外层会自动 0-Token `auto_polish_residuals.py` 收尾！）**：
   - 跑 `audit_blend_redlines.py --step 1 --strict --tier <T> [--contacts-json c.json] --json-out <_scratch/audit_report.json>`（如过关 `AUDIT_REDLINES_OK` 且已 `read_file` 最新 `fast_preview`，**立即退出**！外层 Python 0-Token 自动释放并发位并跑 `compose_videos` → `export_scene_json` → `build_and_check_package` → `qa_compare_motion` → 视觉裁判 `visual_critic_judge.py`）。

## 2. 六大红线 + Guard（`step=1 --strict` 一票否决）
- **① 零穿模**：全员/群演、动态 `hide_render` 载具/滑轮、道具陷地、家具、单网格自穿（**Guard H**）全 `0`。
- **② 零脱节**：11 项必需肢体完整 + 全关节球 + 纯旋转 IK + 50° 腕锥 + `0` 空集合。
- **③ 镜头与全员入画**：`≥1080p`、对齐黑边、`timeline_markers` + 末帧 `CONSTANT`、`camera_sign_flips==0`；**原片在画内的双人/三人主角必须完整入画，禁丢出画外只留半截手臂！**
- **④ 站位流畅**：`(u,v)`/景深/正背朝向/`头.rot_y` 同步；**J1** 切镜首尾内帧零抽搐；**J2** 头 `≤18°/f`；**J3** 禁框高直映根骨 Y（同镜 `≥3` 次 `≥8cm` 折返拦截）。
- **⑤ 色卡**：全员 `胸口面片`/`眼睛面片` 纯白 **`ROLE_MARKER_WHITE`**；身前道具明黄 **`PROP_FRONT_YELLOW`**；五色 `ROLE_1_RED/2_BLUE/3_GREEN/4_YELLOW/5_PURPLE`（持黄道具主角避开黄色）。
- **⑥ 道具物理**：**G/G2** 杯口 `+Z` 朝脸、非切镜翻转 `≤35°`；**K1+K2** 运动/静止手持距球手 **`≤6.0mm`**，未握物落桌/地 **`≤2.5cm`**；**L（杯/碗）** 倾倒贴脸沿低于嘴 `≤7.5cm`、杯口中心高于眼 `≤0.8cm`、贴脸沿 `≤0.2cm`（下放前先回平）。

## 3. 核心 Helpers & API（禁猜参数名）
- **`helpers`（直传 `customize_camera_and_acting`）**：`set_cam(cam, loc, target, lens_mm, f)` · `set_ctrl(arm, "CTRL_手_IK.R"|"CTRL_肘_Pole.R", wpt, f)` · `get_bone_w(arm, bn, f, tail=False)` · `place_actor(arm, x, y, yaw_deg, f, z=0)` · `set_head_ypr(arm, yaw, pitch, roll, f)` · `hide_actor_frames(arm, f0, f1)`
- **8 套预设 `ps.build_preset_set(name, zone_tag="S1")`**：`chinese_tea_bedroom` / `colonial_banquet_courtyard` / `colonial_hotel_corridor` / `retro_hk_office` / `modern_living_room` / `coastal_highway` / `night_city_road` / `shopping_mall_atrium`
- **V12 道具**：`pp.add_{motorcycle|car|chair|table|handheld_cup|smartphone|handheld_footwear|handheld_bag|layered_tree}_prop(...)`
- **地形 & 丝带**：`previs_terrain`（低模起伏山体/雪坡/岩壁）· `previs_vfx`（弯曲渐细丝带/刀光，禁硬直棍）
- **零缝抓握 & 对位**：`bk.get_head_landmarks_world(arm)` · `bk.project_world_to_uv(cam, pt, sc)` · `bk.unproject_uv_to_world(cam, u, v, depth_plane_y=...)` · `bk.carve_palm_cradle(...)` + `bk.attach_prop_to_hand_frames(...)` · `bk.bind_prop_to_ball_hand_curve(...)` · `bk.apply_high_crossed_arm_hook(...)`
- **特例全文索引**：`SKILL.md` / `blender-previs-craft/SKILL.md` / `blender-hand-animation/SKILL.md`（仅客户要求五指手）
