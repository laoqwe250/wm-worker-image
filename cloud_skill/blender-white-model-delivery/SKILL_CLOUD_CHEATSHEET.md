# Blender 白模云端速查卡（V12.15｜极速求解 + 外层解耦 + 零降质红线）

> **铁律（又快又像原片，零改动作）**：`scaffold_build.py` 是 **SHA-256 锁定的只读真动捕底座**（已自动驱动 GVHMR 钉地步态 + SMPL-24 / RTMW3D-X 全身 3D 脊柱/头/双臂 IK + VGGT 零翻转相机 + MoGe-2 彩色场景）。**严禁修改 `scaffold_build.py` 或新建 `build_scene.py`！** 只编辑 `_scratch/director_patch.py`（硬上限 `G1/G2 ≤ 16 KB`，`G3/G4 ≤ 32 KB`）。

## 1. 极速 3 步出片（求解与 1080p 渲染全部由外层 0-Token 自动跑！）
1. **看预跑图（1 次并行 `read_file`）**：
   - 同时读 `ref_grid_12f.png`（暗景加看 CLAHE）+ `_scratch/scaffold_preview/preview_1.jpg` + `_scratch/director_patch.py`（含 `track_id` 帧段清单）。
2. **只编辑 `_scratch/director_patch.py`（4 个钩子，~200–650 行）**：
   - `customize_cuts_and_actors(cuts, actor_specs, mocap_doc)`：补漏/合假切镜；改 `prefix/color_key/hair_style/garment/scale/enabled/add_cap`；**用 `sp["track_spans"] = [(f0, f1, track_id), ...]` 串起跨切镜同人动捕轨**。
   - `customize_scene(scene, shot_ranges, v125_dir) -> bool`：返回 `True` 用 `ps.build_preset_set(...)` / `previs_terrain` 替代默认底景，或返回 `False` 在 `previs_autoset` 上叠加 `pp.add_*_prop(...)`（禁裸灰盒/卡通空壳，贴合原片明暗质感）。
   - `customize_camera_and_acting(scene, cam_obj, actors, shot_ranges, mocap_doc, helpers)`：**在真实 3D 动捕之上**微调机位景别/头顶留白（**原片画内主角必须完整入画，禁丢出画外！**），叠加关键交互（捂嘴/掐脖/扶肩/背转 180°/C² 明黄道具/弯曲 VFX 丝带），注意脚底 `z >= 0`、非接触双人保持合理 XY 站距、返回 `contacts_spec`（建议含 `name`）。
   - `post_solve_polish(scene, cam_obj, actors, cuts)`：可选微量终修。
3. **`~8s` 快速预览验收后直接退出！**
   - 环境已自动预设 **`WM_SCAFFOLD_SKIP_SOLVE=1`**（**勿手动改 `0` 在 Agent 内空等 5 分钟求解！**）：
     - 重建（`~8s`）：`blender -b --factory-startup -y --python-exit-code 1 -P _scratch/scaffold_build.py`
     - 快检（`~3s`）：`fast_preview.py --source <orig> --blend <bl> --out-dir <_scratch/fast_preview> --cuts "<c>" --max-frames <N> --scale 35 [--closeups] [--orbit-3d --orbit-frame F]`
   - 用 `read_file` 确认 640p 预览构图/全员入画/场景/手势/朝向全部满意后**立即退出**！外层 Python 自动释放并发位并 0-Token 执行：**完整 `finalize_and_solve_scene()`（唯一 1 次）→ 全帧 `step=1 --strict` 严格红线审计（仅对 `≤2cm` 脚底/踝球纯数值陷地做 C¹ 无感贴地，绝不篡改手臂/动作；道具高速挥动须满足连续 3 帧刚性同手光滑弧线）→ 1080p 渲染封包 → 独立视觉裁判**（若有残留报错或裁判打回，会进入 2–4 分钟精简定点返工）。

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
