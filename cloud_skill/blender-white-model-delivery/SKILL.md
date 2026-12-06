---
name: blender-white-model-delivery
description: >-
  End-to-end Blender 3D white-model (Previs / Blockout) video production and V1.1 formal delivery
  packaging workflow (V12.0 Golden Stack: BoT-SORT+OSNet/96D Re-ID + GVHMR/RTMW3D-X Dual-Mode Mocap
  + MoGe-2 Metric Geometry + Sculpted volumetric_v12 Ball-Hand Rig + Multi-Part Prop Library;
  V12.5: one-shot v125_prepass.py perception pre-pass, GVHMR->shot-world alignment, leg-proportion
  retargeting + foot-contact pinning (no moonwalk, no crouch walk), multi-actor QP paths, off-screen
  splines, VGGT 3-tier camera filter, auto colored sets from MoGe-2 planes / palette / YOLO-World layout,
  body/hair/garment mapping, on-demand AI hero props).
  Trigger whenever the user provides a reference video clip or asks to make a Blender white model
  (视频白模 / 白模视频 / 试稿白模 / 白模交付包 / 对比视频 / .blend 交付包). Auto-classifies clips into
  4 speed/precision tiers (G1–G4), enforces the 6 Studio Audit Red Lines (incl. animated parented
  vehicle/skate BVH & body-part completeness), 26-bone sculpted volumetric_v12 mannequin with smooth
  matte ball hands (default; volumetric_v6 & 46-bone five-finger preserved), switchable
  --mocap-backend auto|gvhmr|rtmw3d & --depth-backend auto|moge2|dav2, colored multi-depth 3D sets,
  0-sign-flip smooth cameras, single-curve continuous prop trajectories, Wx2H lossless-audio output,
  <0.1mm verified scene.json reconstruction, and full V1.1 ZIP + SHA-256 + eyes-on visual QA.
---

# Blender 视频白模制作与 V1.1 标准交付包工作流（V12.5：一键感知预处理 + GVHMR 世界对齐 + 防滑步不蹲走 + 三档相机 + 自动彩色布景）

每当用户发来一段原视频要求制作“视频白模 / 试稿白模 / Blender 白模交付包”时，**必须按 V12.0 黄金技术栈（跨出画 Re-ID + `GVHMR`/`RTMW3D-X` 双模动捕 + `MoGe-2` 度量焦段/地平面 + 2D 反投影硬对位 + `volumetric_v12` 曲面哑光球手人偶 + `previs_props.py` 多部件低面数载具/家具/手持道具 + 彩色精细 3D 建筑/地貌布景 + 零抽搐零跳变）执行；绝不能只看退出码 `0` 糊弄交片，必须逐帧目视验片确认“动作对得上、镜头稳如磐石、背景精致有层次、任意新账号 4090 一键完全复现”！**

> [!CAUTION]
> **审核不过一票否决六大硬门槛（V8.1 永久铁律，全组别交片前逐项必过，任一项超标禁止出片！）**
> 0. **`0对位硬门槛`（`audit_alignment_2d.py --strict` — 把“对得上”变成与穿模同级的硬指标！）**：
>    - 逐帧把 Blender 3D 角色的头、肩、肘、腕、髋投影到相机画幅（含 CinemaScope 黑边有效画幅 `active_box`），直接对比 RTMW3D 原片 2D 关键点（人物背对镜头时自动跳过正面人脸角检查防误报）：
>      - **头部 2D 偏差**：均值 **`<= 3.0%` 画面宽度**（1920p 约 `<= 57.6 px`），P90 `<= 4.5%`；原片头部移动 `>= 80px` 时白模头位移不得低于原片 `55%`（彻底杜绝头僵死不动！）；多角色上下高低关系严禁颠倒！
>      - **肩部 2D 偏差**：均值 **`<= 4.0%`**；**可见手腕 2D 偏差**：均值 **`<= 5.0%`**！
>      - **三轴转头方向（Yaw / Pitch / Roll）**：由 68 点人脸+耳眼关键点解算，零相位 Savitzky-Golay 低通滤波（禁止激进限幅/减帧），三轴误差 **`<= 20°`** 且方向正相关！
>    - 必须生成 **`alignment_overlay.jpg`**（绿框原片关键点 vs 青/品红圆圈白模投影 + 黄色误差线），肉眼核验无漂移才准渲染封包！
> 1. **`1穿模`（严禁穿模、陷地、肢体抽搐与悬空假碰 —— 推行“贴住但不穿”紧贴准则）**：双脚调用 `clamp_character_above_ground()` 防陷地；挽手/端杯/拥抱等按原片 2D 关键点摆位，调用 `mocap_retarget.solve_tight_underarm_link()` / `tangent_hand_on_sphere()` 达成 `2mm–8mm` 紧贴且 `0` BVH 穿模。封包前必过加速版 `audit_blend_redlines.py --step 1 --strict`（预分组宽相 15× 提速，约 16–23s，位级精确 `0 CLIP, 0 FLOOR PEN, 0 TWITCH`）。
> 2. **`2胳膊分离 & V12.0 曲面球手人偶`（26 骨骼超椭圆收腰躯干 + 肌肉饱满胶囊四肢 + 贴合曲面纯白胸贴 + 干净球手 + 实时 IK）**：统一默认使用 `bk.create_blockman(..., silhouette="volumetric_v12", with_hands=True, hand_style="ball", use_arm_ik=True, hair_scale=..., sleeve_scale=..., garment=...)`（`volumetric_v6` 100% 保留向后兼容；`腕球.L/R` 衔接平滑球形手 `手掌.L/R`，无杂乱穿插手指、网格精简、BVH 与 `<0.1mm` `scene.json` 重建极速；仅当用户明确要求五指细部时才传 `hand_style="five_finger"`），配合纯旋转 `solve_arm_ik()`（`pb.scale` 永锁 `1.0`）。`audit_blend_redlines.py` 同时硬核校验 11 项必需肢体网格完整性（`头/躯干/骨盆/胸口面片/眼睛面片/上臂/前臂/手掌/大腿/小腿/脚` 严禁缺失或静态隐藏）。
> 3. **`3镜头不到位 + 原画幅黑边对齐`（2D 反投影相机+焦段+身高联合求解 + 自动黑边留白）**：
>    - 用 `mocap_retarget.fit_shot_camera_and_heroes_v7()` 结合实测 2D 头/肩/髋跨度反解焦段 `lens_mm`、角色相对身高 `scale`、机位高度/俯仰及每帧落地根节点 `(X, Y, Z=0)`，禁止手填死坐标导致镜头出画或高低颠倒！
>    - 宽银幕带黑边原片（如 `1920×1080` 内有效画面 `1920×816` 留上下各 `132px` 黑边）：Blender 按精确有效画幅 `1920×816` 渲染，`compose_videos.py` 与 `fast_preview.py` 自动检测 `cropdetect` 并精确补回纯黑上下黑边对齐 `1920×1080`！
>    - 渲染采用 **`bk.setup_soft_ao_scene(..., samples=8)`（V11.1 EEVEE 8 采样极速柔光三点照明 + Raytraced Fast-GI AO + 材质缝隙 AO，比 12 采样快 ~30% 且纯色白模画质零损失）**。
> 4. **`4站位与彩色精细 3D 背景还原`（严禁黑白色灰盒糊弄背景！优先 1 行调用 `previs_sets.py` 预设库省 40% Token！）**：
>    - **优先 1 行调用 [`previs_sets.py`](./scripts/previs_sets.py)**（`import previs_sets as ps; ps.build_preset_set("<预设名>", zone_tag="S1")`）直接搭建彩色多层次高精 3D 场景，再补充原片特异前景道具，彻底免去从零手写 250 行建房代码（内置 8 套影视级预设：`chinese_tea_bedroom`、`colonial_banquet_courtyard`、`colonial_hotel_corridor`、`retro_hk_office`、`modern_living_room`、`coastal_highway`、`night_city_road`、`shopping_mall_atrium`）！
>    - **绝对禁止黑白色/全灰单调简陋背景！** 每个场景必须按原片真实建筑、自然地貌与灯光气氛搭建层次丰富的**彩色精细 3D 场景**（如：酒店米黄石柱门廊+暖光格子窗+绿棕榈盆栽、复古港风柚木嵌板办公室+百叶窗晴光+相框绿植、中式红木格栅茶室+暖灯竹帘+丝绸软枕、海岸蓝天碧海+金色沙滩+木麻黄绿林、夜间靛蓝天空+金黄双实线+钢护栏暖光路灯、商场彩色门店招牌+采光穹顶桁架+绿植长椅餐桌）。
>    - 严禁用一堆大灰球或漂浮圆点充当树篱/灯光；背景宾客用 `unproject_crowd_track_to_world()` 从 `mocap_raw.json` 真实多人轨迹反投影放置并做 C² 平滑防抽搐。
> 5. **`5核心语义色卡铁律`（`audit_blend_redlines.py` 逐网格全检，0 豁免！）**：
>    - **胸贴与眼睛（`胸口面片`/`眼睛面片`）**：强制纯白色 `ROLE_MARKER_WHITE` `(0.96, 0.96, 0.96, 1.0)`！
>    - **身前交互道具（水杯/茶杯/布包/面包/衣物/手机等）**：强制明黄色 `PROP_FRONT_YELLOW`！
>    - **全部人物（主角 + 群演）**：**严格使用红、蓝、绿、黄、紫五色**（`ROLE_RED`/`ROLE_BLUE`/`ROLE_GREEN`/`ROLE_YELLOW`/`ROLE_PURPLE`），严禁给群演使用灰/棕/泥土色导致与背景混淆！
>    - **静态环境色彩规范**：采用贴合原片真实材质与光照的自然分层配色（米白/暖砂石、红木/柚木/橡木棕、天空海面自然蓝、自然深绿/橄榄绿植被、暖黄灯光、商场柔和门店色等），保持低中饱和度不抢夺五色高亮主角视觉焦点，**绝不做成枯燥的黑白灰片！**
>    - 包名严禁 `clip_` 占位；`meta/README.md` 严禁写“已知问题：无”；ZIP 必含 `<2mm` 实测 `meta/reconstruction_report.json` 且 0 空集合！
> 6. **`6极速提速 & 跨账号 4090 多机完全可复现规范`**：
>    - 严禁在任何建片或调度脚本中硬编码个人路径或单一 OAuth 槽位；
>    - 所有云端 GPU 节点通过无账号依赖的幂等引导脚本 `bootstrap_v8_worker.sh`（内置 `curl -fSL` 14s 极速预下载 `rtmw3d-x` ONNX，提速 80×，自动装配 Blender 5.3.0 + EGL + 冒烟自检 `V8_WORKER_READY_OK`）与可移植无账号工具包 `v8_portable_worker_kit.tar.gz` 驱动；
>    - 多机并行调度器 `run_v8_cluster_batch.py` 内置 SSH `set_keepalive(15)` + 5 次指数退避重连，配合 `qa_compare_motion.py --skip-pose-align`（5 秒极速出 QA 拼图，告别 7 分钟冗余 CPU YOLO 重算，单条提速 70×！）；跑完即 `manage_runpod_pods.py --down` 彻底销毁至 `\$0.00/hr`。

---

## V12.0 黄金技术栈动捕 + 场景度量几何 + 2D 反投影对位标准管线（GPU 极速执行）

- **模块依赖自检**：`python scripts/mocap_v12_backends.py --check`（输出 RTMW3D / BoT-SORT / MoGe-2 / GVHMR+SMPL 就绪状态 JSON）。
- **授权与合规切换铁律**：
  - **个人/科研非商单（默认 `auto`）**：自动启用 `BoT-SORT+OSNet`（+ 240 帧 96 维 CIE-LAB/HSV 跨出画休眠库合并）+ `GVHMR`（SIGGRAPH Asia，世界坐标重力对齐/防滑步，**仅限非商单！受控 `SMPL/SMPL-X` 权重严禁打入公开 Docker 镜像，必须从私有 Cloudflare R2 拉取**）融合 `RTMW3D-X`（原 `body_3d`/`body_2d`/`body_conf` 完整保留，V11.7d 底边手腕迟滞滤波零破坏！）+ `MoGe-2`（MIT，真实度量深度 + 精确水平 FOV/焦段 mm + RANSAC 地平面）。说明：`GVHMR demo.py` 单次输出主追踪人物，次要角色自动无缝沿用 `RTMW3D-X + Re-ID + MoGe-2`。
  - **商业项目一键切回纯开源**：传 `--mocap-backend rtmw3d`（100% 避开 GVHMR/SMPL 非商授权）。
  - **零静默降级**：显式指定 `--mocap-backend gvhmr`、`--depth-backend moge2` 或 `--reid botsort` 时，若依赖/权重缺失会**立刻报错退出**，绝不静默回退。

```bash
# 1) GPU V12 动捕（Re-ID + GVHMR/RTMW3D-X 双模融合 + MoGe-2 真实焦段/地平面 + MediaPipe 手部 + 自动黑边检测）
python scripts/mocap_extract.py --video <原片.mp4> --out-dir <work_dir> --cuts "<切镜帧>" \
  --mocap-backend auto --depth-backend auto --reid auto --depth-domain indoor|outdoor --device cuda
# (商用单把 --mocap-backend 改为 rtmw3d；固定机位或未编译 DPVO 时可加 --static-cam)

# 2) Blender 5.3 原生静态背景特征点追踪与 3D 相机解算
blender -b --factory-startup -P scripts/blender_camera_track.py -- --video <原片.mp4> --person-boxes <work_dir>/person_boxes.json --cuts "<切镜帧>" --out <work_dir>/camera_track.json

# 3) 建片脚本：
#    - 读取先验：prior = mr.load_scene_camera_prior(mocap_doc) (lens_mm_36 / ground_plane / bg_depth_percentiles_m)
#    - 读取主角 GVHMR 世界轨迹：gv = mr.extract_gvhmr_track_priors(track_doc, f_lo, f_hi)
#    - 默认人偶：bk.create_blockman(..., silhouette="volumetric_v12", hand_style="ball", use_arm_ik=True)
#    - 载具/家具/手持物：调用 previs_props.py V12 多部件库（严禁裸方盒！）+ 导出 hero_map.json

# 4) 硬门槛 #1：逐帧 3D->2D 像素投影对位审计 + 绿框/青圈叠加诊断图（超标立即拦截！）
blender -b -y --python-exit-code 1 <model.blend> -P scripts/audit_alignment_2d.py -- --mocap <work_dir>/mocap_raw.json --video <原片.mp4> --hero-map <work_dir>/hero_map.json --out-json <work_dir>/alignment_report.json --out-overlay <work_dir>/alignment_overlay.jpg --strict

# 5) 硬门槛 #2：全片逐帧 BVH 零盲区审计（含动态 hide_render 父级载具/滑轮穿模、道具陷地、11 肢体完整性与严格色卡）
blender -b -y --python-exit-code 1 <model.blend> -P scripts/audit_blend_redlines.py -- --step 1 --strict --tier G4 --json-out <work_dir>/audit_report.json
```

---

## V12.5 一键感知预处理 + 自动彩色布景 + 防滑步/不蹲走 + 三档相机（4090 默认管线，Agent 只精修主角交互）

> 云端 `run_machine_worker.py` 在 `prep_shot.py` 之后**自动**跑 `v125_prepass.py`（每块 GPU 最多 `WM_GPU_PREPASS_SLOTS=2` 路并发、flock 限流防爆显存），并把全部产物路径与警告写进 Agent 提示词。本地 / 手动执行同一条命令即可；**有产物就复用，严禁重复跑同样的重模型。**

```bash
python scripts/v125_prepass.py --video <原片.mp4> --work-dir <work_dir>/v125 --cuts "1,<切镜帧>..." --device cuda \
  [--license-mode commercial]   # 商单：动捕走 rtmw3d（不碰 GVHMR/SMPL）、相机走 blender-json（不碰 VGGT-1B 非商用权重）
# 产物：mocap_raw.json / person_boxes.json / camera_track.json / camera_track_v12.json /
#       scene_v12/scene_bundle_v12.json（每镜 palette / env_planes / terrain_grid / light_estimate / auto_layout）/
#       body_params.json / v125_prepass.json（逐步 status + summary + warnings）
# 退出码 0 = 全部 OK；2 = 有步骤失败（JSON 写明哪一步，严禁假装成功）；summary.warnings 必须逐条处理：
#   CAMERA NOT MEASURED（Blender 退回规范静机且 VGGT 未跑）/ SCENE GEOMETRY ASSUMED（MoGe-2 未跑）/ NO GVHMR TRACKS
```

| 模块 | 脚本 / 函数 | 解决的痛点 | 硬指标（实测） |
| :--- | :--- | :--- | :--- |
| GVHMR → 镜头世界 | `path_solver_v12.gvhmr_to_shot_world` + `transform_gvhmr_track`（`apply_pinned_walk_from_mocap_track(..., mocap_doc=, shot_f0=)` 自动调用） | GVHMR 世界坐标与相机/场景各说各话，人物站位整体错位 | 本镜首帧相机落在 `(0,0,h)` 朝 `+Y`、地面 `Z=0`（与 `camera_track_v12` / `scene_bundle_v12` 同一世界）；旧 mocap 缺相机姿态直接报错 |
| 腿长比例重定向 | `path_solver_v12.retarget_leg_proportions`（**必须在钉地之前**） | 蹲着走、膝盖常弯 40°+ | 人偶比原片多出的屈膝中位 `< 1°`；保留原片骨盆起伏；1.75 m / 1.85 m 实测站立相屈膝中位 12° |
| 脚部接触钉地 | `pin_foot_contacts` + `mr.apply_pinned_walk_from_mocap_track` | 太空步 / 溜冰滑步 | 脚跟着地 + 高置信接触（p ≥ 0.85）帧漂移 `< 2 mm`；p 0.40–0.85 渐入渐出；脚跟抬起（toe-roll）阶段踝跟随动捕滚动 |
| 末位保险降髋 | `root_height_for_leg_reach`（只平滑“额外下降量”） | 腿够不着时硬拉 | `knee_margin=2mm`、`max_drop=4cm`、只约束支撑腿；`max_drop_capped_frames == 0` 才准出片 |
| 全局 QP 多人轨迹 | `solve_multi_actor_paths_qp` | 先算轨迹再逐帧硬推造成抖动 | 人-人/人-车 ≥ 0.48 m 硬约束；4×900 帧单次 3.4 ms（scipy）/ 26 ms（纯 numpy） |
| 出画/遮挡样条 | `fill_track_gaps_spline` + `projection_matrices_from_camera_track` | 甩镜回来瞬移、画边抽搐、幽灵探头 | 缺口两端 C¹（速度误差 < 5%）；画外段推出视锥（默认两端各约 3 帧可在边缘 40 px 内以保 C¹；`strict` 全推出但牺牲 C¹） |
| 三档相机 | `camera_solver_v12.py`（VGGT 4090 / blender-json 回退） | 弱纹理丢轨、镜头抽搐 | STATIC 锁死 / PAN_TILT 只放旋转 / DOLLY_HANDHELD 平滑 6-DoF；`camera_sign_flips == 0`（否则 exit 3）；`apply_camera_track_to_scene` 切镜前一帧自动 CONSTANT，绝不跨切镜插值 |
| 自然色板 | `extract_scene_palette.py` | 硬编码默认色 | 天空/上墙/中墙/地面/植被 5 区 LAB K-Means，饱和度 ≤ 0.55，~27 ms/帧 |
| MoGe-2 平面 | `scene_extract_v12.py` → `env_planes` | 透视歪、坡度错、悬空/陷坡 | 合成测试：机高误差 0.3 cm、俯仰 0.07°、墙距 0.2 cm、坡度 0.07° |
| 低模地形 | `scene_extract_v12.build_terrain_grid` | 外景轮廓不贴合 | 30×20 网格 ≤ 1200 三角面，仅 `is_uneven` 外景 |
| 自动摆场 | YOLO-World → `auto_layout` → `previs_autoset.build_auto_set` | Agent 瞎猜车/树/桌椅位置 | 与主角重叠的检测自动跳过；全部 bmesh 多部件、`Z ≥ 0`；**远景楼群只在有 MoGe 墙面或城市类检测时才建**（自然外景只出树林/远山） |
| 主光估测 | `scene_extract_v12.estimate_light` | 阴影朝向/冷暖不对 | 只转太阳灯 + ≤15% 色温染色，`view_transform="Standard"` 色卡不变 |
| 体型/衣着/发型 | `body_mapping_v12` → `create_blockman(**kwargs)` | 胖瘦/男女/小孩/大衣裙子靠猜 | 发型头饰 `short/bob/ponytail/bun/hat/helmet` 挂 `头` 骨骼，纯角色色 + 纯白眼片 |
| AI 稀有道具 | `ai_prop_gen_v12.py` + `previs_props.import_ai_prop` | 库里没有的雕塑/动物/特种机械 | 800–1500 面、强制色卡材质；**严禁用于人偶/墙体/常规桌椅** |

### V12.5 Blender 建片标准写法
```python
import json, blender_kit as bk, mocap_retarget as mr, previs_autoset as pa, path_solver_v12 as ps
V = "<work_dir>/v125"
mocap = json.load(open(f"{V}/mocap_raw.json", encoding="utf-8"))
cam = mr.apply_camera_track_to_scene(json.load(open(f"{V}/camera_track_v12.json", encoding="utf-8")))  # 切镜硬切
bundle = f"{V}/scene_v12/scene_bundle_v12.json"
pa.build_auto_set(bundle, shot_key="S01")            # 每镜一次；多镜分区时相机与布景用同一 zone_offset
body = {p["track_id"]: p for p in json.load(open(f"{V}/body_params.json", encoding="utf-8"))}
arm = bk.create_blockman("角色A", body_rgba=bk.PALETTE["ROLE_RED"], silhouette="volumetric_v12", hand_style="ball",
                         use_arm_ik=True, **body[tid]["create_blockman_kwargs"])
res = mr.apply_pinned_walk_from_mocap_track(arm, track, f_lo, f_hi, fps=fps, mocap_doc=mocap, shot_f0=shot_start)
assert res["reach_stats"]["max_drop_capped_frames"] == 0, res["reach_stats"]   # 否则比例/世界没对上，回查
```
- 世界约定（全管线统一）：**每个镜头的首帧相机 = `(0, 0, h)` 朝 `+Y`，地面 `Z = 0`**。`camera_track_v12`（VGGT 用 MoGe 地平面对齐 / Blender 规范机位）、`scene_bundle_v12`、`gvhmr_to_shot_world` 都按这个约定，三者可直接叠在一起。
- `blender-json` 相机的平移尺度是“背景中位深度归一到 5.5 m”而非真米制：STATIC / PAN_TILT 镜头无影响；**DOLLY_HANDHELD 推拉镜优先 VGGT（MoGe 米制尺度）**，否则用 2D 反投影（`fit_shot_camera_and_heroes_v7`）校正平移量。
- 2D 对位硬门槛 `audit_alignment_2d.py --strict` 依旧是最终裁判：预处理只是给出测量起点，不能代替对位审计。

---

## V5.0 四组别自动分级极速路由表（告别一刀切，提速 5×–30×！）

`prep_shot.py`（及 `prep_shot.py --classify-only`）在 0-Token 预处理阶段自动根据切镜密度、人数、多人 bbox 贴身重叠率（`close_contact_ratio`）、光流速度（`p90_motion_energy`）、暗景与缩放动态自动把视频判入 **4 大组别**（写入 `shot_context.json["tier_profile"]`，亦支持 `--tier G1|G2|G3|G4` 手动指定）：

| 组别 | 名称 | 自动判定特征 | 专属提速工艺与验收路径 | 目标端到端耗时（本机 / 4090） |
| :--- | :--- | :--- | :--- | :--- |
| **`G1`** | **轻简慢动组**<br>(`G1_SLOW_SIMPLE`) | 切镜 `≤3`、人数 `≤2`、无近身重叠（`<0.12`）、慢速（`p90<5.0`）、非暗景、无大缩放 | **Pose-to-Pose 稀疏关键帧直出**（仅打关键节拍+呼吸微动，跳过逐帧烘焙与 RDP）→ `fast_preview.py --max-frames 8`（~2s）→ `finalize_and_solve_scene(tier='G1', simplify=False)` → `audit --tier G1` → 1 次 1080p 渲染 → `--verified-audit-json` 封包 → 精简盲审（2 张拼图） | **本机 2–4 分钟**<br>**4090 1–2 分钟**（8 并发） |
| **`G2`** | **常规叙事组**<br>(`G2_MEDIUM_NARRATIVE`) | 4–8 镜、2–3 人轻交互（递物/搭肩/起身/过肩对话）、中速跟拍或普通室内 | **分镜模块化函数**（单镜局部用 `audit --frame-range` 2s 快审）→ `fast_preview.py --max-frames 16`（~3s）→ `finalize_and_solve_scene(tier='G2')` → 唯一 1 次 1080p 渲染 + `--verified-audit-json` 封包 → 3 张拼图盲审 | **本机 5–8 分钟**<br>**4090 3–4 分钟**（6 并发） |
| **`G3`** | **高速奔跑/特技/暗景组**<br>(`G3_FAST_PURSUIT_ACRO`) | 高光流（`≥9.5`）、甩镜、大幅缩放（`≥0.28`）、深俯身/跳跃、暗景跨区长廊（`≥4s`） | **CLAHE 3 帧高密条带 + 2D 平面包络 + 绝对前后景核验** → 三层布景合批 + `CinemaHeroController` 反跑步机 + 膝屈耦合降重心 → `fast_preview.py --max-frames 24 --closeups`（~3.5s）→ `finalize_and_solve_scene(tier='G3')` → 唯一 1 次 1080p 渲染 + 封包 + 全套 3× 盲审 | **本机 8–12 分钟**<br>**4090 4–6 分钟**（4 并发） |
| **`G4`** | **极端近身格斗/多切镜组**<br>(`G4_EXTREME_COMBAT`) | 极密切镜（`≥9` 且均长 `≤2.6s`）或高频多人贴身重叠（`≥0.25..0.40`）或近身击打爆发 | **两段式极速精密流程（严禁未过 640p 就跑 1080p！）**：① 分镜模块化 + 全覆盖 `contacts.json` → ② `fast_preview.py --max-frames 32 --closeups`（~4s）+ **Gate 1.5 640p 渲染前预审**（`visual_critic_judge.py --preview-dir`），局部热修仅用 `--frame-range`（2s）+ `fast_preview --frames`（2s）直到 640p 全绿 → ③ 一键 `finalize_and_solve_scene(tier='G4', contacts_spec=...)` 自动解决穿模/贴合/联合窗口抽搐 → ④ **唯一 1 次** 1080p 渲染 + `--verified-audit-json` 封包 + 终审一击即过！ | **本机 12–18 分钟**<br>**4090 6–10 分钟**（3 并发） |

---

## 必读规范与配套脚本索引（V5.0 全栈模块）

- **交付包格式、命名、JSON 与音视频硬性指标**：[delivery_spec_v1_1.md](./references/delivery_spec_v1_1.md)
- **视觉语义色板、五大审核红线与逐帧对位标准**：[visual_engineering_standard.md](./references/visual_engineering_standard.md)
- **46 骨骼五指手部绑定、16 种生物力学手势预设与拿水杯/手机/零穿模接触规范**：[hand_rigging_and_animation.md](./references/hand_rigging_and_animation.md)（独立手部专项 Skill：`blender-hand-animation`）
- **影视级低模有机地形、真弯曲 VFX 飘带、复合武器道具与高动态动作工艺**：配合读取 `blender-previs-craft` Skill（`C:\Users\111\.gemini\config\skills\blender-previs-craft\SKILL.md`）
- **核心自动化脚本（均位于 `./scripts/`）**：
  1. [blender_kit.py](./scripts/blender_kit.py) —— **V5.0 实心平光人偶 + 统一无打架求解引擎**：Workbench 渲染初始化（外景 `outdoor_clean` / 室内 `indoor_clean` `studio.sl` 平光立体无塑料高光无粗黑描边）、46 骨骼实心倒角人偶 `create_blockman(..., with_hands=True, use_arm_ik=True)`、纯旋转 `solve_arm_ik()`（`pb.scale=1.0`, `min_dist_ratio=0.292`）、Pre-Solve `lock_shot_interpolation()`、帧级目标 BVH 缓存加速版 `pull_contacts_to_surface(..., f_range=...)`（`>=0.35cm` 安全垫）、联合窗口+协同退让防抽搐 `resolve_remaining_twitches()`、`simplify_fcurves(..., skip_ik_hands=True, frame_range=...)`、以及一键闭环终结函数 **`finalize_and_solve_scene(..., tier=...)`**！
  2. [fast_preview.py](./scripts/fast_preview.py) —— **V5.0 单进程 3 秒极速预览与 3× 局部特写生成器**：一次启动 Blender 以 `35%` 分辨率 + PNG `compression=0` 渲染任意关键帧，单遍 OpenCV 顺序抽原片（暗景自动 CLAHE）拼出 4×4 对照图与 3× 特写图，配合 `visual_critic_judge.py --preview-dir` 在 1080p 渲染前清零一切视觉缺陷！
  3. [previs_arch.py](./scripts/previs_arch.py) —— **影视级三层室内/地下建筑与布景合批库**：`ArchBatchBuilder` 覆盖 L1 宏观凹凸、L2 机电管线灯具、L3 高密道具陈设，加 `park_character_fast()` 与 `clamp_character_after_ik()`。
  4. [previs_terrain.py](./scripts/previs_terrain.py)、[previs_vfx.py](./scripts/previs_vfx.py)、[previs_props.py](./scripts/previs_props.py)、[previs_motion.py](./scripts/previs_motion.py) —— 有机碎面地形、N 骨骼真弯曲 VFX 飘带、黄柄银刃复合道具与反跑步机动态控制器。
  5. [audit_blend_redlines.py](./scripts/audit_blend_redlines.py) —— **V5.0 宽相加速 + 局部快审九重红线审计器**：内置角色整体 AABB 宽相剪枝（2–3× 提速）、支持 `--frame-range F0:F1` 单镜 2 秒快审与 `--tier G1..G4`，输出含 `.blend` SHA-256 的 JSON 供封包零重跑复用！
  6. [prep_shot.py](./scripts/prep_shot.py) & [cv_extract_truth.py](./scripts/cv_extract_truth.py) —— **V5.0 20× 加速单遍 OpenCV 预处理 + 四组别自动分类器**：多信号时序持久切镜 + YOLO11n-Pose + 192px 光流 + 自动判级 `G1/G2/G3/G4`（支持 `--classify-only` 与 `--tier` 覆盖）。
  7. [compose_videos.py](./scripts/compose_videos.py) —— **V5.0 提速版 1080p 渲染与编码器**：PNG `compression=0` 无压缩中转帧 + `libx264 -preset fast -crf 17` + 无损原音频拷贝 + 默认 `canvas_1080p`（`1920×1080` 画布上下保持比例）。
  8. [export_scene_json.py](./scripts/export_scene_json.py) & [reconstruct_template.py](./scripts/reconstruct_template.py) —— 46 骨骼 + IK 约束 + 精确插值句柄全量导出重建，禁止 `except: pass`，内置 `--verify-against` 实测 `<0.1 mm` 并输出 `meta/reconstruction_report.json`。
  9. [build_and_check_package.py](./scripts/build_and_check_package.py)、[qa_compare_motion.py](./scripts/qa_compare_motion.py) & [visual_critic_judge.py](./scripts/visual_critic_judge.py) —— **V5.0 零重复启动极速封包与两段式盲审**：支持 `--verified-audit-json` 哈希校验跳过重复 25s 审计、无外部贴图时自动跳过多余 `pack_all` 启动、`visual_critic_judge.py --preview-dir` 支持 G4 渲染前 640p 盲审预检！
  10. **V12.5 新增**：[v125_prepass.py](./scripts/v125_prepass.py)（一键感知预处理编排器）、[path_solver_v12.py](./scripts/path_solver_v12.py)（GVHMR→镜头世界 / 腿长重定向 / 钉地 / QP 多人轨迹 / 出画样条）、[camera_solver_v12.py](./scripts/camera_solver_v12.py)（VGGT + 三档滤波）、[extract_scene_palette.py](./scripts/extract_scene_palette.py) + [scene_extract_v12.py](./scripts/scene_extract_v12.py) + [previs_autoset.py](./scripts/previs_autoset.py)（色板 / 平面 / 地形 / 光照 / 自动摆场 → 一键彩色布景）、[body_mapping_v12.py](./scripts/body_mapping_v12.py)（体型衣着发型映射）、[ai_prop_gen_v12.py](./scripts/ai_prop_gen_v12.py)（按需 AI 稀有道具，GPU 上先跑 `install_ai3d_on_gpu.sh`）。

---

## V5.0 标准高速执行流水线（全片 1080p 渲染与封包只允许跑 1 次！）

### 第 1 步：0-Token 预处理 + 自动切镜 + 四组别自动判级
```powershell
& "C:\Users\111\.gemini\antigravity\scratch\flow-mv-studio\.venv\Scripts\python.exe" "C:\Users\111\.gemini\config\skills\blender-white-model-delivery\scripts\prep_shot.py" --source "<原视频路径>" --staging "<staging_dir>" --scratch "<scratch_dir>" --id "<真实英文片名-序号>"
```
查看 `<scratch_dir>\shot_context.json` 中的 `tier_profile`（`G1/G2/G3/G4`）、`detected_cut_start_frames`，并用 `read_file` 看完 `ref_grid_12f.png`（暗景必看 `ref_grid_12f_bright.png`）、`cv_pose_truth.jpg` 与自动条带，写清规格表再动工。

### 第 2 步：按组别构建模块化 `model_3d/{id}.blend` + 一键统一求解
- 所有人物调用 `bk.create_blockman(..., with_hands=True, use_arm_ik=True)`（46 骨骼实心平光人偶，纯白胸贴/眼片），身前道具用 `add_yellow_cup` / `add_yellow_phone` 或 `PROP_FRONT_YELLOW`；
- **G1 慢动组**：Pose-to-Pose 稀疏关键帧直出 + 轻呼吸微动；
- **G2/G3/G4 组**：按镜头拆分为独立函数 `shot_01()..shot_K()`，近身接触写全覆盖 `contacts.json`；
- 保存前一键调用 **`bk.finalize_and_solve_scene(arms, cut_frames=CUTS, contacts_spec=contacts_path, tier=TIER_CODE)`**，自动完成 Pre-Solve 插值锁定、0 穿模、0.35cm 安全垫贴合、联合窗口防抽搐、`skip_ik_hands=True` RDP 稀疏化与空集合清理！

### 第 3 步：Gate 1.5 —— 3 秒 640p 极速预览早检 + 局部 2 秒热修（1080p 渲染前 100% 清零视觉缺陷！）
```powershell
& "C:\Users\111\.gemini\antigravity\scratch\flow-mv-studio\.venv\Scripts\python.exe" "C:\Users\111\.gemini\config\skills\blender-white-model-delivery\scripts\fast_preview.py" --source "<staging_dir>\target\original.mp4" --blend "<staging_dir>\model_3d\<id>.blend" --out-dir "<scratch_dir>\fast_preview" --cuts "<逗号切镜帧>" --max-frames <G1:8|G2:16|G3:24|G4:32> --scale 35 [--closeups]
```
- 用 `read_file` 逐格核验 `preview_1..K.jpg`（G3/G4 含 `preview_closeups_3x.jpg`）；
- **G4 极端格斗组**：直接把 `<scratch_dir>\fast_preview` 送零上下文敌对盲审预检（`visual_critic_judge.py --preview-dir ...`）；发现单镜问题时只改该镜函数并用 `audit_blend_redlines.py --frame-range F0:F1`（2s）+ `fast_preview.py --frames ...`（2s）热修，**绝不在 640p 清零前启动 1080p 全渲染！**

### 第 4 步：全帧红线终审（仅需 1 次）
```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b -y "<staging_dir>\model_3d\<id>.blend" -P "C:\Users\111\.gemini\config\skills\blender-white-model-delivery\scripts\audit_blend_redlines.py" -- --step 1 --strict --tier <G1|G2|G3|G4> [--contacts-json "<contacts.json>"] --json-out "<scratch_dir>\audit_report.json"
```
确认输出 `AUDIT_REDLINES_OK (0 clip, 0 floor_pen, 0 detach, 0 color_err)` 且 `twitch_count == 0`、`error_count == 0`。

### 第 5 步：唯一 1 次全帧 1080p 渲染 + 导出 `scene.json` + 哈希免重审极速封包 + 终审质检
```powershell
# 1) 1080p 白模渲染（PNG compression=0 + x264 fast + 宽银幕黑边自动精确还原）+ 无损音频 + W×2H 对比视频
& $PY "$SCRIPTS\compose_videos.py" --source "<原视频副本>" --package-root "<staging_dir>" --blend "<staging_dir>\model_3d\<id>.blend" --comparison-mode vstack_2h
# 2) 导出全量 scene.json + reconstruct.py + 诚实 README.md
& $BLENDER -b -y "<staging_dir>\model_3d\<id>.blend" -P "$SCRIPTS\export_scene_json.py" -- --package-root "<staging_dir>" --id "<id>" --source-width <W> --source-height <H>
# 3) 校验重建 (<0.1mm) + 复用已过全帧审计 SHA-256 极速打 V1.1 三件套
& $PY "$SCRIPTS\build_and_check_package.py" --staging "<staging_dir>" --output-dir "<delivery_dir>" --id "<id>" --comparison-mode vstack_2h --verified-audit-json "<scratch_dir>\audit_report.json"
# 4) 成品像素/跳变极速 QA（5 秒出全片拼图与 3× 特写 + 严禁跳变告警）并强制用 read_file 亲眼验片！
& $PY "$SCRIPTS\qa_compare_motion.py" --comparison "<delivery_dir>\comparison.mp4" --out-dir "<scratch_dir>\post_export_qa" --cuts "<切镜帧>" --max-sheets <G1:2|G2:3|G3/G4:4> --skip-pose-align
```
确认输出 `PACK_AND_CHECK_OK`、`QA_COMPARE_OK` 且独立盲审 `verdict == "PASS"`（全部 6 维 `>=85`、`0 critical_defects`）后，交付三件套：`comparison.mp4`、`{id}.zip`、`{id}.zip.sha256`。

---

## 历史踩坑与永久防复发工程铁律（V5.0 精简全覆盖）

1. **室内/地下封闭场景严禁平涂 `paint.sl`**：外景用 `style="outdoor_clean"`；室内用 `style="indoor_clean"`（**V4/V5 默认 `studio.sl` 柔和立体平光、关闭塑料高光与粗黑描边 + 柔和 World Cavity 0.22/0.34**）并建齐 360° 墙柜（静态环境 `>=260` 面、`>=3` 色分层；跨区长廊 `>=1200` 面）。
2. **弧形拱肋、反向镜头与暗景深深度核验**：拱肋/筒顶一律用 `previs_arch.ArchBatchBuilder`；暗景（`mean_luma<65`）必看自动 LAB-CLAHE 提亮图核准前后景绝对深度顺序（严禁把后墙书架误摆在前景挡人）。
3. **生物力学骨骼与近身接触铁律**：脊柱扭转写 `torso.rot_y`、转头写 `head.rot_y`；奔跑用贴肋后抬极向 `(sx*0.25, +1.00, 0.90)` 防螃蟹肘；近身格斗胸距硬锁 `0.54–0.68m`，切平面锚定头球真中心 `0.526`，压低重心/受击后仰必配深屈髋屈膝防 `clamp_character_above_ground` 抵消垂直位移；倒地平趴双腕 `Z >= sh.z + 0.02` 防蜘蛛架空。
4. **多镜分区隔离 + 合批提速 + 离场双帧驻停**：静态建筑按 `(区, 材质)` 合批，离场角色用 `park_character_fast()` 仅写首尾 2 帧。

---

## 总根因（元根因）与六大工程架构铁律（V2.8 —— 从根本流程而非零散补丁消灭返工）

> [!IMPORTANT]
> **一切历史返工的唯一总根因（元根因）**：**“跳步凭印象写代码（粗看暗缩略图就猜空间、猜深度、猜动作）+ 验收确认偏误（看到 `AUDIT_REDLINES_OK` 就以为过关，没用提亮对比图按挑刺客户视角逐拍找茬）”！**
> 每次接新片必须严格执行 **三道硬工作流闸门**（少走一道必出返工）：
> 1. **闸门 1（零代码先出规格表）**：动工写第一行 `build_*.py` 前，必须先看 `prep_shot.py` 提亮图；凡暗景、拐角、连续 `>3s` 追逐、凌空特技或近身打斗，必用 `prep_shot.py --dense-range` 抽逐 `2–3` 帧 **LAB-CLAHE 提亮条带**，白纸黑字写清每镜的「2D 互不相交平面包络 + 前/中/后景绝对深度顺序 + 三层布景清单 + `(u,v,h_frac)` 运动阶段表 + 四肢屈伸/接触距离」再写代码。
> 2. **闸门 2（低分辨关键拍早检 + 3× 局部放大）**：全帧渲染前，先用 3 秒钟在 `640px` 下渲染 18–36 帧核心节拍（覆盖每个转角、击打帧、切镜前后）与 **CLAHE 提亮原片**上下拼图（近身格斗/空中特技加做 3× 人物放大图），把构图、深度顺序、腿部/手部姿态全部校准到 1:1 再进全分辨率渲染。
> 3. **闸门 3（强制零上下文敌对视觉裁判 + 自动内部返工闭环 —— 免微调终极铁门！）**：
>    - **作者 Agent 严禁自审签发！** 每条新片导出后跑通 `qa_compare_motion.py` V3.0（生成 CLAHE 提亮 `final_verify_1..4.jpg` + 3 倍动作放大 `final_verify_closeups_3x.jpg` + CV 对齐 `qa_report.json`），**必须交由零上下文独立敌对裁判严审**：
>      - **本机 Antigravity**：调用 `invoke_subagent(TypeName="research", Role="Hostile Client Visual QA Critic", ...)`（提示词由 `visual_critic_judge.py --print-prompt-only` 生成），只喂对比图与量化 JSON、不给任何写代码记忆；
>      - **云端 4090**：由 `run_machine_worker.py` 自动拉起全新独立 `visual_critic_judge.py` 进程（支持跨引擎互审，如 `--engine agy --critic-engine claude`）。
>    - **6 维百分支一票否决**：`scene_density`、`depth_order_no_occlusion`、`action_kinematics_non_treadmill`、`hand_contact_and_gestures`、`camera_framing_and_cuts`、`redlines_and_polish` 必须**全部 `≥ 85` 分且 `critical_defects == []`**；否则**内部自动返工修复（最多 3 轮）并重新提交盲审**，未通过绝不交付给用户！

以下 **6 个具体工程架构根因** 均已在代码库、审计器与云集群中固化兜底：

### 根因一：“空壳围墙思维”失配影视三层空间密度（导致“场景还是不够、完全不够”）
- **深层成因**：把三维场景理解成“地面 + 四面平墙 + 拱顶 + 2 个空书架”的几何空壳。即便开了立体光（`indoor_clean`），**大面积平整墙面的法线处处一致，高光与折痕（Cavity）完全失效**，人眼立刻判定为“粗糙未完成方盒子”；同时旧版 `env_polys < 120` 审计门槛极易被单个光秃筒形拱顶绕过。
- **结构性根治（强制三层布景法 + 审计硬门槛）**：
  - **Layer 1（宏观表面凹凸浮雕）**：墙面/地面绝不允许大片光秃平面！必须根据实景用 `previs_arch.py` 的 `rock_wall()`（碎面岩壁，背板外退 `≥ 0.45m` 防平墙穿出）、`brick_relief_strip()`（错缝凸砖）、凹进门洞/壁龛、墙板分缝与护墙板/柱墩、吊顶横梁、石板地面缝隙打破法线单一性；
  - **Layer 2（机电管线与照明基础设施）**：补齐 `pipe_run()`（带管卡的多管并行）、`catenary_cable()`（顶部自然下垂悬链线缆）、`wall_sconce()`（带灯罩工业壁灯）、`ceiling_lamp()`、配电箱/仪表/双通顶穿线管/警示牌；
  - **Layer 3（高密度真实道具陈设与视觉地标）**：书架必须用 `packed_bookshelf()` 塞满 `40+` 本高低错落书卷与档案盒（严禁只放 2 块空方块！）；补齐沙袋掩体 `sandbag_barricade()`、加强筋木箱 `supply_crate()`、滚箍油桶 `oil_drum()`、带桌椅/台灯/纸堆/亮黄电话的办公桌与工作灯台车；
  - **代码与审计兜底**：`audit_blend_redlines.py` V2.6 已强制校验 `env_polys >= 260`、室内非地面材质分层 `>= 3` 色，且**机位跨度 `> 15m` 的跨区走廊/地下追逐场景非地面面数必须 `>= 1200`**，否则直接拦截。

### 根因二：“摄像机-角色等速耦合（跑步机假象）”与“粗抽帧盲区”（导致“人像一直在往前跑”）
- **深层成因**：在长走廊/隧道追逐镜头中，若直接把摄像机写成“与角色同速等距跟拍”（`cam_pos = char_pos - const`），人物在画幅中的占屏高度（`h_frac`）与水平位置（`u = 0.50`）始终锁死不动——人脑失去景深缩放与非对称地标视差，就会产生“原地踩跑步机一直往前跑”的强烈错觉！同时，对暗景长镜头仅按 15 帧稀疏抽帧会直接跳过 `0.4s–0.8s` 的急停、拐入侧洞、受困缩手、迎镜猛冲与低姿俯身钻洞等核心微节拍。
- **结构性根治（微节拍提亮拆解 + 机位速度解耦）**：
  - **动工前强制微节拍表**：任何 `> 3s` 的连续追逐/暗景/动作镜头，写代码前**必须**先生成 **Gamma `0.44` 提亮 + 每 `3` 帧步长** 的高密条带并用 `read_file` 标出全部分段动作（如：`景深退远 -> 死胡同急停制动 -> 侧向 110° 拐入左拱洞 -> 屏左贴柱停顿捂胸 -> 抓柱发力迎镜猛冲 -> 180° 甩镜 -> 深俯身低姿扶墙钻廊`）；
  - **强制解耦机位速度与角色速度**：退远阶段机位刻意滞后（人物真实变小）；受困阶段机位偏右定住，让人物被左侧钢拱框在屏左、右侧占满粗糙岩壁；迎镜反冲阶段机位后稳不动，让人物屏高从 `44%` 暴涨至 `88%` 并双臂张开刮墙；低矮管道段真实压低 `pitch=+34°..38°` 与 `hip_dz=-0.22..-0.28m`，绝不可全镜一个固定 `spd=1.0` 直立匀速跑到底！

### 根因三：“无 2D 平面蓝图约束的 3D 盲目挤出”（导致相邻房间穿廊遮镜、出纯灰画面）
- **深层成因**：在同一场区连续构建房间、后侧门厅与垂直转角走廊时，仅凭局部经验坐标顺手外延凹室，导致房间 A 的后门厅（如 `Y=2.4..4.7`）直接横穿垂直走廊 B（`Y=2.4..5.3`），既把角色卡穿模又把摄像机镜头贴脸堵成纯灰画面。
- **结构性根治（2D 包络先验 + 镜头射线硬拦截）**：
  - 凡多房连廊或 L/T 型转角场景，动工前必须在注释里明确写出每个房间、凹室与通道的 `[x_min, x_max] × [y_min, y_max]` 二维平面包络，确保互不相交；
  - `audit_blend_redlines.py` V2.6 已新增 **`[红线3-镜头穿墙遮挡]`** 逐帧中心射线检测（镜头前 `14cm` 内碰到任何静态环境网格直接报错拦截），同时 `qa_compare_motion.py` V2.6 新增**分镜最小像素方差（`per_shot_min_std`）检测**，从三维与二维两端彻底杜绝穿墙纯灰帧。

### 根因四：“大转角世界平滑弦线内缩”与“高频摆臂叠加窄切换窗”（导致转体穿胸与单帧抽搐）
- **深层成因**：① 角色快速转向（`> 45°`）时，对世界空间手腕目标做 `6–8` 遍多点平滑会切圆弧内侧弦线，把前臂拉进旋转中的胸腔导致穿模；② 高频摆臂（`0.44 rad/帧`、`±0.17m`）叠加 `4–5` 帧窄姿态混合窗（如冲刺切低姿扶墙）会产生二阶加速度尖峰（`acc > 0.14m/帧²`）引发单帧抽搐。
- **结构性根治**：
  - 奔跑转体段手腕横向偏置给足 `±0.34–0.36m` 并配外展肘极向（`±0.85–0.90`），为多遍世界平滑预留弦线安全余量；
  - 姿态切换混合窗保持 `≥ 8–10` 帧（用 C2 `pm.window5`），高速冲刺转低姿/收尾段摆臂步频控制在 `0.36–0.40 rad/帧`、幅度 `±0.11–0.12m`，并配 `smooth_passes = 6–8` + `pm.unwrap_arm_eulers()`。

### 根因五：“近身物理臂展失配”与“终检抽帧采样盲区”（导致隔空挥手 & 首镜漏检）
- **深层成因**：① 忘记人形臂长物理上限（`~0.60m`）把互殴角色摆在 `1.1m` 外，IK 截断导致隔空扇空气；② 旧版 `qa_compare_motion.py` 抽帧裁剪从队列头部循环弹出，意外把第 1 镜前 4 秒从 `final_verify_1.jpg` 里裁掉形成终检盲区。
- **结构性根治**：
  - 扇脸/锁喉/抓腕等近身搏斗双方胸距硬锁 **`0.54–0.68m`**，切平面锚定头球真中心 `0.526`，用 `open_flat` 实拍贴颊；
  - `qa_compare_motion.py` V2.6 已重构为**切镜前后帧 + 全片等距均匀采样**，确保首镜 `0s–5s` 及全部镜头在 `final_verify_1..4.jpg` 零盲区可见；对客户重点反馈或复杂长镜，额外对成品 `comparison.mp4` 抽取高密单镜核验表并用 `read_file` 逐帧签发。

### 根因六：“暗景低对比度下的前后景遮挡顺序误判”（导致把背景家具摆到前景、人/镜头像“穿过书架”）
- **深层成因**：在暗景视频中仅做轻度 Gamma 提亮时，深色人物剪影经过深色靠墙家具（如书架/柜体）前方会与暗部融成一片，人眼极易误判成“人物钻到了书架后面”；一旦按错误的前后景顺序把书架摆在镜头与角色之间（前景），角色跑动与跟拍横移就会立刻出现“人物消失在书架后、摄像机穿书架闪出隧道”的致命穿帮，且因没有几何碰撞穿模而逃过单纯 BVH 碰撞检查。
- **结构性根治（自动 LAB-CLAHE 提亮 + 逐 2 帧深度核验 + 射线硬拦截）**：
  - `prep_shot.py` V2.7 对暗景视频（`mean_luma < 65`）自动输出 **Gamma `0.36` + LAB-CLAHE (`clipLimit=2.5`)** 提亮图 `ref_grid_12f_bright.png`，且支持 `--dense-range "1:72:2"` 一键导出逐 2 帧高密提亮条带，动工前强制核准**前景/中景/背景绝对深度顺序**（`人物在书架前` 还是 `人物在书架后`、拐角是绕过家具右端外侧还是穿过门洞）；
  - 除非在 CLAHE 提亮图上 100% 实证存在前景遮挡视差，否则**严禁在跟拍摄像机轨迹与主角奔跑轨迹之间摆放书架/立柱等静态遮挡物**，靠墙家具一律贴紧背景墙并给足通道净宽；
  - `audit_blend_redlines.py` V2.7 新增 **`[红线3-静物完全遮挡主体]`** 全帧视线射线硬拦截（画面内全部主角的头与胸若连续 `≥ 8` 帧被非 `前景*` 静物同时挡死，渲染前即刻报错阻断）。

### 根因七：“躯干扭转轴错位 / 高外展极向 / 趴地屈膝架空”（导致企鹅左右摇摆、`< >` 螃蟹摆臂、稻草人垂臂勾手与腹部架空）
- **深层成因**：① `躯干` 与 `头` 骨骼局部 `+Y` 沿脊柱向上，若把奔跑肩胯反向扭转误写入 `torso.rot_z`（实为左右侧倾）而非 `torso.rot_y`（脊柱扭转），奔跑会变成卡通企鹅左右摇摆；② 奔跑肘极向若外展过大（`sx*0.55`）或过高（`z=0.90`），从背后看会出现对称 `< >` 螃蟹括号或直臂下垂；③ 俯身抬手贴墙时若极向高于腕部，前臂会 90° 垂成“稻草人勾手”；④ 倒地蜷缩若用 `pitch=86°` 趴地加屈膝，膝盖会像桌腿一样把腹部撑离地面形成“桌面拱桥”。
- **结构性根治（生物力学骨骼铁律）**：
  - **脊柱扭转一律写 `torso.rot_y`**（`torso=(pitch, ±11°*sin, 0.0)`），侧倾 `rot_z` 严格归零；
  - **奔跑极向一律用贴肋后抬高极向** `(sx*0.25, +1.00, z=0.90)`，配合胸肋高度（`z >= 1.08`、`y = -0.25 ∓ 0.16*s`）的前后异相摆腕与握拳，锁定 85–100° 自然屈肘且零 `< >` 螃蟹括号；
  - **低姿钻洞真实降重心**：深屈髋屈膝（`cr_th=-0.82, cr_cf=1.24`，`calf <= 1.62 rad` 防大腿小腿自穿）+ `hip_dz=-0.40m`，机位略高微俯拍使俯身剪影落于低拱下半幅，扶墙手腕与肩同 X 平面斜上贴拱壁、极向留在下侧后方防遮挡成“断臂”或稻草人勾手；
  - **倒地平趴贴地零架空铁律**：倒地受害者一律用 `pitch=90°, roll=0°` 水平面朝下平趴，双腕与肘极向强制保持在 **`Z >= sh.z + 0.02`（肩平面及略上方水平摊开）** 后再 `clamp_character_above_ground()`——严禁双腕低于胸腹平面把身体顶成“俯卧撑蜘蛛架空”，严禁 `roll=86°` 侧立造成上臂悬空或趴地高屈膝造成腹部拱桥！

### 根因八：“FK 刚体缩放污染 + 防穿模过度后退悬空 + 静帧僵死 + 单信号切镜漏镜”（V4.0 外部深度审片 11 项系统性缺陷彻底根治！）
- **深层成因**：
  1. **重建漂移 3–5.5 cm 真凶**：旧版 `solve_arm_ik()` 将单位缩放矩阵 `R_u` 直接左乘 `arm_obj.matrix_world.inverted()`，导致非 `1.0` 缩放角色（如 `1.07` 或 `0.95`）的姿态骨骼 `pb.scale` 被静默污染为 `1/scale`；而 `export_scene_json.py` 未导出非关键帧 `pb.scale`/IK 约束/插值类型，`reconstruct.py` 还用 `except: pass` 静默吞错且未做数值校验。
  2. **“为了 0 穿模把双手拉远 10–37 cm 悬在半空”**：只靠 `BVHTree` 零穿模门禁、没有“接触最小距离门禁”时，脚本容易把锁喉、搭肩、抓腕、捂嘴、扇耳光拉到半空形成“隔空表演”。
  3. **“整段僵住不动 & 缺少脚部/弯腰/IK 控制器”**：单骨躯干无法弯腰起坐，无脚小腿直接戳地，465 帧全帧打满 108 条 FK 曲线后期根本改不动，且配角/被控角色在长镜中一动不动。
  4. **单阈值 `scdet` 漏掉同房间切镜 & 交付口径疏漏**：同一厨房内切换机位角度（如 Kingsman F121）颜色均值变化较小易被漏检；720p 原片直接降级渲染 720p 白模、`comparison.mp4` 未装入 `1920×1080` 画布、`clip_xxx` 非正式英文片名、残留空集合及 `README.md` 写“已知问题：无”均会被正式客户打回。
- **结构性根治（V4.0 代码与审计永久锁定）**：
  - **真 46 骨骼实心平光人偶 + 实时 IK + 稀疏曲线**：`create_blockman()` 全面升级为含 `脚.L/R`、`腰`+`躯干`+`颈`、平齐实心倒角四肢与真实 Blender `IK` 约束及 `CTRL_手_IK/CTRL_脚_IK` 控制器的平光人偶（`studio.sl` 无高光无黑描边）；`solve_arm_ik()` 改为纯旋转解算（`pb.scale` 永锁 `1.0`），并经 `simplify_fcurves()` 裁掉 75–85% 冗余帧。
  - **重建 <0.1mm 实证闭环**：`reconstruct.py` 废除一切 `except: pass`，完整恢复 `PoseBone`、IK 约束与 `CONSTANT`/`LINEAR`/`BEZIER` 句柄，封包强制执行 `--verify-against` 生成带 SHA-256 与毫米误差表的 `meta/reconstruction_report.json`（实测 `0.009 mm`）。
  - **物理接触间距 + 防僵死 + 空集合 + 1080p 强制门禁**：`audit_blend_redlines.py` V4.0 强制拦截空集合、`<1080p` 工程、缺失脚/腰/颈/IK 控件、连续 `>=22` 帧入画僵死角色，并通过 `--contacts-json` 实测所有锁喉/搭肩/抓腕/捂嘴/扇脸表面间距 `< 3.0 cm` 且 `0` 穿模！
  - **多信号时序持久性切镜**：`prep_shot.py` V4.0 结合 `4×4` 空间 HSV L1 + MAD + 时序持久比，实测 100% 精准捕获含 F121 在内的全部 12 镜且零误报挥手！
### 根因九：“求解器顺序打架 + 无分级重型一刀切 + 晚发现反复全渲染”（V5.0 提速 5×–30× 根治！）
- **深层成因**：① 在 `auto_resolve_arm_clips` / `pull_contacts_to_surface` 之后再做 `BEZIER -> LINEAR` 插值转换或对近身 `CTRL_手_IK` 做 RDP 抽稀，会产生 `0.5–2.0cm` 中点偏移瞬间震出 180+ 微穿模；② 压低 `hip_dz` 躲闪/受击时未配深屈髋屈膝，导致 `clamp_character_above_ground()` 把角色顶回 `+8cm` 抹平垂直落差；③ 对简单慢动片和极端近身格斗片一刀切全走 1080p 重渲染 + 多轮整片返工；④ `contacts.json` 漏写某镜或只审子区间，留到最终 1080p 盲审才暴露返工。
- **结构性根治（V5.0 永久锁定）**：
  - **四组别自动分级路由（`G1/G2/G3/G4`）**：`prep_shot.py` 自动根据切镜/人数/贴身重叠率/光流/亮度判级，慢动片走 2–4 分钟极速稀疏通道，极端格斗片走两段式（先 640p 盲审清零、再跑唯一 1 次 1080p 渲染）；
  - **一键防打架求解器 `bk.finalize_and_solve_scene()`**：永久固化 `Pre-Solve CONSTANT/LINEAR 锁 → auto_resolve_arm_clips → 帧级缓存 0.35cm 安全垫 pull_contacts_to_surface → 联合窗口+协同退让 resolve_remaining_twitches → skip_ik_hands=True RDP 稀疏化 → purge_empty_collections`；
  - **单镜热修 + 哈希复用 + 反死循环熔断铁律**：局部调镜只跑 `audit_blend_redlines.py --frame-range F0:F1`（1.5–4s）+ `fast_preview.py --frames ...`（2s），终包用 `--verified-audit-json` 零重跑复用全帧审计，PNG `compression=0` + `x264 fast` 渲染提速 2–3×；**严禁针对单个卡死帧连续手写 `>2` 个盲猜补丁脚本！** `pull_contacts_to_surface()` 已内置**主接触侧一致锁定（防双侧手单帧突变切换）+ 自动窗内高斯羽化**，`resolve_remaining_twitches()` 已内置 **6 帧抛物弧轨迹重拟合**，`audit_blend_redlines.py` 对连续握持采用 `mean <= max_lim` + `p95 <= max_lim` + `worst <= max_lim + 0.8cm` 物理容差（杜绝 3mm 级 1/24s 过渡帧把求解器锁死）；若 1 轮自动求解后仍有夹死，直接将双人站位/两只手的目标区域（如手腕上下两侧）在源镜头函数拉开 `3–4 cm` 一次重解即过！

### 根因十：“被遮挡下半身扭曲穿模 + 错把背景路人运动当主角移动 + 欧拉角倒水杯口反向”（V5.1 审片三大致命盲区彻底根治！）
- **深层成因**：
  1. **前景遮挡导致下半身失控穿模**：仅靠主摄像机 2D 视角核对（如床榻矮桌、棉被、纱帘、吧台遮住人物腰腿时），极易放过侧卧/坐姿人物骨盆高悬扭曲、小腿扎穿床垫或手肘插进枕头等“画外解剖灾难”；若直接把骨盆 `global_roll` 仅倾斜 `70°` 而不是水平贴实床面（`~91°`）并逐帧把受评网格顶点夹紧至床垫/枕头表面之上，极易出现上半身正常、下半身悬空折叠的恐怖体态。
  2. **未分离“背景静物光流 vs 路人光流 vs 主角光流”导致动静颠倒**：只看整帧平均光流或稀疏抽帧时，当画面背景有大批散场宾客/行人经过而镜头本身锁定、两位主角原地站立不动（或仅末段迈步）时，脚本容易把画面运动错判为“摄像机平移 + 主角齐步走”，把整镜叙事彻底做反。
  3. **Blender `"XYZ"` 欧拉角乘序导致杯口反向倾倒**：当杯柄因朝向右手而先加 `rot_z = π` 时，直接手写 `Euler((tilt_x, 0, pi), "XYZ")` 实际计算的是 `R_z(π) @ R_x(tilt_x)`，把 `R_x` 的 Y 分量完全反向，造成饮水/品咖啡时杯底朝嘴、杯口往外泼水。
- **结构性根治（V5.1 代码与审计永久锁定）**：
  - **1. 强制无遮挡 4 视角三维全身质检（`fast_preview.py --orbit-3d`）+ 顶点级零穿床夹紧**：凡卧姿、坐姿、拥抱、有前景遮挡物或复杂肢体镜头，出终渲染前必须跑 `fast_preview.py --orbit-3d --orbit-frame F`，在隐藏/绕开前景遮挡物的 `2×2` 四视角图（正/侧/顶/斜后 45°）里亲眼检查腰胯、双腿、脚掌与家具接触自然舒展；侧卧须采用 `global_roll ≈ 91°` 水平贴实骨盆+双腿、分段微弯脊柱（`pelvis_roll` / `torso_roll`）+ 逐帧评估网格顶点对床垫/枕头的防穿模夹紧（`BVH = 0`）。
  - **2. 三区分离光流真值（`cv_extract_truth.py` V5.1）**：自动输出 `bg_flow_med_px`（背景固定区域中位光流）、`crowd_flow_p75_px`（非主角区域 75% 分位光流）及 `camera_motion_class` / `hero_motion_class` / `background_crowd_passing`；凡 `bg_flow_med_px < 1.5 px` 一律锁死静态机位，严禁脑补镜头平推或强行让静止主角走路，必须把真实运动还给背景穿行路人。

### 根因十一：“稀疏 8 帧抽检盲区 + 2D 框高噪声泵动深度 + 未锁定抓取接近段上弹”（V12.7 永久加固！）
- **深层成因**：① 用 8 帧稀疏图验收 `20s` 成片时，帧距高达 `~80f (3.3s)`，直接跳过 `2-1` `F084–F102` 抬手穿帮；② `bind_prop_to_ball_hand_curve()` 旧版只锁 `[f_grasp, f_release]`，未锁 `approach_frames`，导致 `auto_resolve_arm_clips()` 把贴胸接近的前臂向上踢 `+16cm` 成“喉咙劈掌”；③ 把带噪 2D 框高直接注入根骨 `Y` 深度，产生 6–25 帧周期的“手风琴前后晃动”（单帧未超 `16cm/f` 逃过旧检）；④ 宴会/散场人群只放 3 个远景慢走路人，丢失原片连续掠肩的真实纵深人流。
- **结构性根治（V12.7 代码与验收永久锁定）**：
  - **高密 `<=1.0s` 验收铁律**：严禁仅凭 8 帧稀疏拼图签发！交付前必须以 **`<=1.0s`（抓取/挽臂/转折关键窗 `0.25s–0.33s`）** 抽帧核验 + **3× 手部/挽臂特写**，100% 覆盖首尾及所有过渡段。
  - **Guard J3 反手风琴晃动硬门禁**：`audit_blend_redlines.py` 自动拦截同镜内 `>=3` 次 `>=8cm` 往复深度折返且峰值步速 `>=2.8cm/f` 的根骨晃动（`[流畅度-前后深度来回晃动]`）。
  - **低弧防上弹 + 锁定接近/撤离段**：`bk.bind_prop_to_ball_hand_curve()` 默认保持水平外绕弧（`arc.z=0`）、限制 `wf.z <= max(w0.z, w1.z) + 0.006`、平滑插值肘极向，并将无碰撞接近/撤离帧一并锁定防求解器上踢。
  - **散场/宴会人流密度基准**：原片背景有成群宾客穿行时，须布置 **`>= 8–10` 名错峰路人**以真实步速沿正确前后方向（`-Y/+Y`）连续掠过主角双肩出画，严禁仅放 2–3 个远景慢速人偶敷衍。
  - **防管道卡死与 0 错超时救援**：`compose_videos.py` 全量 `ffmpeg` 调用强制 `-nostdin` + `stdin=DEVNULL`；`run_machine_worker.py` 超时时若 `audit_report.json` 已为 `0 err` 则自动 90s 确定性渲染封包，不再白白重开 30 分钟 LLM 重试。
  - **V12.8 零空气缝手持物铁律（根治“一拿东西就像飘的”）**：
    - `Guard K1+K2`（`audit_blend_redlines.py`）：运动手持物表面距球手上限由 `15 mm` 收紧至 **`<= 6.0 mm`**（全顶点精确测量）；新增 **静止/慢速重力支撑门禁**（移除旧版 `spd_m <= 3mm/f` 盲区——静止道具必须要么在手里 `<= 6.0 mm`，要么底面落在桌/地面 `<= 2.5 cm`，否则硬报 `[红线6-道具静止悬空]`）；载具子部件自动继承根骨豁免。
    - `bk.attach_prop_to_hand_frames()` / `bk.bind_prop_to_ball_hand_curve()` 默认间隙收紧至 **`0.8 mm`（`0.0008 m`）**，且遇前臂/腕球擦碰时优先微降肘极向而非把球手推远留空气缝；**软体/不规则手持物（折叠衣物/布/袋/脆饼/面包）** 必调 `bk.carve_palm_cradle()` 在底面雕刻球形掌窝承托（`~1.2 mm` 均匀包裹、360° 零空气缝且 `BVH = 0`）；**有柄杯/茶碗** 优先选与 `PROP_FRONT_YELLOW` 高对比度的持物主角色（避开黄人拿黄杯），从柄侧/下腹 `0.5 mm` 贴合。
  - **V12.9 Guard L 饮用杯口高度与 2D 相机射线反投影铁律（根治“茶杯偏低/偏左/挡眼”）**：
    - `audit_blend_redlines.py` 新增 **`Guard L`**（覆盖全部杯/碗 `cup/mug/bowl/茶碗`）：凡倾倒饮用（`tilt >= 12°`）时贴脸侧杯沿低于嘴部 `>7.5 cm` 硬报 `[道具位置-饮用杯口过低]`，杯口中心高于眼片 `>0.8 cm` 或贴脸侧高于眼片 `>0.2 cm` 硬报 `[道具位置-饮用杯口过高挡眼]`；
    - 严禁手猜 `head.z - 0.03`！统一调用 `bk.get_head_landmarks_world(arm)` 获取精确 `eye_world/mouth_world/chin_world`（直立与斜躺通用），并用 `bk.unproject_uv_to_world(cam, u, v, depth_plane_y=...)` + `bk.project_world_to_uv()` 按原片标尺图锁定每拍 `(u, v)`（误差 `<0.06`）。
  - **3. 世界空间持杯饮用解算器（`previs_props.orient_cup_for_drink()`）+ 审计 Guard G 硬拦截**：严禁手写欧拉角倒水/喝咖啡！所有持杯饮用动作必须先锁定 `rot_z` 使杯柄指向持杯手，再在世界空间左乘 `R_tilt @ R_yaw` 让杯口 `+Z` 严格朝向人物嘴部（`dot(up, to_mouth) > 0` 且 `dot(handle, to_hand) > 0.5`），且强制传入 `to_euler("XYZ", prev_euler)` 连续欧拉分支消除 `±180°` 单帧闪跳；`audit_blend_redlines.py` V5.1 Guard G/G2 逐帧检测嘴边杯具倾倒方向与所有动画道具非切镜帧 `>35°` 闪跳，违规直接 `FAIL` 拦截！

### 根因十一：“多人群散场交错穿模 + 复杂背景退化成简陋灰盒子 + 漏检背景配角 BVH”（V5.2 多人群/复杂公共场景彻底根治！）
- **深层成因**：
  1. **手写直线插值 + 进退场静态停泊导致多人群大面积穿模**：给多名背景路人手写 `lerp(start, end, clamp(t))` 时，未出场前与离场后多位路人滞留在相同起止点造成上百帧持续重叠，且斜向交叉走线必然互穿或穿柱；挽臂双人间距 `<0.56m` 时也易出现前臂互穿。
  2. **多人场景跳过全角色全环境 `BVHTree` 审计**：若只对近身打斗或单人特写跑 `BVHTree` 零穿模、对多人群戏份“免检放行”，十几处背景人群穿模和远柱穿模会直接漏进交付成片。
  3. **复杂门廊/宴会/街景背景偷工减料成光秃灰盒子走廊**：面对带雕花块石墙、绿饰门框、多层盆栽、米白门厅立柱与迎宾女侍、经典列柱、铁艺护栏、暖光门厅拱廊与灯球的复杂实景，只摆几块灰板配黑背景会显得极度简陋失真。
- **结构性根治（V5.2 代码与审计永久锁定）**：
  - **1. 三泳道连续防撞人群引擎（`previs_motion.compute_collision_free_crowd_paths()`）**：凡 `>=3` 名背景穿行人群，一律按并行不交叉泳道连续匀速进出场（**严禁在视野附近静态停泊扎堆**），经多轮 `2D` 刚体两两排斥 + 主角/立柱/护栏避障投影与时序平滑；双人挽臂须保持 `>=0.58m` 髋距并错开前臂 `Y/Z` 平面，确保 `P01 <-> P02` 零穿模。
  - **2. 零免检全片全员 `BVHTree` 门禁**：**所有镜头（无论单人、对话、多人群还是静态景）渲染前必须 100% 跑通全帧 `step=1` 全角色（含所有 `BG*` 背景路人）× 全角色 + 全静态建筑网格的 `BVHTree` 扫描，要求 `TOTAL_PAIRS == 0`**，严禁任何案例跳过穿模检测！
  - **3. 复杂背景三景深精装工具 + 硬门槛**：在 `previs_arch.ArchBatchBuilder` 永久固化 `rusticated_pier()`（块石柱）、`iron_railing()`（铁艺护栏）、`potted_palm_bush()`（4 层紧凑绿植盆栽，禁止长棍贴片）；复杂公共/多人场景必须做齐**前景框景（石墙/门饰/绿植）+ 中景建筑地标（门厅立柱/礼仪配角/列柱护栏）+ 远景暖光空间（门厅窗格/拱廊/吊灯，消除死黑空洞）**，`audit_blend_redlines.py` V5.2 对 `>=4` 人场景强制要求非地面面数 `>=420` 且材质分层 `>=4` 色！

### 根因十二：“单网格角色肢体自穿漏检 + 抱胸弓弦拉直内扣 + 抽帧跳过整镜”（V5.3 本地与 4090 云端彻底根治！）
- **深层成因**：
  1. **单网格蒙皮角色的自穿盲区**：当复用客户自带的单网格蒙皮底模（如 32 骨混合 FK/IK `P01_平面着色`，头/胸/上臂/前臂/圆球手/腿全在同一个 `Mesh` 内仅靠顶点组区分）时，传统 `obj_A != obj_B` 的 `BVHTree` 检测只能抓“人物互穿/人物穿桌墙”，对**角色内部前臂穿胸、双臂抱胸互穿、圆球手穿大腿**完全失明！
  2. **抱胸/交叉臂超臂长拉伸导致手肘强行内扣扎胸**：若抱胸手腕目标距肩关节 `|W - S| > 0.85 * (L1 + L2)`（甚至超过 `L1 + L2`），两段臂被拉成绷紧弓弦，无论极向怎么外推，手肘都会被拉进肋骨/胸廓形成“胳膊与身子重合穿模”。
  3. **抽帧质检跳过整镜**：8 帧抽检列表漏掉某个完整分镜（如只抽 `S01/S02/S04` 漏掉 `S03`），会导致该镜穿帮直接滑过人工目视复核。
- **结构性根治（V5.3 本地 + 4090 云端永久锁定）**：
  - **1. 审计 Guard H（单网格按顶点组拆件自穿硬拦截）**：`audit_blend_redlines.py` V5.3 新增 Guard H，自动识别任意单网格蒙皮角色，按身体部件顶点组（`TORSO`、`HEAD`、裁去近端 14cm 肩窝的 `UARM_L/R`、含手部的 `FARM_L/R`、`THIGH_L/R`、`SHIN_L/R`）逐帧实时构建部位 `BVHTree`，凡非相邻部件重叠直接报 `[红线1-单网格肢体自穿]` `FAIL`！
  - **2. 抱胸/交叉臂动力学铁律**：交叉抱胸时手腕距肩必须控制在 `≤ 0.82 * (L1 + L2)` 留足屈肘余量，肘极向置于体侧偏前外展（`|X| ≥ 0.80m`），左右前臂在 **`Z`（`≥ 18–24cm`）与 `Y`（`≥ 8–12cm`，整体位于胸前 `Y ≤ -0.32m`）双轴错层**，确保 `EXT_PAIRS == 0` 且 `SELF_PAIRS == 0`。
  - **3. 100% 全分镜抽帧覆盖门禁**：出终片前的预览拼图与终审拼图必须强制覆盖时间轴上**每一个切镜段落（`S001..S00N` 每镜至少 1–2 帧）**，严禁跳过任意分镜！

---

### 根因十三：“未滤波光流相机抖动 + 原始动捕深度泵动与头部单帧闪跳”（V9–V11 血泪教训：镜头/人物疯狂抽搐！）
- **深层成因**：
  1. **直接把原始 `cam_track.json` 光流结果写进三脚架静镜/缓推镜**：曾在 `2-1` 中造成 **358 次镜头方向正负翻转（sign-flips）**、在 `2-3` 中造成 **137 次每 18 帧癫痫式抽搐（`max_cam_drot = 4.35°/f`）**，客户一眼退货。
  2. **未解缠绕、未锁深度的原始 2D→3D 动捕跳动**：曾在 `2-2` S1 中造成角色根节点每帧 `±8cm` 深度前后泵动以及 **53 处单帧最高 `22.8°` 的转头抽搐**。
- **结构性根治（V11 永久锁定）**：
  - **1. 镜头零抽搐铁律（`camera_sign_flips == 0`）**：凡三脚架固定镜或背景静态镜，**严禁注入原始光流 `cam_track.json`**，直接锁死静态相机（`max_cam_drot == 0.00°/f`）；凡真推拉摇移镜，一律拟合光滑单调多项式/贝塞尔曲线（`camera_sign_flips == 0`、`max_cam_drot <= 0.15°/f`、非切镜帧 `non_cut_spikes == 0`）。
  - **2. 角色轨迹解缠绕 + Savitzky-Golay 平滑 + 静止镜锁深度**：近景静立镜头锁定角色世界深度 `Y` 防单目尺度泵动；全部头部/躯干/手臂旋转先做角度解缠绕再做零相位 Savitzky-Golay 滤波，保证 **`max_head_world <= 2.5°/f`、`max_root_dl <= 12mm/f`、`0` 单帧跳变**。

### 根因十四：“直立人偶整体侧歪 50° 假装躺床”（V11 血泪教训：下半身像死尸木板！）
- **深层成因**：
  - 为了图省事做床榻卧姿/趴卧戏（如 `2-1`），直接把直立骨架整体侧倾 `rot_y = +50°` 悬斜在背景前，结果骨盆与双腿像一块僵硬直木板斜插在画面中，毫无活人支撑感，且若膝盖弯太高（`28°–42°`），小腿和脚会莫名其妙扎进画面左下角穿帮。
- **结构性根治（V11 真解剖趴卧/侧卧铁律）**：
  - **实木家具真高度 + 真实趴卧撑肘 (`趴卧撑肘` Sphinx Pose)**：先按真实尺寸建床榻/软垫（如 `BED_TOP_Z = 0.420m`），让角色**骨盆与双腿水平平贴在床面上**（`root rot_x ≈ +74°`，双膝仅微弯 `10°–14°` 贴床舒展绝不翘脚戳进画角），再通过多段脊柱真实反弓（`腰 ≈ -30°`、`躯干 ≈ -32°`）把上胸与双肩自然水平抬起面向镜头，撑床肘腕紧贴床垫表面；
  - 凡卧姿/坐姿/遮挡戏，出渲染前必须过 `fast_preview.py --orbit-3d` 四视角检查 + 全帧 `BVHTree` 零穿床垫扫描。

### 根因十五：“分段 `if/else` 驱动道具跳变 + 错把中式茶碗做成咖啡马克杯 + 对持物臂盲跑穿模修复”（V11 血泪教训：杯子瞬移跳过来！）
- **深层成因**：
  1. 用 `if f < F_GRASP: cup = tray_pos else: cup = hand_pos` 分段切换道具位置，导致 `F133→134` 抓起瞬间与 `F312→313` 放下瞬间茶杯凭空瞬移跳跃；
  2. 未放大核对原片器型，把**无把手的宽口敞沿中式茶碗**套成了带大把手的西式马克杯；
  3. 对持杯右手盲跑 `bk.auto_resolve_arm_clips()`，结果防穿模求解器为了躲避茶碗把右手猛拉远离杯壁、把肘部翻转举过头顶！
  4. 球手末端（`手掌.R`）球体延伸超出腕关节中心约 `5.6cm`，若未计入 `GRASP_DX = -(PROP_R + hand_radius_w + 0.056)` 偏置，球手会直接扎穿杯壁。
- **结构性根治（V12.6 机械零浮空抓握 + `Guard K` 红线铁律）**：
  - **两类标准机械抓握 API（严禁手写近似偏置或分段 `if/else`！）**：
    1. **行进/挥手随身持物（手驱道具，如 `1-3` 脆饼/手机/挎包）**：调用 `bk.attach_prop_to_hand_frames(prop_obj, arm, side, f_start, f_end, local_dir=(...), clearance_m=0.002)`，用 `BVHTree` 二分精确把道具贴合到 `{prefix}_手掌.{side}` 外表面 `+2.0 mm`（0 穿模、0 浮空），烘焙连续解缠绕 `location/rotation_euler`（`LINEAR`）并自动锁定该臂帧段；
    2. **桌面/托盘拿起→饮用→放下（道具曲线驱手，如 `2-1` 茶碗 / `2-3` 咖啡杯）**：先构造唯一一条 C² 连续 `prop_poses: dict[int, (loc, euler_xyz)]`（`f < f_grasp` 与 `f > f_release` 必须绝对静止），再调用 `bk.bind_prop_to_ball_hand_curve(arm_obj, side, prop_obj, prop_poses, f_grasp, f_release, grip_dir_local=(1,0,0), clearance_m=0.0025, approach_frames=12, retreat_frames=12)`，逐帧 `BVHTree` 二分反推 `CTRL_手_IK.{side}` 使球手紧贴杯壁 `+2.5 mm` 并自动生成 C² 伸手/收手过渡弧，同时自动锁定该臂帧段；
  - **精准还原原片器型**：中式茶碗用无把宽口弧碗、西式杯才加把手，保持明黄色 `PROP_FRONT_YELLOW`；
  - **自动隔离防穿模/去抽搐求解器**：上述 API 会自动写入 `arm["_wm_locked_arm_L/R"]`，`bk.auto_resolve_arm_clips()` 与 `bk.resolve_remaining_twitches()` 将自动跳过锁定帧段，绝不再把抓握球手推离杯壁；
  - **硬拦截 `Guard K`（`[红线6-道具浮空/意念漂移]`）**：`audit_blend_redlines.py --step 1 --strict` 强制检查所有移动（`>3 mm/f`）的手持/黄色道具与最近可见 `手掌.L/R` 的真实 3D BVH 表面间距，**连续 `≥2` 帧 `> 1.5 cm` 或单帧 `> 3.5 cm` 或非切镜瞬移 `> 35 cm/f` 一票否决**！仅真实抛投/自由落体物体可显式标注 `obj["_wm_projectile"] = True`。

### 根因十六：“低位贴边假挽臂 + 切镜首帧/头部瞬转抽搐 + 群演走位轴向颠倒”（V11–V12.6 血泪教训！）
- **深层成因**：
  1. 后期把高位交叉臂钩改成了贴着底框/体侧的窄肘靠拢，虽然 BVH 穿模为 `0`，但画面看两人胳膊完全没挽上（`2-2`）；
  2. 旧版审计跳过 `{cut-1, cut, cut+1}` 且只查头部平移不查旋转，导致切镜首帧瞬跳（`2-3 F228→229` `5.5–6.0 cm`）与单帧猛甩头（`F37/43` `33°/f`）漏网；
  3. 群演在纵深走廊/通道里被随手写成纯左右 `X` 传送带横穿（`2-2 S1` `span_X=5.8m` vs `span_Y=0.3m`），而原片是沿相机前后纵深 `Y` 擦肩走过。
- **结构性根治（V12.6 一键高位真挽臂 + `Guard J1/J2` + 群演轴向铁律）**：
  - **一键高位交叉臂钩 API**：双人挽臂一律调用 `bk.apply_high_crossed_arm_hook(arm_outer, side_outer, arm_inner, side_inner, f_start, f_end, hook_lift_m=0.055, fwd_bias_m=0.065, gap_m=0.004)`——外侧臂（`arm_outer`）大臂外拱留出三角肘窝，内侧臂（`arm_inner`）从其大臂后下穿入并将前臂与球手**明确抬至对方肘窝正前方高位**，内置双臂精确 BVH 间隙扫描并自动锁定双臂帧段，严禁退化成底边贴靠假挽；
  - **切镜首尾与头部旋转硬拦截（`Guard J1/J2`）**：切镜边界前必须 `CONSTANT` 插值且 `f_cut` 与 `f_cut+1` 速度连续（`cut_entry/exit` 根 `>4.5 cm` / 腕 `>5.5 cm` 且 `>3×` 邻帧即报红线），非切镜单帧头部旋转 **`> 18°/f`**（`head_rot_snap`）一票否决；
  - **背景群演走位轴向保真**：逐镜头目视核对原片路人是**纵深前后穿行（`Y` 轴为主，由远及近/由近及远擦边）**还是**横向左右穿行（`X` 轴为主）**，严禁把前后纵深走廊人流画成左右横向传送带！
  - **客户认可版本只增量不退化**：凡客户已点名认可某版动作/构图/运镜，必须直接从该版 `.blend` 或脚本提取锁定该层曲线，**只升级用户要求改动的层**，并用 `3×` 局部放大对比图逐帧肉眼复核（严禁仅凭 4×5 缩略图放行手持道具与挽臂！）；
  - **对比视频标准口径**：正式交付与日常验片统一采用 **`W×2H` (`vstack_2h`)**（原片在上、白模在下、无缩水无拉伸，宽银幕精准补回等像素纯黑上下黑边），配合 `qa_compare_motion.py --cuts ... --skip-pose-align` 产出全片拼图与帧间跳变检测。

### 根因十七：“长镜头人物反复出画后动捕断轨、画外弹射瞬移与逐帧景深抖动”（V11.6 血泪教训：人跳来跳去、突然出现突然消失！）
- **深层成因**：
  1. 在手持长镜头（如 `1-1` `coastal_road_dialogue-1` 894 帧无切镜对话甩摇）中，主角反复出画再入画时，`RTMW3D-X` 会把同一人切成多条碎片 `track_id`；若只取最长单轨则一出画即彻底脱节；
  2. **硬拉画外走廊弹射陷阱（V11.5 教训）**：若在出画/入画边界 6–8 帧内把人物硬拉到 `2.15×` 视锥外走廊再弹射回画面，人物会在每个段界以 `3.5–4.2 m/s` 猛冲进出（视觉上就是“**突然出现、突然消失**”）；
  3. **逐帧 2D 肩宽反算景深 + `if visible:` 切态 + 底边手腕误检**：角色一侧身 2D 肩宽缩半就会导致前后 `±0.5–1.0m` 景深抽动；出画帧跳过头向更新会在入画瞬间打出 `0.24 m/帧` 甩头跳变；底边低置信度手腕误检导致手臂疯狂乱抖。
- **结构性根治（V11.7 双射线全局平滑轨迹 + 真 2D+3D 动捕手臂铁律）**：
  - **1. 全可见段拼接 + 精确线性双射线（`u + v`）全局最小加加速度求解（`mocap_retarget.stitch_actor_visible_segments()` + `solve_global_smooth_world_xy()`）**：把同一角色所有碎片轨拼成完整可见帧表后，用**单一全局最小加加速度线性方程**联合求解全片 `X[1..N], Y[1..N]`（同时加入精确线性水平射线 `u` 与垂直射线 `v` 约束 + 按段平滑物理景深先验 + 仅在真画外内段迭代施加柔和软排斥，**严禁在段界 6–8 帧硬弹射！**），落地恒定高度 `Z = BASE_Z` 不陷地不上下跳，实测根节点最大步速 `0.037–0.056 m/f`、2D 头部误差 `< 3%`、人物随摇镜自然滑出/滑入画框，并通过 `audit_blend_redlines.py` **Guard I**（`root_slingshot` + `root_teleport` + `head_boundary_snap`）硬拦截保护；
  - **2. 零伪造真 2D+3D 动捕手臂 + 零反转躯干朝向（`retarget_true_3d_mocap_arms()` + `solve_torso_yaw_from_nose_shoulders()`）**：
    - **严禁把已追踪到的真动捕手势覆盖成静态手写常数，也严禁让已经离开底边的手腕在画内抽搐！** 一律用**施密特迟滞门控**（`conf_seed ≥ 0.54` 持续 `≥ 3` 帧才认定为真在画内手势，再向邻帧放宽至 `conf_keep ≥ 0.42`，严格要求 `v ≤ H − 16`）+ **侧身重影手腕抑制**（`dist(L,R) < 0.045W` 且弱侧比强侧低 `≥ 0.16` 时丢弃弱侧重影），叠加真实 `body_3d[k][2]` 相对景深与保峰 `win=7` SG 轻滤；**一旦手离开画框底边，12 帧内平滑垂落到体侧自然静置（`z=0.78*sc` 位于底框之下），绝不采信 `0.25–0.46` 底边幻觉抽搐入画！**
    - **严禁写反 `create_blockman` 躯干朝向符号**：初始面朝 `(0, -1)` 绕 `+Z` 旋转后朝 `(+sin, -cos)`，故面向相机必为 `atan2(-cam_fwd.x, cam_fwd.y)`，并由无噪声 `u_nose - u_sh_mid` 决定左右偏转；全片 1..N 帧统一连续求解头向（`win=7` 相关性 `0.95–0.99`），严禁 `if visible:` 跳过画外帧。

### 根因十八：“首帧隐藏载具 + 父级/约束动态物体审计盲区、摩托跨坐穿车、旧骨架断链滑轮陷地”（V11.8 血泪教训：红线审计报 0 穿模但 3D 环视仍有真穿模！）
- **深层成因**：
  1. **审片脚本双盲区（`audit_blend_redlines.py`）**：
     - 旧版只在保存帧一次性过滤 `not o.hide_render`，导致**首帧隐藏、片中才显示的动态载具**（如 `1-1` `F473–F569` 路过的摩托车 7 个网格）整段被跳过审计，隐藏了 39 对骑手直穿车座/车身/前叉/车轮的严重穿模；
     - 旧版仅用 `bool(o.animation_data and o.animation_data.action)` 判定动态环境，**漏掉了靠父级空物体或约束驱动的物体**（`o.parent` / `o.constraints`），导致其 BVHTree 冻结在首帧；且未校验动态道具穿地与动态道具互穿。
  2. **窄幅行走腿部限位 + `hide_viewport` 矩阵冻结（`1-1` 摩托车）**：复用 `_solve_2bone_leg_fk`（外展仅 `±0.24 rad`）无法跨开车身；`手扶杆承托` 误向后伸入驾驶者髋部；空物体在 `hide_viewport=True` 隐藏帧（`F1–472`）下读取 `matrix_world` 会冻结在最后一次可见帧导致入画瞬间 `5.85 m` 跳变。
  3. **旧骨架替换后遗留断链约束与道具陷地（`1-2` 轮滑鞋）**：升级 V8 骨架后删除了旧骨架，`P01–P03 · 左/右滑轮` 的 `COPY_LOCATION` 目标变成 `None`，整只滑轮停在旧关键帧 `z = -0.070～-0.118 m` 陷入路面，且与脚底脱节、交叉步时左右及跨角色互穿（最高 `155.9 mm`）。
  4. **3K/4K 长镜头 QA 内存溢出（`qa_compare_motion.py`）**：一次性把 `3072×3456 × 894` 帧全分辨率读入内存需 ~57 GB 触发 `ArrayMemoryError`。
- **结构性根治（V11.8 零盲区审计 + 载具/脚部穿戴铁律）**：
  - **1. 零盲区硬审计（已固化进 `audit_blend_redlines.py`）**：
    - 纳入所有当前可见 **或** 自身/父链含动画/驱动器/约束的网格，在逐帧循环内动态按 `o.hide_render` 判定显隐（隐藏帧自动跳过且清空 `prev_prop_axes`，避免隐藏转显示首帧误报旋转跳变）；
    - 递归检测父链动画与约束实时重建 BVHTree；
    - 新增**动态道具/载具陷地硬门禁（`< -15 mm`）**与**动态道具互穿硬门禁**（跳过同父级整车子部件）。
  - **2. 骑行/跨坐载具标准解法**：按真实比例收窄车座与车身、前叉立柱置于车把正下方；用无窄幅限位的跨坐 FK + **+6 mm 膨胀安全垫 BVHTree 迭代求解**确保骨盆/大腿/小腿/脚与全部车身部件零穿插；读取隐藏父级空物体轨迹时**必须用 `Matrix.Translation(ep.location) @ ep.rotation_euler.to_matrix().to_4x4()`**，杜绝 `hide_viewport` 冻结跳变。
  - **3. 穿戴道具（轮滑鞋/滑板/靴子）防断链铁律**：凡替换旧骨架后，**必查全场景 `o.constraints` 是否出现 `target is None`**；脚部穿戴物须清除旧约束、将顶面归一化至 `z=0` 并逐帧贴合新骨架 `脚.L/R` 中心与朝向（顶面距脚底留 `6–10 mm`、底面距地面 `>= +3 mm`）+ BVHTree 鞋间防互穿，且使用 `LINEAR` 插值防贝塞尔过冲陷地。
  - **4. 3D 环视复核 + 流式 QA 降内存**：含载具/紧贴交互/手臂遮脸的镜头**必须额外渲染 3D 侧视/斜视近景图**（不能只看单机位 2D 正视图）；`qa_compare_motion.py` 读帧时流式缩放至宽 `960 px`（偶数高），峰值内存压至 `< 2 GB`。

### 根因十九：“钉地后蹲着走”（V12.5 血泪教训：脚是钉住了，可人一直半蹲、膝盖弯 40°+，姿势怪异！）
- **深层成因（四个叠加，缺一不可修）**：
  1. **没做腿长比例重定向**：直接把原片人物（腿长 0.86–0.91 m）的脚踝世界坐标钉给人偶（腿长 0.809 m），再把骨盆固定在“地面 + 标准髋高”，腿够不着只能靠降髋硬凑 → 平均降髋 7–8 cm，站立相屈膝中位 37–39°。
  2. **把整段接触期的踝关节都钉死**：脚跟抬起（toe-roll）时踝关节本来就该绕脚尖往前上方滚动，钉死踝 XY 会把后腿拉长。
  3. **把落地前减速的摆动帧也当成接触**（GVHMR 速度型接触概率 0.55–0.85 时脚还在挪 1–3 cm/帧），脚“提前落地”把前腿拉长。
  4. **对“绝对髋高”做平滑下包络**：原片骨盆起伏在双支撑期是尖谷，平滑绝对高度会把整条曲线往下压，85% 的帧被无故降髋约 1 cm（近直腿时 1 cm ≈ 10° 屈膝）。
- **结构性根治（V12.5 已固化进 `path_solver_v12` / `mocap_retarget`）**：
  - 顺序固定为 **GVHMR→镜头世界 → `retarget_leg_proportions` → `pin_foot_contacts` → `root_height_for_leg_reach`（末位保险） → `apply_pinned_feet_to_rig`**，一律用 `mr.apply_pinned_walk_from_mocap_track(..., mocap_doc=, shot_f0=)` 一步完成，严禁手拼旧链路；
  - 钉地强度 = （1 − 脚跟抬起权重）×（接触置信渐入），只在“脚跟着地 + p ≥ 0.85”时 100% 钉死；
  - 末位保险只平滑**额外下降量**、`knee_margin=2mm`、`max_drop=4cm`、只约束支撑腿（摆动腿允许差 1.5 cm 自然伸直）；
  - 验收：`retarget_stats.k_rig_over_subject` 合理（0.8–1.1）、`reach_stats.max_drop_capped_frames == 0`、侧视渲染亲眼确认直立行走；人偶相对原片“多出的屈膝”中位 `< 1°`。

### 根因二十：“预处理退化结果被当成测量值 + 自然外景被自动塞进城市楼群”（V12.5 自检发现）
- **深层成因**：
  1. Blender 特征点在天空/水面/虚化背景里只找到 ~20 个点，静默退回“规范静止机位”（`solve_method: fallback_canonical`），下游照样当成实测相机用；
  2. 自动布景用色板“上墙/中墙”图像条带面积判断城市程度，可这两个条带在自然外景里其实是深色树林 → 湖边棕榈林被塞进一排远景楼房。
- **结构性根治**：
  - `v125_prepass.json` 的 `summary.warnings` 显式列出 `CAMERA NOT MEASURED` / `SCENE GEOMETRY ASSUMED` / `NO GVHMR TRACKS`，Agent 提示词逐条转述，**有警告必须先处理（VGGT 重解或 2D 反解相机），严禁当成实测数据直接出片**；
  - `previs_autoset` 只有在 **MoGe-2 检出墙面** 或 **YOLO-World 检出窗/门/路灯/柱/车** 时才建远景楼群，否则只出远山 + 树丛（打印 `backdrop = nature`）。
