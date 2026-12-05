---
name: blender-previs-craft
description: >-
  Cinema-grade Blender 3D white-model (Previs / Layout) visual craft & dynamic action choreography
  skill. Trigger alongside blender-white-model-delivery whenever producing white-model videos from
  reference clips. Replaces amateur grey-box stacks, dark charcoal backgrounds, thick black ink
  outlines, rigid purple sticks, bare cylinder props, and stiff upright poses with studio-benchmark
  sculpted low-poly organic terrain (previs_terrain.py), clean daylight sky/matte shading,
  deformable curved tapered VFX ribbons (previs_vfx.py), multi-part yellow-hilted/silver-bladed
  props (previs_props.py), athletic full-body acrobatics & exact screen-height push-ins
  (previs_motion.py), and post-export pixel QA (qa_compare_motion.py).
---

# Blender 影视级白模美术工艺与高动态表演规范（Previs Craft V12.0 曲面球手人偶 + 多部件载具/道具库 + 彩色精建场景）

本 Skill 与 `blender-white-model-delivery`、`agy-anti-downgrade` 配套执行，用于把白模作品永久拉升到**一线动画工作室基准水准**（默认 26 骨骼 V12 超椭圆收腰曲面球手人偶 `silhouette="volumetric_v12", hand_style="ball"` + `previs_props.py` 纯 `bmesh` 载具/家具/手持道具库 + 彩色多层次 3D 建筑/自然布景 + 柔光 AO 标定渲染 + 六大审核红线 0 失误）。

> [!IMPORTANT]
> **八大“严禁敷衍与穿帮”铁律（每次制作新视频必须逐条兑现）**
> 0. **严禁黑白灰盒背景 + 默认 V12 曲面球手人偶 + 零抽搐镜头**：
>    - **绝对禁止黑白色、死暗灰盒或平板假墙背景！** 一律使用 `bk.setup_soft_ao_scene(..., samples=8)`（EEVEE 8 采样极速柔光 AO 色卡标定），并优先 **1 行调用 `previs_sets.build_preset_set(...)`**（8 套高精彩色 3D 场景预设：`chinese_tea_bedroom` / `colonial_banquet_courtyard` / `colonial_hotel_corridor` / `retro_hk_office` / `modern_living_room` / `coastal_highway` / `night_city_road` / `shopping_mall_atrium`）再微调前景道具，既省 40% Token 又零穿模；
>    - 全员默认使用 **`bk.create_blockman(..., silhouette="volumetric_v12", with_hands=True, hand_style="ball", use_arm_ik=True)`**（流畅收腰 V 形胸腔 + 肌肉饱满胶囊四肢 + 贴合曲面纯白胸贴；`volumetric_v6` 完整保留向后兼容；仅客户明确指定时才切 `hand_style="five_finger"`）；
>    - 固定/缓推镜头**严禁直接注入原始光流 `cam_track.json` 抖动**（必须 `camera_sign_flips == 0`），角色头部与深度必须解缠绕 Savitzky-Golay 平滑；
>    - 卧姿/趴卧严禁把直立人偶侧歪 `50°` 假装躺床（必须水平贴实真实高度床面 + 脊柱反弓 + 低弯膝防脚戳画角）；手持道具必须用**单条 C² 连续轨迹曲线**反推球手腕位（杜绝 `if/else` 瞬移跳变）；双人挽臂必须做 V6 高位开放拱门交叉臂钩（`Z≈1.15–1.25m` 清晰扣紧）。
> 1. **严禁用旋转方盒子堆山坡、雪山、岩石或云朵**：所有自然地形/雪岭/悬崖/巨石/前景掩体雪脊/云团，**必须**调用 `previs_terrain.py` 生成真三维低多边形三角碎面（Flat Shading + 多级雪岩分色），并尽量根据原片天际线轮廓回投 `(x, z)` 轮廓点；云朵必须用 `build_soft_cloud()`，严禁悬空灰长条！
> 2. **外景与室内渲染严格分制（严禁外景死黑炭灰，更严禁室内用 `paint.sl` 拍扁成未渲染平色块！）**：
>    - 外景/晴空镜头使用 `setup_workbench_scene(..., style="outdoor_clean")`（`paint.sl` + 精确 sRGB `(156,194,217)` 天空蓝 `SKY_DAYLIGHT`，关闭黑描边与重黑 Cavity）；
>    - **室内/地下/建筑封闭镜头必须使用 `style="indoor_clean"`**（已锁定 `studio_light="Default"` + `show_specular_highlight=True` + `cavity=1.0` + `show_object_outline=True`），并建齐真实三维建筑细节（如多段切线对齐弧形拱肋与筒形拱顶壳、顶灯/壁灯/地面光斑、满载书架、带穿线管与百叶门的配电设备等），绝不允许用几块光秃平灰板敷衍场景！
> 3. **严禁用笔直长方体棍子冒充飘带、光束、水流或能量轨迹**：所有青绫/绸带/魔法光束/拖尾，**必须**调用 `previs_vfx.py` 的 `create_vfx_ribbon_rig()`（6 顶点双色调中心高光截面 + 柔和藕荷紫 `VFX_LAVENDER`/`VFX_LAVENDER_EDGE`）+ `key_screen_curve()` 直接按原片 `(u, v, depth)` 精确对齐曲线宽度与轨迹，并用 `finalize_visibility()` 锁定进出场 `CONSTANT` 杜绝无关帧残影重叠！
> 4. **严禁用单根光秃圆柱体代替长剑、剑鞘、卷轴等核心道具**：武器与近景道具**必须**调用 `previs_props.py` 的复合建模函数（如 `add_sword_prop`：槽位 0 明黄剑柄与护手过红线 #5 + 槽位 1 银白菱形剑刃；`add_scroll_sheath_prop`：带护手与金属尾帽并提供 `get_prop_tip_world()` 供末梢细丝带挂载）。
> 5. **严禁动作僵直直立飘移——必须匹配原片真实身体倾角、空中 360° 转体/空翻、大屈髋屈膝与直臂伸展**：
>    - 角色需要轻盈武打/舞蹈/女性/特技身形时，启用 `create_blockman(..., with_hands=True, proportion="agile")`（保留全部 34 骨骼五指与防脱节球，髋/膝结构已支持高达 `-100°` 抬腿与 `+120°` 屈膝零穿模）；
>    - **空中与地面高动态腿部必须真正到位**：冲刺大步前抬腿后蹬腿、落地深蹲屈膝（`thigh_x` 达 `-1.35 rad`, `calf` 达 `1.85 rad`）、凌空团身抱膝（`thigh_x` 达 `-1.68 rad`, `calf` 达 `2.04 rad` 配合 `3/4` 侧身与髋部外旋 `thigh_y: -0.25(L)/+0.25(R)` 防透视吞掉屈膝）、高空背身起跳与 360° 连续解卷绕空翻（用连续无跳变欧拉角 `yaw/roll` 跨越 ±180°）；
>    - **严禁仙人掌式僵硬弯肘**：`CinemaHeroController.bake_shot()` 默认按真实臂长 `98.8%` 自动设定 `max_r`，挥剑、张臂滑翔、高举 V 字下坠时手腕目标必须给足全伸展坐标，做出干脆利落的直臂武打剪影；
>    - 镜头推近特写（如从远景 20% 屏高瞬间推近到 78% 屏高）必须用 `hero_root_for_screen_box()` 算准真实景深变化，绝不能漏掉推拉景别变化！
> 6. **严禁回眸动作过度转背**：先核对原片肩膀与头部的真实分担比例——若原片只是头大力转 70°–90°、肩膀仅微斜 20°–30°，严禁把躯干硬转 120° 变成纯背身；反之若原片确实是纯背身（如高空背身起跳），必须真实转到 `±180°` 隐藏胸贴与眼睛。
> 7. **严禁只看缩略图验收、严禁“一镜跨区穿帮”与“导出不终检”**：多镜头分区域布景必须相隔 `>= 150m`；**终检前必须额外导出 3 倍人物局部放大对比图**核查四肢屈伸、膝盖剪影、正背朝向与持械姿态；打包输出 `PACK_AND_CHECK_OK` 后，必须运行 `qa_compare_motion.py` 并逐张目检 `final_verify_1..4.jpg`。

---

## 核心模块化 API 速查（均位于 `blender-white-model-delivery/scripts/`）

### 1. 影视级洁净渲染初始化（`blender_kit.py`）
```python
scene = bk.setup_workbench_scene(
    width=W, height=H, fps=fps, fps_base=fps_base,
    frame_start=1, frame_end=N,
    style="outdoor_clean",  # 外景浅天蓝无黑描边；室内用 "indoor_clean"
)
arm = bk.create_blockman(
    prefix="主角", body_rgba=bk.PALETTE["ROLE_RED"],
    with_hands=True, proportion="agile",  # 武打/特技用 "agile"；常规写实用 "standard"
)
```

### 2. 低模有机雪山/地形/岩石/前景掩体/柔和云朵（`previs_terrain.py`）
```python
import previs_terrain as pt

# (1) 沿原片精确 (x, z) 天际线轮廓构建碎面雪山墙（自动 4 级雪岩分色）
pt.build_organic_mountain_wall(
    "三镜主雪山", profile_xz=[(-12, 11.5), (-4, 8.2), (2, 3.6), (9, -0.5)],
    y_front=22.0, depth_y=6.5, z_bottom=-3.0, subdiv_x=44, subdiv_z=20,
    noise_amp=0.85, seed=3, palette_mode="snow_rock",
)

# (2) 可行走有机斜坡雪岭（带精确 surface_z(x, y) 高度查询防陷地！）
ridge = pt.build_organic_ridge_terrain(
    "一镜奔跑雪坡", profile_xz=[(-6, 0.2), (-1, 0.7), (3, 2.2), (6, 4.2)],
    y_center=1.5, y_front_span=2.8, y_back_span=4.0, seed=1,
)
ground_z = ridge.surface_z(x, y)  # 传给 CinemaHeroController 的 ground_z!

# (3) 锯齿状前景掩体雪脊 & 碎面岩峰 & 柔和云团
pt.build_foreground_crest("二镜前景雪脊", profile_xz=[...], y_pos=-0.75, seed=2)
pt.build_organic_rock_outcrop("谷中巨岩", center=(0.4, 4.2, 0.8), radii_xyz=(1.8, 1.3, 1.4))
pt.build_soft_cloud("高空云A", center=(-4.0, 26.0, 14.5), scale_xyz=(4.5, 1.0, 1.4), seed=10)
# (4) 屏幕空间精确天际线山体/前景掩体（1:1 匹配原片 (u, v) 山脊剪影，无多余山墙挡天空！）
pt.build_screen_backdrop_mountain(
    "二镜前景掩体雪脊", cam_loc, cam_tgt, lens=35.0,
    profile_uv=[(-0.1, 0.72), (0.25, 0.76), (0.55, 0.65), (0.85, 0.56), (1.1, 0.42)],
    depth=2.4, v_bottom=1.18, seed=12, aspect=H/W,
)
```
> **CV 自动轮廓提取**：在构建前可用 `pt.extract_silhouette_from_frame(frame_bgr, cam_loc, cam_tgt, lens, depth)` 直接从原视频关键帧提取天空-山体边界并回投成 3D `profile_xz`！

### 3. 真弯曲双色调锥形可变形 VFX 飘带/光束（`previs_vfx.py`）
```python
import previs_vfx as pv

# width_profile 可选: "beam_cone" | "beam_wide" (宽体爆裂锥) | "silk_ribbon" | "wisp_tail" | "pillar_wipe"
beam = pv.create_vfx_ribbon_rig("青绫_追空光束", num_bones=10, width_profile="beam_wide")
act = []
for f in range(1, N + 1):
    if 25 <= f <= 41:
        beam.key_screen_curve(cam_loc, cam_tgt, lens, uvd_pts=[(u0,v0,d0), ...], frame=f, width_scale=1.2)
        act.append(f)
    else:
        beam.park(f, slot=0)
beam.finalize_visibility(act)
```
- 所有蒙皮顶点组与 `ARMATURE` 修改器已原生支持 `export_scene_json.py` 与 `reconstruct.py` 100% 完整导出与重建！

### 4. V12.0 纯 `bmesh` 多部件载具 / 家具 / 手持道具 / 树木库（`previs_props.py`，0 显存占用 + `<0.1mm` `scene.json` 重建兼容）
- **色卡自动合规**：全部手持道具（`Slot 0` 锁死明黄 `PROP_FRONT_YELLOW`）；载具/家具/树木子网格自动剥离 `PROP_` 前缀并用自然低中饱和色（绝不撞五色角色或误触红线 #5）。
```python
import previs_props as pp

# 武器 / 卷轴
sword_r = pp.add_sword_prop("手持长剑_右", handle_len=0.17, blade_len=0.72)
scroll = pp.add_scroll_sheath_prop("手持法宝卷轴", length=0.40, radius=0.025, with_guard=True)
pp.place_prop_in_grasp(arm, "R", sword_r, axial_shift=0.04, frame=f)
tip_pos = pp.get_prop_tip_world(scroll)  # 直接给 wisp_tail 丝带起点绑定！

# V12 身前明黄手持道具（Slot 0 = PROP_FRONT_YELLOW，严禁单根裸圆柱/裸方块！）
cup = pp.add_handheld_cup_prop("手持茶碗", style="tea_bowl")          # tea_bowl | mug | glass | coffee_to_go
phone = pp.add_smartphone_prop("手持手机", location=(0, 0, 0.85))      # 明黄边框 + 凹陷深色屏 + 镜头凸台
sandal = pp.add_handheld_footwear_prop("手持凉鞋", style="sandal")     # sandal | shoe | folded_cloth
bag = pp.add_handheld_bag_prop("手持托特包", style="tote")             # tote | briefcase | backpack

# V12 载具 / 家具 / 分层低模植被（全部脚/轮贴地 Z=0.001..0.002m，0 陷地！）
moto = pp.add_motorcycle_prop("PROP_摩托车", location=(0, 2.3, 0), yaw=0.0)  # 窄腰 +/-0.095m 易跨骑+双人座垫+圆环轮胎
car = pp.add_car_prop("轿车", style="sedan", location=(-2.5, 4.0, 0))        # sedan | suv（含深色平直车窗与后视镜）
chair = pp.add_chair_prop("餐椅", style="dining", location=(1.5, 0.9, 0))    # dining | office | stool | armchair
table = pp.add_table_prop("长桌", style="rect", size_xyz=(1.4, 0.8, 0.75))   # rect | round | desk | tea_table
tree = pp.add_layered_tree_prop("阔叶树", style="broadleaf", height=4.5)     # broadleaf | pine | palm | coastal_bush
```

### 4b. V12.5 一键彩色自动布景 + 发型头饰库 + 按需 AI 稀有道具
```python
import previs_autoset as pa          # 读 v125_prepass 的 scene_v12/scene_bundle_v12.json
summary = pa.build_auto_set(bundle_path, shot_key="S01", zone_offset=(0, 0, 0))
# 地面 地面_*（原片色板拼块）、MoGe 墙面（勒脚/窗带分层）、坡道、30×20 低模地形、远山/树丛（有墙或城市检测才建远景楼群）、
# YOLO-World 自动摆场（previs_props 车/树/桌椅 + 本模块新增 add_sofa_prop / add_bed_prop / add_street_lamp_prop /
# add_pillar_prop / add_door_prop / add_window_prop / add_bench_prop / add_bicycle_prop / add_potted_plant_prop / add_bus_prop，
# 全部多部件 bmesh、自然低饱和色、Z>=0）、太阳灯方位与 ≤15% 色温（view_transform 仍为 Standard，色卡不变）
arm = bk.create_blockman("角色B", body_rgba=bk.PALETTE["ROLE_BLUE"], silhouette="volumetric_v12", hand_style="ball",
                         use_arm_ik=True, hair_style="ponytail")   # none | short | bob | ponytail | bun | hat | helmet
prop = pp.import_ai_prop(glb_path, name="雕塑", height_m=1.2, location=(2, 4, 0))  # 仅限库里没有的稀有核心道具（800–1500 面、强制色卡；handheld=True 时强制明黄）
```
- 发型/头饰挂在 `头` 骨骼上，沿用角色身体色，白色眼片永远露在外面（已过 `audit_blend_redlines --strict`）。
- AI 道具先在 GPU 上 `bash cloud_scripts/install_ai3d_on_gpu.sh`，再 `python scripts/ai_prop_gen_v12.py --video src.mp4 --frame N --bbox x0,y0,x1,y1 --out prop.glb`；**人偶 / 墙体 / 常规桌椅严禁用 AI 生成**。

### 5. 高动态全身体态与屏占比反推控制（`previs_motion.py`）
```python
import previs_motion as pm

H = pm.CinemaHeroController(arm)
# 精确控制人物在屏幕中的 (u, v) 与占屏高度比例 h_frac（传入 body_euler，倒立/空翻/横飞也严丝合缝居中！）：
root_loc = pm.hero_root_for_screen_box(
    cam_loc, cam_tgt, lens=35.0, u_center=0.48, v_center=0.42, h_frac=0.38,
    aspect=H/W, body_euler=(pitch, roll, yaw),
)
# 腿部大活动度（零穿模实测安全区间）：
#   thigh_x in [-1.72..+0.90], calf_x in [0.0..+2.05]
#   抬膝外旋剪影防透视吞膝：左腿 thigh_y = -0.18..-0.35，右腿 thigh_y = +0.18..+0.35
#   连续 360° 空中转体/滚翻：使用解卷绕连续欧拉角（如 yaw: 42°->175°->368°，绝不跨 ±180° 反向跳变！）

# 三遍烘焙（自动处理前臂扭转奇异点淡出 + 手腕欧拉平滑 + 零脱节零抽搐）：
H.bake_shot(frame_specs, prop_callback, twist_passes=3, wrist_passes=2)
pm.finalize_shot_interpolation(cut_end_frames=[122, 140, 272], swap_frames=[158, 248])
```

### 6. 导出后成品视频自动化核实（`qa_compare_motion.py`）
```powershell
& "C:\Users\111\.gemini\antigravity\scratch\flow-mv-studio\.venv\Scripts\python.exe" `
  "C:\Users\111\.gemini\config\skills\blender-white-model-delivery\scripts\qa_compare_motion.py" `
  --comparison "<delivery_dir>\comparison.mp4" --out-dir "<work_dir>\post_export_verify" --cuts "123,141"
```
输出 `QA_COMPARE_OK` 后，必须用 `read_file` 逐张查看 `final_verify_1..4.jpg` 确认每镜每拍完全过关才允许停手交付。

---

## 8. 高密动作抽帧与真实垂肘表演铁律（V2.3 室内/多人/近身冲突强制规范）

**严禁仅凭每镜 2 张稀疏抽帧就脑补整镜动作！** 凡涉及多角色拉扯、推搡、扇脸、挥拳、捂嘴、锁喉或快切戏：
1. **动工前必须抽取高密参考网格**：普通镜头每 `3–5` 帧抽 1 张，快速动作段（扇脸/挥拳/扑倒/转体）每 **`2` 帧**抽 1 张并用 `read_file` 逐格写清动作表（如连续 3 次扇脸各自精准帧号、哪只手锁喉哪只手挥打、受害者是否双手护头/紧抓手腕、角色究竟朝向还是背身面向镜头），严禁漏拍。
2. **禁止"僵尸平直杆手臂"与"企鹅外八手臂"**：
   - 抓下巴/托脸、捂嘴、指自己额头、举手劝阻、双臂护头或胸前抓腕时，**手肘极向必须放低至肋/腰高度（`z = 0.72–0.85`）且适当外展（`sx * 1.18–1.48`）**，让前臂自然斜向上托举，严禁把肘部架在肩高（`z = 1.25+`）做成僵硬水平杆。
   - 沙发/椅子起身时双手必须下压撑向膝盖/沙发座垫，严禁双臂悬空平举。
   - 被锁喉/被捏脸角色的双手应自然收拢于胸前/腕下抓握（`elbow_down_front`），严禁两侧外张成 A-Pose。
3. **前景扇脸/挥拳轨迹与防万向锁**：
   - 扇脸/挥掌需沿镜头前景弧线划过目标脸颊前 `6–12cm`，顶点设 `2` 帧平滑平台并配手臂正下方世界极向（`z ≈ 0.30–0.45`），与受害者精确受击帧的剧烈甩头（`head rot_y ±55–62°` + `roll ±10°`）同步，且结束后迅速收臂不遮挡受击后表情。
   - 每个镜头烘焙完手臂 IK 后统一调用 `previs_motion.unwrap_arm_eulers()`（同时解缠 `±2π` 与对跖等价欧拉分支 `(x+π, π-y, z+π)` 并平滑起止边界），彻底杜绝转体与限位边缘的单帧抽搐。
4. **交付前必须做 36 帧高密动作对比（含快动作每 2–4 帧逐帧核对）**：确认每次挥手/扇脸/抱头/拉肩/背身都与原片一拍不差，再进行全帧渲染与 V1.1 封包。
5. **无遮挡 4 视角三维体态质检 & 静主体/动路人分离铁律（V5.1）**：
   - **卧姿/坐姿/遮挡景必检 `--orbit-3d`**：前景有床沿、矮桌、窗帘、吧台遮挡腰腿时，绝不能只看主摄像机画面就放行！必须在渲染前运行 `fast_preview.py --orbit-3d --orbit-frame F` 导出正/侧/顶/斜后 45° 四视角无遮挡全身图并用 `read_file` 人工审视，确保侧卧骨盆与双腿水平贴实床面（`global_roll ≈ 91°`、双膝自然微曲平放、评估网格顶点零穿床垫/枕头），彻底杜绝“画面外下半身扭曲恐怖穿模”。
   - **动静分离先看 `cv_extract_truth.py` 三区光流**：开拍前先核对 `bg_flow_med_px`（背景静物光流）与 `crowd_flow_p75_px`（非主角路人光流）——若背景固定结构静止而仅后景人群流动，必须锁死静态机位并让主角按原片原地站立微动（直至真实迈步帧），严禁把背景路人运动误判为“机位跟拍 + 主角走路”。

---

## 9. 室内/地下三层影视布景与反“跑步机”运镜根因铁律（V2.6 升级，配套 `previs_arch.py`）

凡制作地下隧道、走廊追逐、房间对峙等**室内封闭场景**，必须从底层根因同时兑现以下架构要求（绝不只做“平墙空壳 + 等速跟拍”）：
1. **立体渲染强制分制**：严禁沿用外景 `paint.sl`！室内必须 `setup_workbench_scene(..., style="indoor_clean")`（已锁定 `Default` 立体影棚光 + 高光 + `1.0` Cavity + 轮廓线），`audit_blend_redlines.py` 会直接拦截发平的室内工程。
2. **强制三层影视空间密度（根治“场景完全不够”）**：调用 `previs_arch.ArchBatchBuilder` V2.6 同时做齐三层结构，严禁光秃平墙与空书架——
   - **L1 宏观表面浮雕**：`rock_wall()`（碎面岩壁，背板外退 `≥0.45m`）、`brick_relief_strip()`（错缝凸砖）、`arch_rib()`（带法兰底座切线拱肋）、`barrel_vault()`（斜接筒形拱顶）、墙板分缝与护墙板/吊顶横梁；
   - **L2 机电管线与照明系统**：`pipe_run()`（带管卡管道）、`catenary_cable()`（悬链垂缆）、`wall_sconce()`（工业笼罩壁灯）、`ceiling_lamp()`、双管配电箱 `add_fuse_box_assembly()`、百叶门 `add_louver_door()`；
   - **L3 高密度道具陈设与视觉地标**：`packed_bookshelf()`（40+ 本差异书卷/档案盒）、`sandbag_barricade()`（交错枕状沙袋墙）、`supply_crate()`（加强筋木箱）、`oil_drum()`（滚箍油桶）、`add_rotary_phone_desk()`（桌椅台灯纸堆 + 亮黄旋转电话/打字机）、`add_wall_phone()`。
   - 审计硬门槛（`audit_blend_redlines.py` V2.6）：静态环境总面数 `≥ 260`、室内材质分层 `≥ 3` 色；**机位跨度 `> 15m` 的跨区走廊/地下追逐非地面面数必须 `≥ 1200`**。
3. **根治“跑步机假象”与“暗景前后景颠倒”——自动 LAB-CLAHE 逐 2 帧微节拍拆解 + 机位速度解耦**：
   - `prep_shot.py` V2.7 对暗景视频（`mean_luma < 65`）自动输出 **Gamma `0.36` + LAB-CLAHE (`clipLimit=2.5`)** 提亮图 `ref_grid_12f_bright.png`，且支持 `--dense-range "1:72:2"` 一键导出逐 2 帧高密提亮条带；**动工前先锁定绝对景深遮挡顺序**（严禁把靠后墙书架/家具误摆到镜头与角色之间造成“穿过书架”错觉，`audit_blend_redlines.py` V2.7 已新增 `[红线3-静物完全遮挡主体]` 硬拦截！），再逐拍列出退远、急停制动、侧向拐入凹室/门洞、受困停顿、反冲迎镜、低姿俯身钻廊等全部运动相；
   - **刻意解耦摄像机速度与角色速度**：退远时滞后机位让人物真实缩小，受困时偏置机位让角色被前景拱柱框在屏侧、另一侧占满粗糙岩壁/地标，迎镜反冲时稳住机位让屏高从 `44%` 暴涨至 `88%`，低矮通道真实压低 `pitch=+34°..38°` 与 `hip_dz=-0.22..-0.28m`。
4. **2D 平面包络先验防相邻房间穿廊遮镜**：多房连廊与 L/T 型转角动工前先写明所有房间、后门厅与垂直通道互不相交的 `[x_min, x_max] × [y_min, y_max]` 二维坐标范围；`audit_blend_redlines.py` V2.6 已全帧射线检测镜头前 `14cm` 穿墙遮挡（`[红线3-镜头穿墙遮挡]`），`qa_compare_motion.py` V2.6 已检测分镜最小方差并修复首镜 `0s–5s` 均匀抽帧覆盖。
5. **离场双帧驻停 + 倒地后置贴地 + 转体防弦线穿胸与双频抽搐**：
   - 离场角色统一用 `previs_arch.park_character_fast()`（2 帧驻停 + 场区相隔 `≥ 40m`）；倒地/跪地/撑地先解算 IK 与五指手势再调 `previs_arch.clamp_character_after_ik(arm, frame, ground_z=0.025)`；
   - 大转角（`>45°`）奔跑手腕横向留足 `±0.34–0.36m` 抵消多遍世界平滑弦线内缩；姿态切换窗 `≥ 8–10` 帧且步频控制在 `0.36–0.40 rad/帧`（幅度 `±0.11–0.12m`），每镜收尾必调 `previs_motion.unwrap_arm_eulers()`；
   - 反向镜头牢记左右屏口诀（朝 `-Y` 时 `-X` 在屏右、`+X` 在屏左）；写实室内近身搏斗或深低姿钻廊需大肩胸余量时优先 `proportion="agile"`（15mm 肩胸安全隙）。
6. **多人复杂公共背景三景深精装 + 三泳道零穿模铁律（V5.2）**：
   - **三景深建筑与陈设**：面对酒店门廊、宴会厅、商业街等复杂多层次背景，严禁用简陋灰盒子走廊或纯黑背景敷衍！必须利用 `previs_arch.ArchBatchBuilder`（`rusticated_pier` / `iron_railing` / `potted_palm_bush`）与分层灯光做齐**前景框景（块石墙/门框/紧凑四层盆栽，忌长条斜棍）+ 中景地标（亮色门厅柱/礼仪配角/列柱与铁艺护栏）+ 远景暖光景深（后景暖光窗格/远拱廊/吊灯）**，满足 `>=4` 人场景非地面面数 `>=420` 且材质分层 `>=4` 色。
   - **多人群防撞 + 全员零免检 BVH**：凡 `>=3` 名穿行路人统一调用 `previs_motion.compute_collision_free_crowd_paths()`（并行泳道连续进出、禁止起止点静态停泊扎堆、多轮两两斥力与柱/栏避障）；**任何类型镜头出终渲前均须通过全帧 `step=1` 全角色（含所有背景路人）× 全静物 `BVHTree = 0` 硬门禁，严禁免检放行！**

```python
import previs_arch as pa

B = pa.ArchBatchBuilder("场景道具")
# L1: 碎面岩壁（背板外退 >=0.45m）+ 错缝砖墙 + 切线拱肋 + 筒形拱顶
B.rock_wall("Z1", "墙体", bk.PALETTE["ENV_BUILDING"], "Y", 8.22, 2.2, 7.6, 0.0, 2.15, normal_sign=1.0, amp=0.18, ns=14, nz=6)
B.brick_relief_strip("Z3", "木器", bk.PALETTE["FG_BROWN"], "Y", cx - 1.29, -11.4, 3.6, 0.08, 1.68, protrude_sign=1.0)
B.barrel_vault("Z3", "墙体", bk.PALETTE["ENV_BUILDING"], (cx, -4.0), length=17.0, axis="Y", arch_r=1.42, wall_h=1.64)
for ry in (-11.3, -8.8, -6.3, -3.8, -1.3, 1.2, 3.5):
    B.arch_rib("Z3", "结构", bk.PALETTE["ENV_TRIM"], (cx, ry), axis="Y", width=2.44, wall_h=1.64, arch_r=1.22)
# L2: 带卡管道 + 悬链电缆 + 笼罩壁灯 + 配电箱
B.pipe_run("Z3", "Y", cx - 0.55, 2.64, -11.6, 3.8, r=0.030)
B.catenary_cable("Z1", (5.58, 3.0, 2.18), (8.02, 4.4, 2.22), sag=0.22)
B.wall_sconce("Z3", (cx - 1.20, -4.2, 1.88), (1, 0, 0))
B.add_fuse_box_assembly("Z3", x=cx + 0.52, wall_y_face=7.62)
# L3: 满载 40+ 书卷书架 + 沙袋掩体 + 木箱油桶 + 亮黄交互道具
B.packed_bookshelf("Z2", (bx - 3.95, 4.55, 0.0), yaw_deg=0.0, width=3.10, depth=0.52, height=2.82, n_shelves=4)
B.sandbag_barricade("Z2", (tx - 1.48, 1.85, 0.0), yaw_deg=86.0, cols=4, rows=12, layers=2)
B.supply_crate("Z3", (cx + 0.96, -5.05, 0.25), (0.44, 0.56, 0.50), yaw_deg=5)
B.oil_drum("Z3", (cx + 0.98, -2.55, 0.0), r=0.22, h=0.78)
B.add_wall_phone("Z3", x=cx + 1.42, wall_y_face=7.60, prop_name="Z3_黄壁挂电话_phone")
B.finalize()

pa.park_character_fast(beast_arm, 1, 144, (40.0, 6.8, 0.0), yaw_deg=0.0)
pa.clamp_character_after_ik(fallen_arm, frame=386, ground_z=0.025)
```
