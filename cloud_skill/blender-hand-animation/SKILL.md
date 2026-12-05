---
name: blender-hand-animation
description: >-
  Procedural 3D five-finger hand rigging, biomechanical finger curl/splay/thumb-opposition posing,
  prop grasping (yellow cups, phones, handles), and surface-tangent zero-clipping contact choreography
  in Blender 4.x/5.x Python (bpy). Trigger whenever animating character hands, fingers, gestures,
  or hand-object/hand-person interactions in Blender or white-model Previs production.
---

# Blender 手部绑定、球手/五指持物接触与零穿模动画规范 (`blender-hand-animation` V11.0)

> [!IMPORTANT]
> **V11.0 生产默认规范：平滑哑光球手 (`hand_style="ball"`) 优先！**
> - 日常全部视频白模生产默认使用 `bk.create_blockman(..., silhouette="volumetric_v6", with_hands=True, hand_style="ball", use_arm_ik=True)`（26 骨骼胶囊人偶 + 平滑球形手 `手掌.L/R` + 完整腕球衔接，零指节穿插、BVH 与重建提速 5×）。
> - **球手持物/接触防穿模核心法则**：球手表面相对腕关节中心向外多延伸约 `hand_radius_w + 0.056m`，所有持茶碗/水杯/手机/道具动作必须由**单条 C² 连续道具轨迹曲线 `prop_pos_curve[1..N]`** 叠加球手半径偏置反推腕部 IK 目标（严禁 `if f < F_GRASP ... else ...` 切换坐标导致道具瞬移跳变，且严禁对持物臂盲跑 `auto_resolve_arm_clips()`！）。
> - **仅当客户明确要求五指细部动作时**，才切换 `hand_style="five_finger"`（46 骨骼）并按下方五指生物力学规范执行。

本 Skill 融合开源 Blender 5.x 角色绑定/动画工程规范与三维手部抓握生物力学（平滑球手持物零跳变 + 可选五指渐进屈曲比、小指收敛螺旋、拇指 CMC 对掌、柱状握杯 vs 托夹拿手机、球面切向防穿模），专用于生成自然、有表现力且**零穿模、零脱节、零跳变**的手部与道具交互动画。

---

## 一、46 骨骼实心平光人偶五指手部解剖结构与局部轴向准则（V5.0）

在 `blender_kit.create_blockman(..., with_hands=True, use_arm_ik=True)` 中，全身共 **46 骨骼**（含独立脚部 `脚.L/R`+`踝球`、多段脊柱 `髋→腰→躯干→颈→头` 与实时 Blender `IK` 控制器 `CTRL_手_IK/CTRL_肘_Pole/CTRL_脚_IK/CTRL_膝_Pole`），每只手由 **1 颗防脱节腕球 + 1 块手掌骨骼 + 2 节拇指 + 4×2 节四指（共 11 根手部控制骨骼/侧）** 组成：

1. **骨骼层级（严禁修改骨骼 `head/tail` 偏移导致手腕分离！）**：
   - `前臂.L/R` → `手掌.L/R`（腕部内置 `腕球.L/R` 球形衔接块，任何转腕角度零裂缝）
   - `手掌.L/R` → `拇指1.L/R` → `拇指2.L/R`（位于手掌前侧 `-Y = -0.046m` 的对掌鞍状关节位）
   - `手掌.L/R` → `食指1/2.L/R`、`中指1/2.L/R`、`无名指1/2.L/R`、`小指1/2.L/R`
2. **Blender 向下竖直骨骼局部坐标轴铁律（`roll = 0`）**：
   - 静止姿态下，手臂与手指自然下垂（`head` 在上、`tail` 在下）：
     - **`+Y_bone`** = 世界 `(0, 0, -1)`（沿手指指向指尖方向）
     - **`+X_bone`** = 世界 `(+1, 0, 0)`（左掌 `.L` 背侧为 `+X`、掌心朝向 `-X`；右掌 `.R` 掌心朝向 `+X`、背侧为 `-X`）
     - **`+Z_bone`** = 世界 `(0, +1, 0)`
   - **屈曲（Curl）符号**：
     - 左手 `.L`：`rot_z > 0` 向掌心（`-X`）弯曲握拢；
     - 右手 `.R`：`rot_z < 0` 向掌心（`+X`）弯曲握拢；
   - **外展分指（Splay）符号**：
     - `rot_x < 0` 向身体前方（`-Y` 食指侧）张开，`rot_x > 0` 向身体后方（`+Y` 小指侧）张开。
3. **手腕生理弯折锥（`50° / 0.88 rad` 硬限位）**：
   - 真实人类手腕相对前臂轴线的屈伸/尺桡偏极限约 `50°`；`blender_kit.solve_arm_ik()` 已内置 `max_wrist_rad = 0.88` 圆锥限位，防止手掌反向折断 `180°` 穿入自身前臂。

---

## 二、三维手部生物力学四大黄金法则（告别“僵硬机器手”）

1. **法则 1：小指领跑渐进屈曲比（Progressive Finger Curl Cascade）**
   - 严禁四根手指旋转完全相同的角度！人类握拳或抓物时，**小指与无名指弯曲最深，中指次之，食指最舒展**（推荐比例：`食指 : 中指 : 无名指 : 小指 = 0.85 : 0.95 : 1.05 : 1.15`），远端指节（`*2`）屈曲略大于近端指节（`*1`，比例约 `1.0 : 1.08`）。
2. **法则 2：拇指 CMC 对掌（Thumb Opposition 决定真实感 50%）**
   - 严禁让大拇指僵直贴在手掌侧面！抓握水杯、手机、手腕或捏脸时，`拇指1` 必须同时具备**前移外展（`rx ~ -0.55..-0.85`）+ 旋内对掌（`ry ~ 0.10..0.28`）+ 适度屈曲（`cz ~ 0.25..0.65`）**，与食指/中指形成对向夹持力。
3. **法则 3：道具分型持握（黄色水杯 vs 黄色手机）**
   - **身前交互道具必须使用明黄色 `PALETTE["PROP_FRONT_YELLOW"]`！**
   - **柱状环握（水杯/瓶子/握把 → `preset="hold_cup"`）**：四指呈半圆弧环绕杯身（`curl ~ 0.58..0.72`），拇指对掌从另一侧环抱杯壁，杯体中心位于掌心内法线前方 `radius + 0.014m` 处，零穿透杯壁。
   - **托夹持握（手机/卡片/书本 → `preset="hold_phone"`）**：食指、中指与无名指微弯托在手机背面（`curl ~ 0.32..0.46`），小指在底部微勾托底（`curl ~ 0.68`），拇指外展搭在手机侧边或屏幕上方（`rx = -0.68, cz = 0.34`）。
4. **法则 4：球面/柱面切平面贴合防穿模（Surface-Tangent Contact）**
   - 当手部接触他人脸颊（`cheek_squeeze`）、脖颈（`throat_grip`）、肩膀（`shoulder_push`）、小臂（`wrist_grab`）或捂住自己嘴巴（`cover_mouth`）时，**严禁把腕部目标直接设在球体表面并让手指径向往里抠**（会导致指尖扎入头部/眼睛面片）！
   - 必须调用 `blender_kit.tangent_hand_on_sphere(center, safe_radius, out_dir, up_hint)`：
     - 将手掌置于目标外包球（头部推荐 `safe_radius = 0.162–0.175m`，躯干/胸口推荐 `0.190–0.205m`，前臂推荐 `0.105–0.120m`）的**切平面**上；
     - `palm_inward = -normal`（掌心朝向目标表面），`palm_distal` 严格投影到切平面内，手指选用微弧贴合预设（`0.24–0.42 rad`），使整只手掌与五指贴着表面轮廓包覆而**绝不刺破网格**。

---

## 三、`blender_kit.py` 手部与防穿模标准调用速查

```python
import blender_kit as bk

# 1. 创建带 46 骨骼实心平光五指手部与实时 IK 控制器的角色（胸贴与眼睛强制纯白 ROLE_MARKER_WHITE）
hero = bk.create_blockman("男主_红", body_rgba=bk.PALETTE["ROLE_RED"], with_hands=True, use_arm_ik=True)

# 2. 创建身前黄色交互道具（水杯 / 手机 —— 严格遵循审核红线 #5 黄色规范！）
cup = bk.add_yellow_cup("水杯", location=(0.0, -0.42, 0.78))
phone = bk.add_yellow_phone("手机", location=(0.18, -0.40, 0.76))

# 3. 角色局部解剖极向（侧身站立绝不发生左右臂交叉穿胸！）
pole_r = bk.anatomical_arm_pole(hero, "R", extra_out=0.18, extra_fwd=0.08, z=1.04)

# 4. 方式 A：使用 16 种内置生物力学手势预设
# 可选 preset:
#   "relaxed" | "open_spread" | "open_flat" | "wave" | "point" | "fist" | "clap" | "cover_mouth" | "chin_rest"
#   "cheek_squeeze" | "throat_grip" | "wrist_grab" | "shoulder_push" | "hold_cup" | "hold_phone" | "pinch"
prev_r = bk.solve_arm_ik(hero, "R", wrist_target, pole_r, palm_distal, palm_inward, prev_eulers=prev_r, frame=f)
bk.set_hand_pose(hero, "R", preset="hold_cup", frame=f)

# 5. 方式 B：连续参数化控制抓握开合过程（从张手 curl=0.15 平滑过渡到握紧 curl=0.85）
bk.set_hand_curl_splay(hero, "R", curl=0.65, splay=0.10, thumb_oppose=0.75, frame=f)

# 6. 方式 C：手部接触人脸/脖颈/手臂的切平面零穿模求解
w_pos, p_distal, p_inward = bk.tangent_hand_on_sphere(target_head_center, 0.165, (-0.78, -0.58, -0.15))
prev_l = bk.solve_arm_ik(hero, "L", w_pos, bk.anatomical_arm_pole(hero, "L", 0.18), p_distal, p_inward, prev_eulers=prev_l, frame=f)
bk.set_hand_pose(hero, "L", preset="cheek_squeeze", frame=f)
```

---

## 四、手部动画动作节拍（预备 → 接触 → 持握微动 → 释放）

1. **抓握预备（Anticipation，接触前 3–5 帧）**：手掌伸向目标途中先切为 `open_spread`（五指微张对准目标尺寸），不要握着死拳直接撞向道具或人物。
2. **接触闭合（Contact，接触后 2–3 帧）**：手腕到达切平面位置后，2–3 帧内过渡到 `hold_cup` / `hold_phone` / `throat_grip` / `cheek_squeeze`，呈现真实抓紧反馈。
3. **持握跟随（Hold & Follow）**：若道具随手移动（端起水杯喝水、举起手机看屏幕），使用 `bk.pose_prop_in_hand(arm_obj, side, prop_obj, mode="cup"|"phone", frame=f)` 逐帧同步道具世界位姿并打关键帧，确保导出 `scene.json` 时道具轨迹 100% 独立完整保留。

---

## 五、近身打耳光 / 锁喉 / 捏颊 / 捂嘴贴脸接触铁律（V2.5）

1. **站距决定能不能打到脸**：近身格斗/扇耳光/锁喉时，施动者与目标胸距必须控制在 **`0.54–0.68m`** 内（肩到目标脸颊 `≤ 0.54m`），严禁人物相距 `> 0.85m` 导致 `clamp_arm_world` 把手截停在半空隔空挥手。
2. **锚定真实头球中心 `frac = 0.526`**：所有打脸、捏颊、捂嘴、锁喉的 `tangent_hand_on_sphere(center, safe_radius, out_dir)` 必须以头球中心 `bone_world_point(target, "头", 0.526)` 为球心（绝不取 `0.18–0.26` 颈根，防止手腕下坠扎入对方胸腔）。
3. **平掌扇脸 vs 曲指抓握的精确零穿模半径（`proportion="agile"`，头球半径 `0.132 * scale`）**：
   - **扇耳光（`open_flat` 并指平掌，掌心直对目标面向镜头的脸颊）**：`safe_radius = 0.185–0.196m`，`out_dir` 垂直于目标面向镜头的侧脸，配合低前肘极向（`elbow_down_front`）使前臂斜向上自然贴入，在击打帧（如 `F388–389`、`F448–450`）实现距脸颊 `~1.8cm` 清晰平掌贴脸且全帧 `0` 穿模，并同步在击打后 `2–5` 帧内驱动目标头部剧烈甩偏（`头` 骨骼 `rot_y` 甩头 + 俯仰低头）。
   - **捏颊 / 锁喉（`cheek_squeeze` / `throat_grip` 弯曲五指）**：因曲指向 `-n` 内弯约 `4cm` 且受 `33°` 腕锥约束，须取 `safe_radius = 0.270–0.295m` 且 `out_dir.z ≥ -0.18`，既紧贴下颌/喉侧又彻底杜绝指尖穿头、穿颈或穿胸。
   - **捂嘴（`cover_mouth`）**：取 `safe_radius = 0.182–0.192m`，低肘极向 `elbow_tucked`（严禁抬肘成鸡翅）。
4. **避免双臂自穿与 `min_frac` 反推**：
   - 受害者双手抓腕/护胸时，两手腕间距须 `≥ 22cm` 且置于胸前 `y_local ≤ -0.22`，避免左右掌指互穿或贴入自身胸腔。
   - 伸手拉拽他人肩/臂时，目标点与施动者肩关节距离必须落在 **`0.32–0.50m`** 区间；若距离 `< 0.27m` 会触发 `min_frac` 强行外推，导致手腕和前臂反向穿入施动者自己的头部或胸口。
   - 近身缠斗多角色场景优先选用 `proportion="agile"`（肩-胸间隙 `15mm`，远优于 `standard` 的 `4mm`），使用 V5.0 柱面匹配 C 型半环握预设（`throat_grip` / `cheek_squeeze` / `wrist_grab` / `shoulder_push` 曲度 `0.66–0.94 rad` 杜绝平板僵硬手），`solve_arm_ik(..., min_dist_ratio=0.292)` 保留近身大屈肘空间，全镜写完后统一调用 **`bk.finalize_and_solve_scene(arms, cut_frames=CUTS, contacts_spec=contacts_json, tier="G4")`**（自动锁定 Pre-Solve 插值 → 0 穿模 → `>=0.35cm` 安全垫表面贴合 → 联合窗口防抽搐 → `skip_ik_hands=True` RDP 保护近身手轨），彻底杜绝 5–30cm 悬空假碰与抽搐！

---

## 六、持杯方向与饮用倾倒世界空间铁律（V5.1）

1. **先锁定原片杯柄朝向（绝对不允许左右镜像装反）**：桌面放杯及持杯前必须放大核对原片杯柄位于杯体左侧（`-X`）还是右侧（`+X`），并确保持杯手握在杯柄侧（`dot(world_handle_dir, to_hand) > 0.5`）。
2. **严禁手写 `Euler((tilt_x, tilt_y, yaw), "XYZ")` 写饮用倾倒**：Blender `"XYZ"` 欧拉旋转按 `R_z @ R_y @ R_x` 依次右乘，一旦杯子因为对齐杯柄而带有 `rot_z = π`，直接给 `tilt_x` 赋正值会因 `R_z(π)` 将局部前倾翻转 `180°`，变成**杯底朝向嘴部、杯口向外泼水**的致命穿帮。
3. **统一调用世界空间解算器 `previs_props.orient_cup_for_drink()`**：先用 `yaw` 使杯柄对准 `hand_pos`，再用世界轴 `up × to_mouth` 构造倾斜四元数并左乘 `R_tilt @ R_yaw`，且强制用 `to_euler("XYZ", prev_euler)` 保持欧拉角连续分支（杜绝 `±180°` 跨分支导致的杯子单帧闪跳），数学保证每帧同时满足 `dot(cup_up, to_mouth) > 0`（杯口迎向嘴唇）与 `dot(cup_handle, to_hand) > 0.5`（杯柄贴合手掌）；配合 `audit_blend_redlines.py` V5.1/V5.2 Guard G & G2 逐帧硬检查，杜绝一切反向饮水与闪跳穿帮。
4. **复用客户自带模板骨架缺手必补铁律**：凡复用外部/甲方提供的预标注底模骨架（如仅保留截断方柱前臂 `DABI_L/R` 而缺少手部几何体），**严禁直接输出无手“断腕平口前臂”**！必须按客户要求在左右前臂末端直接蒙皮合并平直着色的低模圆球手（或五指手），权重 `1.0` 绑定至前臂变形骨并随原生 FK/IK 控制器零脱节联动，同时以圆球手球心作为持杯/贴合基准点重新跑通全帧 `BVHTree = 0`。
5. **抱胸/交叉臂防自身穿模铁律（V5.3）**：交叉抱胸时手腕目标距肩关节须 `≤ 0.82 * (L1 + L2)`（严禁超臂长拉伸导致肘部被拉入胸腔），肘极向外展（`|X| ≥ 0.80m`），左右前臂在胸前 `Y ≤ -0.32m` 且在 `Z`（`≥ 18cm`）与 `Y`（`≥ 8cm`）双轴错层；无论单网格还是分体网格，必须同时通过外部与单网格部件自穿双 `BVHTree = 0`（`audit_blend_redlines.py` Guard H）！
