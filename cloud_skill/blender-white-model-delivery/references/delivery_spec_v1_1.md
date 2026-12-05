# 白模交付包内部格式、视频参数与打包要求（V1.1 + 试稿/量产补充要求完整汇编）

本参考手册完整固化了《白模交付包内部格式与打包要求（传阅版 V1.1｜2026-11-09）》全部 7 页细则及《交付要求（视频与音频参数标准）》补充口径。

---

## 一、包命名与单镜头单 ZIP 铁律

1. **一个镜头一个永久基础包名 `{id}`**：
   - 正则：`^[a-z0-9]+(?:_[a-z0-9]+)*-[0-9]+$`
   - 格式：`英文片名标识_小写下划线连接` + `-` + `镜头序号`，例如 `the_greatest_showman-1`、`foundation-48`。
   - **严禁出现**：中文、空格、大写字母、`final`、`最终交付`、额外描述后缀，严禁多镜头共用同一包名（若用户给出一段包含多切镜的试稿片段作为单任务交付，则整体赋予一个符合正则的基础包名如 `trial_clip-1`，包内通过时间轴切镜标记管理各分镜；正式分镜批次须按单镜头拆包）。
2. **外部压缩包命名**：
   - **正常交付**：`{id}.zip`（如 `the_greatest_showman-1.zip`）
   - **返修交付**：`{id}-repair.zip`（**仅外部 `.zip` 与 `.zip.sha256` 加 `-repair`**；ZIP 内部的 `.blend` 文件名和 `meta.json` 的 `id` 永久保持原 `{id}`，绝不加 `-repair`！）
3. **压缩格式**：
   - 真实标准 ZIP（`Deflate` 或 `Store`，推荐 Python `zipfile.ZIP_DEFLATED`），无密码、不加密、不分卷。
   - **严禁使用**：RAR/7Z 改后缀伪装成 ZIP；严禁使用 Windows PowerShell 5.1 的 `Compress-Archive`（会产生反斜杠路径兼容问题）。

---

## 二、ZIP 内部目录与六个必需文件（零外层目录）

打开 `{id}.zip` 后，**根目录必须直接看到以下五个目录**，**严禁在外面多套一层 `{id}/` 目录**：

```text
{id}.zip
├── comparison/
│   └── comparison.mp4                 # [必需1] 原片(上)与白模(下)同步对比视频
├── target/
│   └── original.mp4                   # [必需2] 本镜头实际采用的原片
├── white_model/
│   └── blendervid.mp4                 # [必需3] 本镜头 Blender 白模渲染成片
├── model_3d/
│   ├── {id}.blend                     # [必需4] 正式主工程（返修也不加 -repair）
│   └── reconstruction/
│       ├── scene.json                 # [必需5] 可解析的真实 3D 场景重建数据
│       ├── reconstruct.py             # [自定义schema配套] 一键重建入口脚本
│       └── README.md                  # [自定义schema配套] UTF-8 重建说明
└── meta/
    ├── meta.json                      # [必需6] 包身份与时序/版本元数据
    └── README.md                      # [推荐配套] 简明工程说明与控件列表
```

- 以上 6 个核心文件的路径、文件名和大小写必须 100% 一致，全部使用正斜杠 `/`。
- 严禁包含嵌套压缩包（`.zip/.rar/.7z`）、系统垃圾（`__MACOSX/`、`.DS_Store`、`Thumbs.db`、`desktop.ini`）、Blender 备份文件（`.blend1`、`.blend2`）或未引用的无关缓存。

---

## 三、视频与音频参数硬性标准（结合补充图片要求与《异变狙击》样例）

1. **完整性与画幅标准**：
   - 所有 `.mp4` 均采用 `H.264 (avc1)`、`yuv420p`、`bt709`，必须能**从第一帧到最后一帧完整无错解码播放**（包含视频流和音频流）。
   - **导出分辨率不低于 `1080p` 量级**（如横屏 `1920×1080`、竖屏 `1080×1920`；即使原视频为 `1280×720`，主工程 `.blend` 与白模渲染成片 `white_model/blendervid.mp4` 仍须按原比例提升至 `1920×1080`，并在 `meta/README.md` 明确记录并告知原片低于 1080p！禁止拉伸变形）。
2. **三条视频的严格对应关系**：
   - **`target/original.mp4`**：原视频片段（设宽高为 `W × H`，帧率为 `FPS`，解码总帧数为 `N`）。
   - **`white_model/blendervid.mp4`**：输出分辨率 `>= 1080p` 且宽高比、帧率（`FPS`）、总帧数（`N`）与原视频 **100% 一致**，同一时刻的动作、机位、切镜帧严格对齐，零错帧、零缺尾、零重复帧。
   - **`comparison/comparison.mp4`**：
     - **默认交付排版（`canvas_1080p` 标准画布）**：装入 **`1920×1080`**（竖屏为 `1080×1920`）标准画布内，**上方为原片 `original.mp4`、下方为白模 `blendervid.mp4`，严格保持原始宽高比居中排版（零拉伸、零畸变）**；亦支持 `--comparison-mode canvas_1080p_hstack`（左右装入 `1920×1080`）或历史 `--comparison-mode vstack_2h`（`W × 2H`）。
3. **音频比特率一致性铁律**：
   - **三条视频的音频流与音频比特率必须保持一致**。
   - 标准做法：直接从 `target/original.mp4` 无损流拷贝（`-c:a copy`）同一条原音频流封装进 `white_model/blendervid.mp4` 和 `comparison/comparison.mp4`（严禁让 Blender 直出 2kbps 静音废音轨导致三条视频音频码率不一致）。若原片无音轨，则三条视频统一无音轨（`-an`）。
4. **对比视频三端逐字节一致铁律**：
   - ZIP 内的 `comparison/comparison.mp4`、包外独立交付的 `comparison.mp4`、以及提交审核表的对比视频，**必须逐字节完全相同（SHA-256 一致）**。
   - 必须从打好包的最终 ZIP 中直接提取 `comparison/comparison.mp4` 到包外，**严禁重新导出第二遍**。

---

## 四、`meta/meta.json` 字段与一致性规范

- UTF-8 编码、标准 JSON 对象，禁止注释、尾随逗号、`NaN`/`Infinity`、空对象 `{}`。
- **严禁出现制作者本机绝对路径**（如 `C:\...`、`/Users/...`、`/home/...`），所有包内路径统一用正斜杠 `/`。
- 标准字段结构：
  ```json
  {
    "id": "the_greatest_showman-1",
    "paths_base": ".",
    "source": "target/original.mp4",
    "white_model": "white_model/blendervid.mp4",
    "comparison": "comparison/comparison.mp4",
    "model_3d": "model_3d/the_greatest_showman-1.blend",
    "scene_json_path": "model_3d/reconstruction/scene.json",
    "blender_version": "5.3.0",
    "frame_start": 1,
    "frame_end": 145,
    "frames": 145,
    "fps": 30,
    "fps_base": 1.0,
    "duration": 4.8333333333,
    "duration_source": "video_stream",
    "verification_status": {
      "structure_check": "PASS",
      "video_decode_check": "PASS",
      "reconstruction_check": "PASS",
      "visual_review": "待人工终审",
      "client_acceptance": "未验证"
    }
  }
  ```
- **诚信记录要求**：技术结构检查、重建复验、视觉审核、客户验收必须分开记录；未实际执行的环节填 `"未验证"` 或 `"待人工终审"`，严禁未验证全填 `"PASS"`。

---

## 五、`model_3d/{id}.blend` 与 `scene.json` 重建交接规范

1. **主工程 `.blend`**：
   - 真实 Blender 工程文件（支持未压缩 / gzip / zstd），包含本镜头全部可编辑主体、道具、骨架绑定、关键帧动画、约束、活动相机与时间轴切镜标记、正确帧段与分辨率。
   - 严禁仅交视频或放置不驱动模型的空骨架；严禁出现 `DEMO` 等样片水印；严禁依赖本机未打包的私人外部路径。
2. **`model_3d/reconstruction/scene.json` 与实测重建报告**：
   - 必须是**真实的完整场景数据**（包含场景基准、非空集合与对象层级、网格几何与材质颜色、46 骨骼实心人偶静止姿态、姿态骨骼基础值与实时 IK 约束、全部动作关键帧曲线及 `CONSTANT`/`LINEAR`/`BEZIER` 插值句柄、相机内参与切换帧及渲染设置），严禁只写几个文件名当空壳占位。
   - 同目录附带可独立运行的 `reconstruct.py`（严禁 `except: pass` 静默吞错）与 UTF-8 `README.md`；重建输出写入独立新目录，绝不覆盖正式主工程 `model_3d/{id}.blend`。
   - **实证重建报告铁律**：`meta/meta.json` 填写 `"reconstruction_check": "PASS"` 时，包内**必须**同时交付 `meta/reconstruction_report.json`（含主工程/输入 JSON/重建工程 SHA-256、Blender 版本、全骨骼与网格实测最大误差 `< 2.0 mm` 及未覆盖项说明）。

---

## 六、对外交付三件套与 SHA-256 校验文件

每个镜头最终对外交付同目录下的 **三个文件**：

| 场景 | 文件 1 | 文件 2 | 文件 3 |
| :--- | :--- | :--- | :--- |
| **正常交付** | `comparison.mp4` | `{id}.zip` | `{id}.zip.sha256` |
| **返修交付** | `comparison.mp4` | `{id}-repair.zip` | `{id}-repair.zip.sha256` |

- **`.sha256` 格式铁律**：UTF-8/ASCII 单行文本，末尾带换行符 `\n`，**64 位小写十六进制哈希与正式 ZIP 文件名之间必须严格是两个空格**：
  ```text
  e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  the_greatest_showman-1.zip
  ```
- 若按批次组织目录（参考 PDF 第 6 页）：
  - `data/{id}/v1/` 放正常包三件套；`repair/{id}/` 放返修包三件套；
  - 批次根目录需要时生成 `manifest_v1.csv` 与 `movie_titles_v1.csv`（不放进单镜头目录内）。
