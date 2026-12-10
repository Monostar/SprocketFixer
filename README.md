# SprocketFixer

<p align="center">
  <img src="assets/SprocketFixer-Icon.jpg" width="180" alt="SprocketFixer classic film logo">
</p>

胶片翻拍后恢复白色齿孔的 Windows / macOS 桌面工具。

## 功能

- 打开去色罩后的胶片翻拍图（JPG/JPEG、PNG、TIFF、BMP）。
- 识别横幅 / 竖幅扫描方向；竖幅照片先旋转到统一坐标系检测，再映射回原图。
- 以扫描图长边比例计算标准齿孔宽高和圆角，作为识别模板的尺寸先验，帮助排除不符合规格的候选。
- 在原图两侧的实际齿孔区域定位候选中心；上下两排独立检测、配对，并用排列周期校验误检。
- **只在原图中实际识别到并通过校验的位置生成填充区域；不按等间距网格补造漏检齿孔。**
- 允许轻微位置偏差；最终填充框使用标准比例尺寸，并以真实检测中心为基准。
- 在预览中检查检测框；可手动添加或删除齿孔。
- 掩膜覆盖的像素直接写为纯白色（RGB 均为 255），掩膜外像素保持不变。
- 只允许保存 PNG / TIFF，避免 JPEG 有损压缩破坏纯白像素；批处理统一输出 PNG。
- 新增照片无损压缩：支持 JPG/JPEG 与 PNG 批量处理，不缩放尺寸、不降低画质；JPEG 保留原始压缩图像数据及 EXIF/ICC 信息，仅清理安全移除的注释/Photoshop 元数据；PNG 使用最高级别无损重压缩，并逐像素核验。

## 使用

1. Windows 启动 `SprocketFixer.exe`；macOS 解压对应架构的 ZIP 后，将 `SprocketFixer.app` 拖入“应用程序”文件夹。
2. 点击“打开图片”，选择已经去色罩的翻拍照片。
3. 检查自动检测框。必要时切换到“加孔 / 删孔”手动修正。
4. 勾选“预览白孔”检查填充效果。
5. 点击“保存结果”，选择 PNG 或 TIFF。

### 无损压缩照片

1. 点击顶部“无损压缩”。
2. 多选 JPG/JPEG 或 PNG 照片。
3. 选择单独的输出文件夹，原文件不会被覆盖。
4. 程序显示压缩前后总大小、节省空间和失败文件。

JPEG 的图像压缩数据保持原样，因此不会重新编码画面；如果照片本身没有可安全清理的元数据，文件大小可能不会变化。PNG 会重新压缩文件，但会逐像素比较（包括透明通道），只有完全一致才保留结果。

## 重要说明

尺寸比例是识别先验，不是凭空生成齿孔位置的依据。程序必须先在原图中找到齿孔候选，再用尺寸、两排对应关系和周期规律进行校验；未识别到的位置不会自动补造。若自动检测不到或检测不完整，请使用手动加孔/删孔修正。

程序只把掩膜覆盖的区域改成纯白，其他像素保持原样。为保证保存后的纯白像素，软件不提供 JPEG 输出，只支持 PNG 和 TIFF。

## 从源码构建

需要 Python 3.11 和可用的 Tkinter：

```bash
python scripts/generate_icon.py  # builds the Windows .ico and macOS .icns from the approved artwork
pyinstaller --noconfirm --clean --onefile --windowed --name SprocketFixer --icon assets/SprocketFixer.ico --collect-all cv2 --collect-all PIL --hidden-import=tkinter --hidden-import=tkinter.ttk --hidden-import=tkinter.filedialog --hidden-import=tkinter.messagebox main.py
```

## GitHub Actions

推送到 `main` 后会先运行算法回归测试；测试通过后才构建：

- Windows x64：`SprocketFixer-Windows-x64`
- macOS Apple Silicon（M 系列）：`SprocketFixer-macOS-arm64`
- macOS Intel：`SprocketFixer-macOS-x86_64`

打开仓库 Actions 页面，在最新一次成功运行的 Artifacts 区域下载对应版本。macOS 版本目前未进行 Apple Developer ID 签名和公证；首次打开时，如果 Gatekeeper 拦截，请在 Finder 中右键应用选择“打开”，并在系统提示中再次确认。
