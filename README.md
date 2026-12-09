# SprocketFixer

胶片翻拍后恢复白色齿孔的 Windows / macOS 桌面工具。

## 功能

- 打开去色罩后的胶片翻拍图（JPG/JPEG、PNG、TIFF、BMP）。
- 先定位照片主体，再在胶片边缘区域寻找齿孔；支持横幅与竖幅翻拍方向。
- 使用统一尺寸的圆角矩形模板识别齿孔，并以两排位置对应、统一尺寸和固定周期作为几何约束。
- 根据两排齿孔共同拟合排列周期，补全少量漏检位置；约束不成立时拒绝自动填白，避免误伤照片或片基。
- 检测框用于识别轮廓，填白范围只比检测模板略宽 4%，清除反差边缘同时尽量减少侵入周围片基。
- 在预览中检查检测框；可手动添加或删除齿孔。
- 将掩膜覆盖的像素直接写为纯白色（BGR/RGB 均为 255），不做灰色羽化混合。
- 保存为 JPG、PNG 或 TIFF。若希望无损保存，优先选择 PNG 或 TIFF。

## 使用

1. Windows 启动 `SprocketFixer.exe`；macOS 解压对应架构的 ZIP 后，将 `SprocketFixer.app` 拖入“应用程序”文件夹。
2. 点击“打开图片”，选择已经去色罩的翻拍照片。
3. 检查自动检测框。必要时调整检测核大小、阈值，或切换到“加孔 / 删孔”手动修正。
4. 勾选“预览白孔”检查填充效果。
5. 点击“保存结果”。

## 重要说明

当黑色齿孔与黑色片基在像素亮度、颜色和纹理上完全一致时，单张图像本身不包含足够信息让算法仅凭图像内容区分二者。本程序会利用圆角矩形形态、两排对应关系、统一尺寸和固定周期进行自动检测；竖幅照片会先旋转到统一坐标系处理，再映射回原图。如果自动检测不到或检测不完整，请使用手动加孔/删孔修正。不同相机、胶片规格、裁切范围和翻拍角度仍需要真实样片验证。

程序只把掩膜覆盖的区域改成纯白，其他像素保持原样。JPEG 本身是有损格式，建议重要成片选择 PNG 或 TIFF。

## 从源码构建

需要 Windows、Python 3.11 和可用的 Tkinter：

```bat
build.bat
```

生成文件位于 `dist\\SprocketFixer.exe`。

## GitHub Actions

推送到 `main` 后会自动构建以下版本：

- Windows x64：`SprocketFixer-Windows-x64`
- macOS Apple Silicon（M 系列）：`SprocketFixer-macOS-arm64`
- macOS Intel：`SprocketFixer-macOS-x86_64`

在仓库的 Actions 页面打开最新一次成功运行，在 Artifacts 区域下载对应 ZIP。macOS 版本目前未进行 Apple Developer ID 签名和公证；首次打开时，如果 Gatekeeper 拦截，请在 Finder 中右键应用选择“打开”，并在系统提示中再次确认。


## 构建状态

每次更新 `main` 分支都会触发 Windows x64、macOS arm64 和 macOS x86_64 自动构建。
