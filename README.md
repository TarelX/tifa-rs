# Ti_FA

**Forced alignment for song lyrics — drop in audio, get frame-accurate lyric timestamps.**
**歌曲歌词强制对齐工具:拖入音频,输出逐行/逐字时间轴。**

基于 [TIFA](https://github.com/zhouyangvlm/tifa) 对齐模型的 Rust 移植版,自带图形界面,**无需 Python 环境,解压即用**。

[⬇️ 下载 Windows / macOS 版(Releases)](../../releases) · CN 中文说明往下拉

---

## ✨ Features 特性

- 🖱️ **双击即用** — 图形界面,拖拽音频进窗口就开始;不是命令行黑客工具
- ⚡ **快** — 比 Python 原版启动快 5-6 倍;模型常驻内存,连续处理第二首起只需 2-3 秒
- 🀄 **中英混唱** — 中文、英文、混唱自动处理;多音字/多发音自动选择正确读音
- 📝 **三种输出** — 标准 LRC(逐行)、JSON(逐字/逐词精确时间,做歌词 MV 用)、TextGrid(Praat 语音分析)
- 📦 **批量处理** — 整个文件夹递归扫描,带进度、耗时统计和停止按钮
- 🪟🍎 **跨平台** — Windows 10/11 + macOS(Apple Silicon)

## 📥 Download 下载

去 [**Releases**](../../releases) 页面:

| 平台 | 文件 | 要求 |
|---|---|---|
| Windows | `Ti_FA-win.zip` | Win10/11,有 GPU 自动加速 |
| macOS | `Ti_FA-mac.zip` | Apple 芯片 (M1+), macOS 12+ |

**首次打开**:Windows 双击 `Ti_FA.exe`;macOS **右键** `Ti_FA.app` → 打开(未签名应用只需这一次)。

## 🚀 Usage 用法

1. 把音频文件**拖进窗口**(或选择文件夹批量处理)
2. 歌词二选一:直接**粘贴**到文本框 / 音频旁放同名 `歌名.txt`
3. 点**开始对齐** — 右侧实时显示 LRC 结果,一键复制

```
输入: 歌.mp3 + 粘贴的歌词
输出: 歌.lrc   [00:34.00]你突如其来的简讯
      歌.json  逐字时间戳 {"text":"你","start":34.00,"end":34.32}
```

支持格式:**wav / flac / mp3 / aac / ogg**(opus 请先转 wav)

## 🛠 For developers 开发者

```bash
cargo build --release
# CLI: tifa <音频文件或目录> -m model -o <输出目录> -l zh -L en --formats lrc,json
```

- 对齐核心与 Python 版 batch=1 **逐帧一致**(golden 测试矩阵含 OOV/跳过状态/标点/多发音边缘用例)
- G2P 管线完整移植:cpp-pinyin 消歧、cmudict、LSTM beam search
- 推理引擎 ONNX Runtime(load-dynamic);Windows DirectML 加速,macOS CPU
- macOS 构建:GitHub Actions 自动编译 + 真机冒烟测试,见 `.github/workflows/macos.yml`

模型文件较大不进仓库,随 Release 分发;CI 从 `model-v1` release 资产拉取。

## 📝 中文详细说明

**歌词格式**:按行分行写,LRC 分行完全跟随输入文本的换行;标点自动忽略。

**批量模式**:选一个文件夹,工具自动配对每个音频旁边的同名 `.txt` 歌词;缺歌词的会跳过并在日志提示。

**一致度分数**:日志里"完成 xx(一致度 0.976)"是模型对对齐置信的自评,低于 0.9 时建议检查歌词文本是否有错字漏字。

**常见问题**:
- 日文/粤语内容暂不支持(歌词混入会跳过该样本)
- macOS 版当前为 CPU 推理,M 系列芯片速度足够日常使用
- 输出里个别音素没分到时长时会被省略——通常是歌词和音频对不上的信号,检查歌词文本

## License

基于 TIFA 模型的推理部署工具,模型本身遵循其原始许可。
