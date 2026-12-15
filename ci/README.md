# CI / 构建说明

## macOS 构建 (.github/workflows/macos.yml)

- 触发:push 到 master/main 或手动 workflow_dispatch
- 环境:macos-14 (Apple Silicon, arm64)
- 流程:cargo build -> pip 拉取 onnxruntime==1.32.0 提取 libonnxruntime.dylib
  (与 Windows 发行版同源) -> 下载 release 资产 model-v1/model.zip ->
  真实 CLI 冒烟测试(tests/fixture/zh02) -> 组装 Ti_FA.app -> ditto 打包 zip ->
  Actions Artifacts 产出 Ti_FA-mac.zip
- model.zip 内容应为 model/ 目录(含 5 个 onnx + config + vocabulary + dictionaries + assets),
  模型不进 git;更新模型时重新上传同名资产即可
- 产物未签名:用户首次打开需右键 -> 打开

## Windows 构建

本地 cargo build --release + 仓库外 package.py 组装 dist(tifa-rs 仓库外)。
