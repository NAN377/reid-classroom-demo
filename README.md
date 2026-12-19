# 寻迹｜开放场景下的行人重识别演示系统

[GitHub 公开仓库](https://github.com/NAN377/reid-classroom-demo)

本项目从课程提供的 lifelong-reid-clip 出发，演示如何将一张单人图片与图库逐张比较。系统返回按外观相似度排列的候选图片，支持并排查看、Top 5 / 10、热力图、方法对照及 CSV 下载。仅供使用已获授权图片的课堂实践。系统不验证身份，也没有训练未知人员拒绝阈值。

## 先运行

下载并解压完整目录，在新版 Edge 或 Chrome 中打开 index.html。离线模式无需 Python、网络或显卡。选择左侧示例，点击第一张候选查看原图对照。试着切换方法，观察对应图片的排名变化。在“实验分析”页可以查看固定样例的各项指标。

- 从 GitHub 获取的版本使用本地生成的合成人物，可直接体验颜色检索。浏览器可能提示可选的 samples.js 未加载，不影响合成示例。
- 课程本地包另带 samples.js。它包含 6 张查询、74 张图库图像及预计算特征。在离线版选择这些查询即可比较全部方法。Q01 的融合第一名是 G021，Q02 的对应图 G023 排第 20。
- “导入图库”会临时替换候选集。上传一张查询图片即可检索，无需指定身份。单次可导入 1 至 100 张 JPG、PNG 或 WebP，每张不超过 8 MB。建议使用完整、居中的单人裁剪图。点击“恢复示例”撤销替换。上传不会写入文件，刷新即清除。
- 离线版对新上传的图片使用分区颜色。要用深度模型处理新图，请使用下方服务版。仅当查询与图库都具备深度特征时，服务版才能选择深度或融合方法。无课程样例时可先导入自有图库再上传查询。

## 本地推理服务

在项目目录下打开终端。实测环境为 Windows、Python 3.9.25、PyTorch 2.7.1+cu118、torchvision 0.22.1+cu118、NVIDIA RTX 4060 Laptop。新环境建议 Python 3.10 或 3.11。代码可选 CPU 或 CUDA，自动选择设备。

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe server.py
~~~

Windows 可双击 start.cmd。启动器依次尝试项目 .venv、本机已配置的 conda 环境和默认 Python，失败时打开离线版。首次运行如未缓存权重，torchvision 会从 download.pytorch.org 获取 resnet50-0676ba61.pth。也可提前将[官方权重](https://download.pytorch.org/models/resnet50-0676ba61.pth)放入 torch.hub.get_dir() 的 checkpoints 子目录。模型加载后浏览器自动打开，只监听 127.0.0.1。终端按 Ctrl+C 停止。指定端口可运行 python server.py --port 8765 --no-browser，再访问 http://127.0.0.1:8765/ 。

## 课程样例的生成

原工程的 figures 下有 81 张细节图。以下命令要求具备原始课程目录和深度推理环境，重新生成会覆盖本地 samples.js 及 results.json。

~~~powershell
.\.venv\Scripts\python.exe build_gallery.py ..\lifelong-reid-clip\figures
~~~

仅提取 1080×290 细节图左上方 128×256 的 Input 区域，排除编号 -1。按文件名的数字编号分组，存在不同相机时取第一张作为查询，余下作为图库。该划分只适用于本次样例，每个查询刚好有一张跨相机对应图。文件编号仅作配对依据，未经独立身份核验。请勿把来源不明的脚本作为样例包。

## 算法与复核

- engine.py 改编自原工程 lreid/models/backbones.py 的 ResNet50ReID，保留最后阶段步长 1，改用可用的 ImageNet V1 权重。输入按宽 128、高 256 处理，全局池化并归一化为 2048 维。通道向量的 L2 长度生成 8×16 响应图，暖色代表图内较强的响应。
- core.js 按高度划分 6 段，RGB 每通道量化为 6 档，按水平位置加权降低背景影响，对直方图开方并归一化。颜色模式的热图是局部边缘强度，仅辅助观察。融合分数取两种余弦相似度的均值。排序不使用编号或文件名。
- metrics/ 来自原工程 lreid/metrics，保留原评估实现。build_gallery.py 调用 evaluate_rank 独立核对深度结果。每个查询只有一个对应项，因此样例 AP 等于该项的名次倒数。实验页始终使用固定样例，用户上传的数据无标签，不纳入评估。
- 未加载 CLIP 或 A-LoRA 训练检查点。课程小样本无法代表完整基准数据集、持续学习能力或真实场景表现。

| 本地课程样例 | Rank-1 | Rank-5 | mAP |
| --- | ---: | ---: | ---: |
| 等权融合 | 16.67% | 33.33% | 25.40% |
| ResNet-50 | 0.00% | 33.33% | 16.21% |
| 分区颜色 | 16.67% | 33.33% | 26.49% |

## 代码结构与验收

| 路径 | 作用 |
| --- | --- |
| index.html、style.css、app.js | 页面布局、交互、热图、导出与指标对照 |
| core.js、offline.js | 描述子、排序、评价和合成人物 |
| server.py、engine.py | 本地接口与特征提取 |
| build_gallery.py、metrics/ | 课程样本构建及评估 |
| start.cmd、requirements.txt | Windows 启动与依赖 |
| test.cjs | 使用 Node.js 执行 node test.cjs，验证余弦、排名与指标 |

验收时分别测试打开网页、切换 Top 5、选择候选、导出 CSV、上传损坏图片、导入两张图库图像后恢复。服务版可把同一张图片用作新查询和候选，余弦分数应接近 1。照片和样本特征、报告与模型权重不提交到 Git。任何人都可通过仓库链接查看代码和下载合成示例。

