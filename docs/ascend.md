# 昇腾 A5 推理和预训练

从 tinybrain 源码目录运行。先加载服务器上的 CANN 环境，使用已安装配套 PyTorch 和 torch_npu 的 Python 3.11+ 环境。推理读取发布包里的 safetensors 和分词器，读取预切词的 token 分片只需要基础依赖。要从 Parquet 生成分片，再安装与环境中 NumPy 兼容的 PyArrow。[TorchNPU 版本对应表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)

```bash
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.device_count())'
python -m pip install -e '.[artifact]'
```

## 单卡推理

按 README 的下载方法取得 Small Chat RC1 的完整目录，保留清单列出的全部文件。以下命令在当前可见的第 0 张 NPU 上加载发布权重，用 KV cache 逐词续写。交互式对话可用第二条命令。

```bash
tinybrain generate tinybrain-small --device npu:0 --prompt '床前明月光，' --temperature 0 --max-new 8
tinybrain chat tinybrain-small --device npu:0
```

NPU 路径使用 eager PyTorch 和 FP32 参数。单卡推理没有跨 rank 通信。

## 训练并重新加载存档

已有切词数据时，可直接将 `--data` 指向含 `meta.json` 和 `train-*.bin` 的目录。以下命令从头训练 small 两步，验证前向、反向、优化器更新和存档读取。训练质量需要在正式语料和训练步数下评估。

```bash
tinybrain pretrain --device npu:0 --preset small --data data/tokens/nano \
  --seq-len 32 --batch-size 1 --steps 2 --eval-batches 2 --out out/a5-single
tinybrain generate out/a5-single/ckpt.pt --device npu:0 \
  --prompt '床前明月光，' --temperature 0 --max-new 8
```

## 双卡 ZeRO-1 与 TileXR

同一台服务器上，每个 torchrun 进程按 `LOCAL_RANK` 使用一张卡。省略 `--tilexr` 时设备集合通信使用 HCCL。启用 TileXR 时，使用与本机 SoC 匹配的 collectives 安装和同一份源码里的 Python 适配器。本项目对照的 TileXR 版本为 [79a29a4](https://github.com/LingquLab/TileXR/tree/79a29a4c5a31a6e92b0bce37b56401bc86564eda)。

```bash
# 在 TileXR 源码目录内构建
git submodule update --init --recursive
source scripts/common_env.sh
cmake -S . -B build-a5 -DTILEXR_BUILD_COLLECTIVES=ON \
  -DTILEXR_COLLECTIVES_SOC_TYPE=Ascend950 -DCMAKE_INSTALL_PREFIX="$PWD/install-a5"
cmake --build build-a5 -j8 && cmake --install build-a5
export TILEXR_INSTALL_PREFIX="$PWD/install-a5"
export PYTHONPATH="$PWD/integrations/vllm_ascend:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$TILEXR_INSTALL_PREFIX/lib64:$TILEXR_INSTALL_PREFIX/lib:${LD_LIBRARY_PATH:-}"
# 单节点示例。为并行作业分配不同的基础端口并预留 communicator 偏移端口。
export TILEXR_COMM_ID=127.0.0.1:29688
```

回到 tinybrain 源码目录，确认本次使用的两张物理卡空闲，并确保两个进程看到相同顺序的设备。先检查两个 rank 的归约和广播结果，再训练模型。

```bash
torchrun --standalone --nproc-per-node 2 tests/zero_collectives.py --device npu --tilexr
torchrun --standalone --nproc-per-node 2 -m training.train_pretrain \
  --device npu --tilexr --preset small --data data/tokens/nano \
  --seq-len 32 --batch-size 1 --steps 2 --eval-batches 2 --out out/a5-tilexr
```

| 数据 | 启用 `--tilexr` 后的操作 |
| --- | --- |
| 初始参数和 buffer、更新后的参数桶 | TileXR Broadcast，从初始化 rank 或参数所有者广播 |
| 损失、梯度使用标记、梯度平方和、MoE 负载 | TileXR AllReduce SUM |
| 梯度桶 | HCCL Reduce 到参数所有者，由所有者除以 rank 数 |
| 验证指标、优化器存档和启动元数据 | Gloo；验证指标保留 FP64，优化器状态在 CPU 上汇总 |

该适配器按单节点 2–8 个 rank 建组，8 是当前 native Broadcast 的 rank 上限。已有通信提交失败时会抛出错误。比较单卡和双卡存档时，固定种子、数据和每步总片段数，例如单卡用 `--grad-accum 2`，双卡用 `--grad-accum 1`。

## A5 实机验证

2026-12-03 在单机 Ascend950DT 的物理卡 0、1 上验证了 tinybrain `b248fbe` 和 TileXR `79a29a4`。环境为 CANN 9.2.0、driver 26.2.0.b020、firmware 9.2.0.101.200、PyTorch 2.7.1+cpu 和 torch_npu 2.7.1.post8。PyTorch 的 CPU wheel 加载 torch_npu 后将模型和输入放在 NPU 上。

官方 Small Chat RC1 的 FP32 权重通过发布清单的 SHA-256 校验。在 CPU 和 A5 上用提示词“床前明月光，”各生成 8 个 token，贪心输出 ID 均为 `[22, 22, 24734, 25641, 24074, 24101, 23753, 22]`，续写为“夜凉风起，”（省略换行）。NPU 上另用固定种子采样两次，两次结果一致。

训练使用完整 small 配置（167,401,120 个参数）和仓库分词器。训练集、验证集分别来自基线的中文、英文 README。三次运行使用相同种子、序列长 32 和每步 64 个 token，各完成两次 Adam/Muon 更新。数据准备方法见 [PR #1 的复现命令](https://github.com/LingquLab/tinybrain/pull/1)。

| 配置 | 最终训练损失 | 最终验证损失 | 与双卡 TileXR 存档相比，127 个模型张量的最大绝对差 |
| --- | ---: | ---: | ---: |
| 单卡，梯度累积 2 次 | 10.3948 | 10.3913 | 5.13 × 10⁻⁶ |
| 双卡 HCCL，每个 rank 一个片段 | 10.3948 | 10.3913 | 9.54 × 10⁻⁷ |
| 双卡 TileXR，每个 rank 一个片段 | 10.3948 | 10.3913 | 0 |

在同一配置的计数运行中，每个 rank 完成 6 次 TileXR AllReduce、141 次 TileXR Broadcast 和 12 次 HCCL Reduce。单卡重新加载双卡存档后生成了 8 个 token；恢复优化器后完成第 3 步，验证损失为 10.3911。此次验证覆盖短序列、dense small 和单节点双卡；长训收敛、MoE 和跨机运行尚待验证。

### 双卡训练的通信耗时

在上述两张 A5 上，固定 small 模型、种子、数据和每步 64 个 token，分别跑 36 步 HCCL 和 `--tilexr`。两侧使用 `--seq-len 32 --batch-size 1 --grad-accum 1 --steps 36 --warmup-steps 0 --lr-mult 0.01 --log-every 6 --eval-every 36 --eval-batches 2 --save-every 36`，HCCL 设备端口范围相同。丢弃前 6 步，在两个 rank 的 NPU 上同步后开始计时，第 36 步更新与广播完成后再同步，取两张卡中较长的墙钟时间。稳态窗口只含训练，最终验证和存档计入整次作业时间。

不加载探针，按 HCCL、TileXR、TileXR、HCCL 顺序独立启动。HCCL 两次为 **99.35、97.85 ms/步**，TileXR 混合方案为 **114.73、101.64 ms/步**。包含启动、验证、存档和退出的作业时间分别为 HCCL **43.88、40.77 s**，TileXR **42.21、41.18 s**。完整作业耗时范围重叠。两组最终训练 loss 均为 10.3759，验证 loss 均为 10.3648。

首步差异主要来自 HCCL 首次使用的时机。默认路径在模型初始化时就调用 HCCL Broadcast。启用 TileXR 后，首个 HCCL 设备操作推迟到了第 1 步的梯度 Reduce。无探针时，HCCL 首步为 0.88–0.92 s，混合方案为 2.78–2.82 s。另各跑一次，在模型初始化后、训练计时前增加一次单元素 HCCL Broadcast 并同步。这个操作分别耗时 1.8 ms 和 1.94 s，随后两组首步分别为 0.655 s 和 0.638 s。预热把一次性开销移到了计时窗外。

为了区分 Broadcast 和 AllReduce 的影响，又在同一个训练进程内切换四种组合，梯度桶始终用 HCCL Reduce。两次各训 256 步，每 16 步切换一次，前 4 步预热、后 12 步计时。第二次颠倒切换顺序。每个窗口取较慢 rank 的平均步时，再取每种组合 8 个窗口的中位数。评估和写盘均在测量窗口外。

| 参数 Broadcast | 统计 AllReduce | 训练耗时（ms/步） | 双卡合计吞吐（token/s） |
| --- | --- | ---: | ---: |
| HCCL | HCCL | 99.20 | 645.2 |
| HCCL | TileXR | 98.46 | 650.0 |
| TileXR | HCCL | 101.08 | 633.2 |
| TileXR | TileXR | 101.46 | 630.8 |

按两次运行分别计算，只切换 Broadcast 均使整步变慢（+1.44 / +3.39 ms）。只切换 AllReduce 的变化为 −1.18 / −0.24 ms。双卡短序列训练的主要差异来自参数广播。两次交叉运行的最终验证 loss 均为 8.7522。

另用两组 36 步作业采集算子。HCCL 在 worker 中预加载 `codex/hccl-preload-timing` 的 `libtilexr_hccl_probe.so`（`5dc6c10`），创建 detector 并校时。TileXR 使用同一分支的 `TileXRRecordTimestamp`，在运行时传给原生 Broadcast 和 AllReduce 的 stream 上记录调用起止。模型集合通信库仍是 `79a29a4`。按操作累加单步内的设备区间，再取 30 步中位数，表中依次列 rank 0 / rank 1，单位为 ms。

| 每步操作 | 调用数 | 逻辑张量大小合计 | HCCL | TileXR 混合方案 |
| --- | ---: | ---: | ---: | ---: |
| 广播更新后的参数桶 | 6 | 638.58 MiB | 13.53 / 16.31 | 15.97 / 18.92 |
| 汇总 loss、梯度使用标记、梯度平方和 | 3 | 504 B | 0.65 / 1.02 | 0.055 / 2.27 |
| 把梯度归约到参数所有者 | 6 | 638.58 MiB | 6.98 / 7.16 | 7.11 / 7.38（HCCL） |

两张卡的参数广播区间每步增加 **2.44 / 2.61 ms**。最大的参数桶为 210,628,608 B，单次广播中位数由 **3.98 / 4.15 ms** 增至 **5.29 / 5.29 ms**，对应逻辑带宽由 **52.9 / 50.8 GB/s** 降至 **39.8 / 39.8 GB/s**。该版 TileXR 双卡广播按 rank 数启动两个 AIV block，大桶分块时每个 rank 只有一个 block 搬数据。本次未改变 block 配置，无法单独量化它对带宽的影响。[广播启动配置](https://github.com/LingquLab/TileXR/blob/79a29a4c/src/collectives/host/collective_utils.cpp#L237-L244) · [双卡拷贝实现](https://github.com/LingquLab/TileXR/blob/79a29a4c/src/collectives/kernels/kernels/lcal_broadcast_write.cce#L94-L150)

设备起止标记包含等对端的时间。例如 TileXR 归约 loss 时，rank 1 比 rank 0 早到约 1.44 ms，两端结束标记只差约 6 µs（30 步中位数）。各 rank 的区间不能相加当作整步耗时。HCCL 探针在两个 rank 的初始化广播中各漏采 1 次，36 个训练步中的 HCCL 和 TileXR 调用均已核对。
