# A3 Engram 主机卸载与融合算子迁移｜代码串讲

这次串讲沿着一层 Engram 的执行顺序展开：启动时选后端，初始化时建池并确定分片，加载时写入权重，前向时按 ID 读取并反量化。前四步以当前分支 `a3-offload-engram` 的 `1b5b0d8cda` 为准，对应 [PR #36](https://github.com/randgun/sglang/pull/36/files)。最后单独看 [PR #38](https://github.com/randgun/sglang/pull/38/files) 的 `4d02b7a74e`，它在后续基线上改了融合算子的调用位置。

## 一、文件结构

```text
python/sglang/
├── srt/
│   ├── arg_groups/deepseek_v4_hook.py          启动校验，放开 NPU 多节点的 per_node 配置
│   ├── environ.py                             声明跨实例池的规模、rank 偏移和 owner 列表
│   ├── model_loader/weight_utils.py           补读 ModelSlim 的逐层量化描述
│   ├── layers/engram.py                       选择后端，转交权重装载完成通知和前向查表
│   └── hardware_backend/npu/
│       ├── utils.py                           识别支持映射读取的 Ascend 910C
│       └── modules/engram_offload.py           建池、划分行、安装 loader、写入池、分派 gather
└── kernels/ops/embeddings/
    └── engram_mapped_gather.py                 A3 Triton 启动函数与设备内核，#36 新增、#38 删除

test/registered/unit/
├── layers/quantization/test_modelslim_mapping.py  验证从外部描述文件读取量化配置
└── npu/test_engram_offload_backend.py             验证分片、加载、后端路由和 gather
```

## 二、启动和构层：哪些模型、哪些设备进入 offload

先看 [deepseek_v4_hook.py](python/sglang/srt/arg_groups/deepseek_v4_hook.py) 的 `_resolve_engram_config()`。原来配置了 `replication=per_node` 且 TP 跨节点就会报错。#36 给这项限制加了 `not is_npu()` 条件。NPU 可以从分布式 rank 推导节点内的池成员，具体推导留给后端建池时做。

再看 [weight_utils.py](python/sglang/srt/model_loader/weight_utils.py) 的 `get_quant_config()`。有些 ModelSlim checkpoint 的 `config.json` 只有 `quant_method`，具体到每一层的存储描述在 `quant_model_description.json`。#36 增加了对这种情况的判断，让加载流程继续读取外部描述文件。后面构造 Engram 层时才能按 checkpoint 的实际格式处理 INT8 权重。

真正选择后端的位置是 [engram.py](python/sglang/srt/layers/engram.py) 的 `EngramEmbedding.__init__()`。这里同时检查 CPU placement、NPU 设备和芯片能力。#36 把已有的 A5 支持扩展到 A3：[utils.py](python/sglang/srt/hardware_backend/npu/utils.py) 新增 `is_ascend_910c()`，通过 SoC 名称前缀 `Ascend910_93` 识别芯片。对通过格式校验的 INT8 权重，这一版只在 A3 开放主机卸载。命中条件后，`_init_offload_backend()` 将 `storage` 一并传给 `NpuEngramOffloadBackend`，随后调用 `install_params()`。

## 三、初始化：确定谁存表、每层放在哪里

接下来主要看 [engram_offload.py](python/sglang/srt/hardware_backend/npu/modules/engram_offload.py)。这里有两种生命周期：`EngramOffloadManager` 在进程内复用，管理同一套池和各层的分片布局；每一层有自己的 `NpuEngramOffloadBackend`，保存本层的权重格式、地址和加载状态。

1. **确定池成员。** 首层创建 backend 时，`get_engram_offload_manager()` 进入 `_open_engram_offload()`。`_node_local_pool_coords()` 优先读启动器提供的节点内 world/rank，其次读 torchrun 的变量，最后按 TP 布局推导。跨实例时，[environ.py](python/sglang/srt/environ.py) 新增的 `SGLANG_ENGRAM_OFFLOAD_WORLD_SIZE`、`RANK_OFFSET` 和 `OWNER_RANKS`（后两项同样带 `SGLANG_ENGRAM_OFFLOAD_` 前缀）分别决定池大小、本实例的 rank 起点和实际贡献内存的成员。owner 列表为空时，全员贡献内存。
2. **计算每层分片。** 每层分给一个 owner 的行数是 `ceil(num_embeddings / owner 数)`。各层分片依次放入同一个 slot，累计前面各层的字节数得到本层 `block_offset`。A3 的行宽在这一步增加了 scale 区：前 `head_dim` 字节存 INT8 或 FP8 权重，后 `head_dim / FP8_BLOCK_SIZE` 字节存 E8M0 scale。写表和读表共用这一行宽。
3. **分配主机内存。** 整个 slot 按 1 GiB 对齐。所有成员按相同步长预留地址，owner 分配物理内存，纯 consumer 的 `alloc_size` 为零。随后注册 entry table，并给每一层记录行数、行宽和偏移。这里要区分两个编号：owner 在列表中的**序号**决定它负责哪段逻辑行，owner 的**池 rank**决定该分片落在哪个地址槽。

当前 #36 分支使用显式 owner 配置。跨实例时还创建单独的 `TCPStore`，先比对各成员的布局和 owner 列表，装载完成后再用它等待 owner 发布就绪状态。后续基线中的 MemFabric 原生 `join()/synchronize()` 属于另一阶段的实现，串讲当前分支时应以这里的代码为准。

## 四、装载：把 checkpoint 写成 A3 内核要读的行格式

从 `NpuEngramOffloadBackend.install_params()` 开始看。A3 在模块上挂出 meta 权重和 scale 参数，并给两者绑定各自的 `weight_loader`。同时调用 MemFabric 的 `get_mapped_pool()` 取得映射基址和 slot 步长，检查步长与建池结果一致后，为每个 owner 计算**本层第一个字节**的地址：

```python
base + rank * stride + self._table.block_offset
```

这些地址按 owner 列表顺序组成 NPU 上的 INT64 张量 `_mapped_bases`。这里已经算入层偏移，后续 kernel 只需计算分片内的行偏移。

接着是两个 loader。`_load_weight_rows()` 根据 `row_start` 和 `rows` 从 checkpoint 截取本 owner 的权重行，检查 dtype，再拷入 pinned CPU 缓冲区。`_load_scale_rows()` 在 A3 上截取同一段 scale，以原始字节暂存。最后一个分片未填满的尾行会清零。

最后看 `finish_load()`。**当前分支在这里完成写池**：先将暂存的权重写到 `pool_weight[:, :self._dim]`，再将 scale 写到 `pool_weight[:, self._dim:]`，释放两个暂存引用，并通知 manager 本层已装载。A3 已持有映射地址，随后直接返回。这里用到的是加载期 CPU 暂存；A3 的每次前向查表都直接读池。

## 五、前向：从 EngramEmbedding 走到 A3 kernel

[engram.py](python/sglang/srt/layers/engram.py) 的 `EngramEmbedding.forward()` 已有 backend 分派。安装 offload backend 后，它将二维 `indices` 交给本层的 `gather()`。#36 在 `gather()` 开头加入映射地址分支：当 `_mapped_bases` 已建立，就把基址、索引、每个 owner 的行数、全表有效行数、维度、分组大小和 FP8 标记传给 `mapped_engram_gather()`。

打开 [engram_mapped_gather.py](python/sglang/kernels/ops/embeddings/engram_mapped_gather.py)，这个文件只有两层值得讲：

- **Python 启动函数 `mapped_engram_gather()`** 创建形状为 `[*ids.shape, dim]` 的 BF16 输出。空 batch 直接返回；有数据时按 ID 个数启动 Triton program，并传入索引张量的两个 stride，使 kernel 能读取非连续的逐层索引切片。
- **设备内核 `_mapped_engram_kernel`** 每个 program 处理一个 ID。先用整除和取余确定 owner 序号与分片内行号，再计算 `bases[owner] + local_row * row_bytes`。从行首读取 INT8 或解码 E4M3FN，从行尾读取 E8M0 scale，按组用 FP32 相乘，最后转成 BF16 写回。越界 ID 输出零行。地址计算、读取和反量化都在这一次 kernel 启动中完成。

A5 从同一个 `gather()` 入口走另一条已有路径：`encode_ids()` 把逻辑行号转换成注册表的 entry ID，MemFabric `entry_gather()` 把行读入设备 staging buffer，再取设备上的 scale 做反量化。#36 对 owner 分片的支持也体现在编码里：物理槽位取决于对应的 owner rank。

## 六、#38：把前向调用切到独立算子仓

讲到上一步的 `gather()` 就可以切到 [#38 的三文件 diff](https://github.com/randgun/sglang/pull/38/files)。同事已在 [sgl-kernel-npu #1138](https://github.com/sgl-project/sgl-kernel-npu/pull/1138/files) 提供公共入口、Triton 实现和 Torch 参考实现。SGLang 侧的改动集中在调用边界：

1. 在 `engram_offload.py` 的 A3 分支，从 `sgl_kernel_npu.operators.embedding` 导入 `mapped_engram_gather`。原有七个参数继续传入，并显式指定 `impl="triton"`，因为 MemFabric 提供的是 INT64 基地址张量，外部算子的 Triton 实现支持这种输入。
2. 删除 SGLang 本地的 `engram_mapped_gather.py`。#36 里展示的 Python 启动函数和 Triton 设备计算，此后由独立算子仓维护。池的生命周期、checkpoint 装载和前向分派仍归 SGLang。
3. 调整 `test_engram_offload_backend.py` 的 mock 目标，检查外部函数收到的参数和指定的后端。A5 继续走 MemFabric `entry_gather`。

验证只补充一句：#38 在 216 的 A3 单卡上从 SGLang 的 `gather()` 实际调到了外部 Triton 算子，INT8 和 FP8 小表均与 CPU 参考结果逐元素一致，后端单测 26 项通过。这次小表位于 NPU 显存，验证范围是算子迁移后的调用与数值。
