# 在 WAM 中接入具身动作数据集

训练侧使用 WAM 的 action 配方，**每个数据集通过 `data.train_path` 选择**。数据侧负责交付 LeRobot v3 数据、WAM 原生数据源 YAML、与训练窗口匹配的统计，以及少量可独立复核的样本。仓库维护读取代码、必要的数据集适配脚本和验收样本。视频、Parquet 和全量统计随数据版本存储。

## 训练同事使用 RoboCOIN

在 `configs/dit/causal_cosmos3_edge_action.yaml` 的已有 `data` 节设置 `train_path: /mnt/sfs_turbo/public/datasets/robocoin/control/wam32-publisher-first-v1/action_datasets.yaml`，或在现有启动命令上使用同名覆盖。

```text
--data.train_path /mnt/sfs_turbo/public/datasets/robocoin/control/wam32-publisher-first-v1/action_datasets.yaml
```

在已激活 WAM 环境的仓库根目录运行如下命令，即可用真实 batch 检查窗口、相机和动作。29 上使用 `causal-wam` 环境以及下列共享 tokenizer。其他节点需要能按发布清单中的路径访问数据与统计。

```bash
python -m scripts.causal_cosmos3.verify_action_data \
  --data.train_path /mnt/sfs_turbo/public/datasets/robocoin/control/wam32-publisher-first-v1/action_datasets.yaml \
  --cases configs/data/checks/robocoin_wam32_v1.yaml \
  --tokenizer /mnt/sfs_turbo/public/ckpts/Cosmos/Cosmos3-Edge/text_tokenizer \
  --preview-dir /tmp/wam-action-previews
```

29 的独立 shell 可先执行以下三行，使 Python 与 CANN 使用同一组运行库。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PATH="/mnt/sfs_turbo/public/apps/miniforge3/envs/causal-wam/bin:$PATH"
export LD_PRELOAD="/mnt/sfs_turbo/public/apps/miniforge3/envs/cosmos-framework-py312/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
```

| 样本 | 验收结果 |
| --- | --- |
| Agilex 关抽屉，第 3 集 | 审核观测范围 `[53,230)`，160 步窗口起点为 53 至 69。左腕槽使用 `right_wrist` 的文件，右腕槽使用 `left_wrist` 的文件。 |
| AIRBOT 放置海绵，第 2 集 | 147 个有效步、13 个补齐步。该集统一目标与下一帧实际状态相等。第 33 步第 4 维的归一化值约为 0.0405955。 |
| G1 托盘收苹果，第 0 集 | 单头部视角，55 个动作维度中有 10 个有效。 |

三集全部通过时末行显示 `PASS 3 real action batches`。PNG 是 batch 实际输入的第一帧，三视角布局为上方头部、左下左腕、右下右腕。训练侧直接使用已编码的 `sample["action"]`。监督位置为 `action_valid_steps[:, None] & action_mask[None, :]`。本版每 32 步重设锚点，使用同一行的 `action_unified`，数据侧已完成发布方动作与替代目标的选择。

## 数据同事接入下一个数据集

| 交付项 | 由谁维护 | 必须明确的内容 |
| --- | --- | --- |
| v3 根目录和审核结果 | 数据集维护者 | 每条 episode 的数据和视频、动作单位与参考系、可训练维度、逻辑相机槽位。若有首尾裁剪，提供按 episode 编号索引的观测帧区间 `[lo, hi)`。 |
| 源 YAML 和统计 | 数据集维护者 | 使用原生 `sources` 描述 roots、columns、viewpoint、cameras、statistics。数据集提供绝对目标时指定目标列和正确偏移。多个根可共用同一配置，也可按本体、相机映射及统计拆分。按最终训练集、窗口和有效 mask 拟合统计，保留其来源。 |
| 框架验收 | 数据集维护者和 WAM 开发者 | 登记少量有区分度的样本，例如裁剪边界、左右腕交换、短集、非零目标偏移。核对期望来自人工审核或独立检查的源文件。 |

1. 已有标准数据时，可直接编写 WAM 原生源 YAML。需要从厂家字段或审核索引导出时，将适配器放在 `scripts/causal_cosmos3/datasets/<dataset>/`。厂商坐标约定、旋转修复和相机判定属于数据侧。通用 loader 使用发布后的确定结果。
2. 小型原生源清单可直接提交到 `configs/data/`，大型清单可随数据版本发布。训练的 `data.train_path` 直接指向原生 YAML。验收可用 `--source-sha256` 校验整份清单的摘要。验收还会逐源检查统计中已记录的采样模式、最大窗口和起点步长是否与有效配方一致。
3. 在 `configs/data/checks/` 登记验收样本，并运行同一个验收命令。把源 YAML、统计版本和例子一起评审。遇到原生配置无法表达的新读取语义时，给 action dataloader 增加显式可选字段，并用旧数据集验证缺省行为。训练入口保持框架原版。

每个验收样本填写 `source`、`episode`、`observations`、`data_file` 和 `views`。每个逻辑视角给出 feature key、相对根目录的 MP4 路径和该集在 MP4 中的整数起始帧。多个 root 的 source 还要填写 `root`。显式 `columns` 可描述其它物理列和 `target_offset`。默认值与统一 55D 格式一致。可选 `stats_sha256` 锁定统计文件，`probe` 记录一个已知的归一化动作值。当前训练契约为每个窗口、每类张量提供一份维度 mask。验收会检查被读取的真实步是否满足这一条件。验收样本应属于训练选集。启用训练/验证划分时，命令先复用训练入口的划分规则。

**RoboTwin 的独立例子**使用已有 `RoboTwin__adjust_bottle/clean` 第 0 集和原生源 YAML，覆盖 138 个有效步、22 个补齐步及三路相机。它演示了另一套数据在同一框架中的读取，RoboTwin 的全量统计和数据质量仍由该数据集的维护者验收。沿用上面的命令，将两个参数分别换为 `configs/data/checks/robotwin_sample.sources.yaml` 和 `configs/data/checks/robotwin_sample.yaml`。

## 复现 RoboCOIN 的源清单

RoboCOIN 适配器读取已审核的标准格式 v3 发布索引，逐集核对审核窗口、视频物理路径和帧偏移，按 mask 为少见通道保留训练样本，再输出原生源 YAML。以下命令使用已拟合的统计路径，在新目录重建清单。发布的原始数据和统计保持独立版本。

```bash
root=/mnt/sfs_turbo/public/datasets/robocoin
out=$(mktemp -d)
python -m scripts.causal_cosmos3.datasets.robocoin.prepare_sources \
  --inventory "$root/control/unified_training_v3/index.json" \
  --stats-dir "$root/control/wam32-publisher-first-v1/stats" \
  --output "$out/action_datasets.yaml"
sha256sum "$out/action_datasets.yaml"
```

`publisher-first-v1` 的 783 个子库应生成 `ecf2467471b7c396222d2969195ca7763fbddf72677ad1db3fc6f8338fbddb38`。这一命令重建的是 WAM 源清单。原始传感器数据转换和训练统计拟合属于更早的数据发布步骤。

## 维护入口

- 训练 CLI 直接读取原生源 YAML。清单摘要和统计采样参数在数据验收阶段校验。[训练入口](../../../tasks/train_causal_cosmos3.py#L25) · [离线验收](../../../scripts/causal_cosmos3/verify_action_data.py#L31)
- 读取器加载每集的有效观测窗口。T 个动作步需要 T+1 个有效观测，最后一个动作需要有后续观测。[有效窗口](../../../veomni/data/causal_cosmos3/readers/lerobot.py#L172)
- 验收工具调用训练用的 native dataloader，从独立指定的 MP4 解码首、中、末帧逐像素核对，再按 episode 和本地帧号从 Parquet 读出目标和 mask，复用 WAM 编码核对张量。可用数值探针独立锁定一个结果。[验收入口](../../../scripts/causal_cosmos3/verify_action_data.py#L197)
- 需要为稀有通道保留训练集号时，适配器根据每集的 state/action 布尔 mask 离线计算需留在训练集的集号。action 的源配置显式提供 `required_train_episodes` 时才会启用保护。[稀有通道覆盖](../../../scripts/causal_cosmos3/datasets/train_coverage.py#L8)
- RoboCOIN 的源字段与审核索引在数据集适配器中解析。[源清单生成](../../../scripts/causal_cosmos3/datasets/robocoin/prepare_sources.py#L93)
