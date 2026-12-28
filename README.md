# 中药处方推荐 2026 · Herb Recommendation

根据患者症状从 805 味候选中药中推荐 5 味。项目使用课程官方训练标签学习神经排序模型，并融合独立公开的《本草典》本草主治语义知识进行知识增强。仓库包含最终提交文件、复算所需数据产品、知识增强代码、基础神经模型的确定性训练代码以及外部数据许可审计。

> 说明：课程原始数据不属于本仓库，未在此重新分发。使用本仓库前，请按 [`data/README.md`](data/README.md) 从课程平台获取并放置官方数据。

## 最终结果与复现

最终候选文件为 [`artifacts/submission.csv`](artifacts/submission.csv)，包含 6,753 条测试记录，每行恰好 5 个合法且不重复的中药 ID。

SHA-256：`4cf83e534d830849d9c45071bdf35dc77abf5c09ffc124657b99c74545de1473`

### 直接复算最终预测

依赖 Python 3.12、NumPy 与 PyTorch；见 [`requirements.txt`](requirements.txt)。

```powershell
python -m pip install -r requirements.txt
# 把课程官方五个 CSV 原样放到 data/ 后：
python code/predict_external.py --root .
```

脚本从保存的官方全量神经集成概率 `artifacts/base_neural_probability.npy` 与独立外部本草先验 `external/bencaodian/knowledge_scores.npz` 重新计算分数并写 `artifacts/reproduced_submission.csv`，同时断言其 SHA-256 等于 `artifacts/submission.sha256`。无需重新训练即可复核最终结果。

### 最终方法的组成

1. **基础神经集成**：390 维症状二值向量 → 768 → 512 → 805 的 MLP，LayerNorm、GELU、dropout 0.35，输出 805 味中药的独立 logits。多标签 BCE，以 `(1/(5+|G|))^0.5` 归一化行权重对齐宏平均 F1@5，AdamW，余弦调度；多个随机种子和训练快照的 sigmoid 概率等权平均。该部分对官方训练标签学习。
2. **独立外部知识**：将《本草典》公开本草数据中的中文功效、传统主治、经典记载文本用通用中文嵌入模型编码，对每个官方症状得到跨本草的独立语义先验 `E_max`、`E_ind`、`E_exact`。外部知识仅包含本草层面的语义，不使用外部处方记录或测试答案，详见 [`external/bencaodian/NOTICE.md`](external/bencaodian/NOTICE.md) 与 [`reports/source_audit.json`](reports/source_audit.json)。
3. **知识融合排序**：在每条记录内标准化 805 个候选的基排序对数概率和外部先验，再计算

```text
score = z(log P_neural) + 0.03*z(E_max) + 0.07*z(E_ind) + 0.003*z(E_exact)
```

最后稳定降序取 Top-5，同分按中药 ID 升序。`artifacts/submission.csv` 完全由自动排序写出，未手工修改。外部先验的融合权重仅在本地尾部验证上选择；本地验证不是官方隐藏测试分数。

## 从零训练基础神经模型

`configs/final_plan.json` 固定了 10 个种子 × 3 个检查轮次（17/22/26）的确定性配置。官方训练数据准备在 `data/` 后：

```powershell
python code/run_final.py --root . --force
```

该命令会在 `artifacts/final_models/` 写入模型权重并生成基础神经集成的平均概率 `artifacts/ensemble_mean_probability.npy`。随后把该文件复制为 `artifacts/base_neural_probability.npy`，再执行 `python code/predict_external.py --root . --out artifacts/submission.csv` 即可重建带外部知识先验的最终 CSV。训练需要兼容 CUDA 的 PyTorch 或 CPU（较慢）；随机种子和软件版本固定时同款硬件上结果确定。大权重不纳入本仓库的普通文件，可由该训练命令重建。

## 重建外部先验（可选）

```powershell
# 从 Hugging Face（或镜像）下载 BAAI/bge-small-zh-v1.5 到 external/models/bge-small-zh-v1.5
python code/build_external_prior.py
```

该脚本只读取 `external/bencaodian/herbs.json` 的公开本草文本和官方词表中的药名、症状名，写出 `knowledge_scores.npz`。需要 `transformers==4.46.3`、`safetensors` 和 PyTorch；模型权重未在本仓库重复分发。

## 目录

| 路径 | 内容 |
|---|---|
| `artifacts/submission.csv` | 最终提交 CSV |
| `artifacts/base_neural_probability.npy` | 官方全量神经集成的平均概率（6753×805, float32） |
| `artifacts/manifest.json`、`submission.sha256` | 方法/权重/本地验证记录及文件哈希 |
| `code/` | 数据加载、模型定义、训练、外部先验构建、知识融合推理 |
| `configs/final_plan.json` | 基础神经集成确定性配置 |
| `external/bencaodian/` | 公开本草原始数据、外部先验及许可声明 |
| `reports/source_audit.json` | 来源、许可、合规边界与文件哈希 |
| `data/README.md` | 官方数据的放置说明（原始课程数据不公开再分发） |
| `LICENSE` | 本项目代码采用 MIT License |

## 可复现性与合规

- 仅官方训练数据标签用于监督训练；测试标签从未获得或使用；未做网络答案匹配。
- 外部《本草典》数据只作为独立本草知识先验，不包含患者处方数据或竞赛答案；使用其原始与衍生产物需遵循 CC BY-SA 4.0 署名与相同方式共享要求。
- 外部通用嵌入模型 `BAAI/bge-small-zh-v1.5` 按其模型卡许可使用；未在本仓库重复分发模型权重。
- 所有预测由代码自动生成；校验包含表头、记录数、每条测试记录恰好 5 个不同合法药 ID、Top-5 与评分排序一致及 SHA-256 一致。
