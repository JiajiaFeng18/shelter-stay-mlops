# B 同学的建模与交接说明

## 已验证的本地版本 1.0.0

基于 `feature/data-ingestion` 的提交 `1e3d2a3`，使用 Austin 开放数据和上面的时间口径。为兼容 pandas 2.3.3，清洗时将 ShelterBuddy 的 `sys_days_in_shelter` 转为 schema 要求的 `float64`。入所和出所清洗表分别有 101,811 和 101,787 行，两张表均通过 A 的 Pandera 校验。

| 测试结果 | PR-AUC（AP） | Recall@Top20% | 1,315 个名额中命中的长住 |
| --- | ---: | ---: | ---: |
| 年龄 + 健康规则 | 0.2988 | 21.03% | 412 |
| FLAML 选出的 LightGBM | 0.4692 | 35.12% | 688 |

测试期间 6,591 次有效入所里，16 次标签未知。其余 6,575 次中有 1,959 次正例，其中 314 次依据 A 对未出所记录的规则推定。相同名额多找到 276 次长住。FLAML 名单仍漏掉 1,271 次长住，入选的 627 次最终为短住。按这一份名单分季度复盘，2024 年第二季度的召回最低，490 次长住中命中 139 次（28.37%）。可以用逐条分数追查原因。

- [指标对比](reports/modeling/80caea93df1c4a08b40aa7ca5367ffc1/comparison.csv)、[各时期样本数](reports/modeling/80caea93df1c4a08b40aa7ca5367ffc1/cohorts.csv)、[季度误差](reports/modeling/80caea93df1c4a08b40aa7ca5367ffc1/quarterly_errors.csv) 和 [PR 曲线](reports/modeling/80caea93df1c4a08b40aa7ca5367ffc1/test_pr_curve.png)。
- [模型版本与请求样例](reports/modeling/80caea93df1c4a08b40aa7ca5367ffc1/model.json)。本地 MLflow 注册名 `shelter-stay-risk`，registry version `1`，版本标签 `semver=1.0.0`，别名 `champion`。第一条样例请求在回读模型后的分数约为 `0.161114`。
- 交接包 `shelter-stay-risk-1.0.0.zip` 包含 MLflow 模型、预处理和依赖清单。在另一台机器解压后，安装包内的 `requirements.txt`，然后用 `mlflow.pyfunc.load_model(解压目录)` 加载。使用别名加载时，C 需要连到存有该版本的共享注册表。

## 数据流

一行表示一只狗的一次入所。建模入口读取 A 生成的 `data/interim/intakes_clean.parquet` 和 `outcomes_clean.parquet`，只选 legacy 系统。每个截止日都调用 A 的 `build_stays(as_of=...)` 重新配对、排除非收容事件和确定标签。这样会同时隐藏未来的结局和未来的再次入所。A 的 `sample_stays.parquet` 适合看字段、做接口测试。正式历史回测需要上面两张清洗表，或者由 A 按各截止日分别提供完整快照。

预测目标为停留时长严格大于 30 天，恰好 30 天出所为 0。对未配对到结局的记录，沿用 A 的口径：截止时没有后续入所记录且已超过 30 天、至多 365 天的记为正例。这些正例是根据记录推定的。其余未知标签不进监督训练和指标分母。时间按 Austin 本地时间解释。

| 用途 | 入所日期（含首尾日） | 已知事件截至 | 模型操作 |
| --- | --- | --- | --- |
| 搜索用训练集 | 2021-01-01 至 2022-12-31 | 2022-12-31 当天结束 | 学习预处理，在此拟合候选模型 |
| 验证集 | 2023-01-01 至 2023-12-31 | 2023-12-31 当天结束 | 根据验证 AP 选择模型和参数 |
| 最终拟合集 | 2021-01-01 至 2023-12-31 | 2023-12-31 当天结束 | 锁定选择，用新快照重新拟合 |
| 测试集 | 2024-01-01 至 2025-03-31 | 2025-05-05 当天结束 | 一次离线评估，与固定规则并排比较 |

ShelterBuddy 迁移后的记录留给 D 分析分布变化。项目提案指定了训练和测试年份。2023 整年作为验证期，是本次实现的选择。

## 特征与规则

- 输入包括入所时间、年龄天数、入所类型、入所健康状况、性别、是否绝育、品种和毛色。时间转为月份和星期；类别规范大小写后独热编码，训练时合并低频类别，预测时可以接收新类别。数值缺失用拟合期中位数处理，类别缺失保留为单独类别。
- `animal_id` 仅用于配对和评估定位。特征由显式名单生成，`outcome_time`、`outcome_type`、`next_intake_time`、`stay_days` 和 `label_status` 都无法进入模型。此版本也省去了需要 C 查询历史记录的 `n_prior_intakes`。
- 固定规则满 7 岁加 1 分，入所健康状况为 Sick、Injured 或 Medical 加 1 分，范围为 0 至 2。缺失的分项加 0。阈值和类别是本次实验的假设，规则分数只用于排序。
- FLAML 在 LightGBM 和随机森林之间搜索，目标为验证集的 average precision，随机种子 42，默认预算 120 秒。基于时间预算的搜索在不同机器上可能选出不同参数，具体实验以 `model.json` 和 MLflow run 为准。

## 在本地复现

在仓库根目录使用 Python 3.12。下面是 PowerShell 命令，直接调用虚拟环境解释器，无需激活。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-model.txt
.\.venv\Scripts\python.exe -m pytest -q
```

本地交付副本已放好经过校验的两张清洗表。在新的 Git checkout 上，先向 A 获取这两张表放进 `data/interim/`，也可以运行以下两条命令生成它们。

```powershell
.\.venv\Scripts\python.exe -m src.data.ingest
.\.venv\Scripts\python.exe -m src.data.clean
```

建模命令默认创建本地 MLflow 实验和新的 registry version。下例用于在新环境建立第一个版本，`--champion` 会绑定或更新该环境的服务别名。已有共享注册表时，可先省略这个参数，比较验证集结果后再决定推广哪个版本。若要试参数，请使用验证集。在展示最终测试结果之后再针对该测试集调参，会使它失去独立性。

```powershell
.\.venv\Scripts\python.exe -m src.modeling.train --budget 120 --semver 1.0.0 --champion
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlruns/registry.db --port 5000
```

在浏览器打开 <http://127.0.0.1:5000>。在 Experiments 中看验证集和测试集指标，在 Models 中看模型版本、`semver` 标签和 `champion` 别名。使用团队的共享 MLflow 时，运行前将 `MLFLOW_TRACKING_URI` 设置为团队地址，确保 C 的容器也能访问相同的模型工件。

## 结果文件

每次运行在 `reports/modeling/<run_id>/` 单独生成结果，MLflow 同时保存搜索日志和评估文件。

| 文件 | 用法 |
| --- | --- |
| `cohorts.csv` | 核对时间窗口、用于建模的样本数、未知标签数、正例数 |
| `comparison.csv` | 验证集和测试集各有 baseline 与 FLAML 两行 |
| `test_pr_curve.png` | 报告或幻灯片使用的测试集 PR 曲线 |
| `quarterly_errors.csv` | 按入所季度统计命中的长住、漏掉的长住和误报 |
| `test_scores.parquet` | 给 D 的逐次入所标签和两个模型分数，可按 source、animal_id、intake_time 连接原始输入 |
| `model.json` | 给 C 的模型 URI、版本、实际请求示例和期望风险分数 |

PR-AUC 采用 scikit-learn 的 average precision（AP）。Recall@Top20% 对整个有标签的测试队列按风险从高到低排序，取向上取整的 20%，再计算其中真长住数占所有真长住数的比例。两种方法使用相同入所记录和容量。分数相同时，按固定的入所记录键哈希打破平局。C 的每日 watch list 可以按天排序；这张离线表衡量整个留出队列的召回率。

## C 和 D 怎么接

C 在同一注册表加载模型即可调用；预处理随模型打包。输入是已统一到 A 的命名和单位的一行或多行记录。`intake_time` 为必填的本地 ISO 时间字符串，`age_days` 为数值，`neutered` 为布尔值，其他特征为字符串。返回值与输入逐行对应，范围 0 至 1，表示长住风险排序分数。接口对外可以包装为 `risk_score`，未做概率校准。

```python
import mlflow
import pandas as pd

mlflow.set_tracking_uri("sqlite:///mlruns/registry.db")  # 团队部署时换为共享地址
model = mlflow.pyfunc.load_model("models:/shelter-stay-risk@champion")
request = pd.DataFrame([{
    "intake_time": "2024-02-01T10:30:00", "age_days": 2555.0,
    "intake_type": "Stray", "intake_condition": "Injured", "sex": "Male",
    "neutered": True, "breed": "Mixed Breed", "color": "Black"
}])
risk_score = float(model.predict(request)[0])
```

D 可用 `test_scores.parquet` 建立离线参照，并保留三字段入所键，以便日后与回填标签连接。报告按季度使用同一份整体前 20% 名单，因此各季度入选比例可以不同。部署后 API 的逐条一致性、每日名单容量和迁移后的性能，需要在 C 和 D 的环境中另行验证。
