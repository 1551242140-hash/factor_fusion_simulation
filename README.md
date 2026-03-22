---

# 📊 Factor Fusion with MFDAN

本项目用于研究多因子融合方法在量化选股中的表现，对比传统加权方法（如等权、IC加权、ICIR加权）与深度学习方法 **MFDAN（Multi-Factor Deep Attention Network）** 的效果。

项目包含完整的数据模拟、模型训练、评估指标以及可视化分析流程。

---

## 🚀 项目结构

```
project/
│
├── config/                # 配置文件
├── data/                  # 模拟数据生成
├── preprocessing/         # 数据预处理
│
├── models/
│   ├── base_model.py      # 模型基类
│   ├── baselines/         # 传统方法（等权 / IC / ICIR）
│   └── mfdan/             # MFDAN模型实现
│
├── evaluation/            # IC、RankIC、多空收益等指标
├── visualization/         # 图表绘制模块
├── utils/                 # 工具函数
│
├── experiments/           # 实验脚本
├── analysis.py            # 统一分析入口
├── run_all.py             # 一键运行全部流程
│
└── output/                # 所有结果与图像输出
```

---

## 🧪 实验设计

### 1. 数据模拟

* 股票数量：N

* 时间长度：T

* 因子数量：K

* 构造带噪声的因子与收益关系：

  ```
  return = f(factors) + noise
  ```

* 控制：

  * 因子有效性（IC强弱）
  * 因子相关性（冗余 vs 独立）

---

### 2. 对比方法

#### Baselines

* **Equal Weight（等权融合）**
* **IC Weight（基于历史IC）**
* **ICIR Weight（基于IC稳定性）**

#### Deep Model

* **MFDAN**

  * 多因子输入
  * Attention 机制学习因子权重
  * 输出融合后的预测信号

---

## 🧠 MFDAN 核心思想

* 输入：多因子时间序列

* 使用 Attention 自动学习：

  * 不同因子的重要性
  * 不同时间的权重

* 输出：融合后的 alpha 信号

👉 Attention 权重将用于解释模型行为（可视化重点）

---

## 📈 评估指标

* IC（Information Coefficient）
* RankIC
* ICIR
* 多空组合收益（Long-Short Return）
* Sharpe Ratio（可选）

---

## 📊 可视化内容

所有图像统一输出至 `output/` 目录：

### 1. 模型对比图（bar + error bar）

* 各模型 IC / ICIR 对比

### 2. IC 时间序列图

* 展示模型稳定性

### 3. 多空收益曲线

* 累计收益表现

### 4. Attention 热图（⭐最重要）

* 展示 MFDAN 学习到的因子权重
* 分析模型偏好哪些因子

### 5. Robustness 曲线

* 在不同噪声 / 因子失效条件下的表现

---

## ▶️ 使用方法

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

---

### 2. 运行完整实验

```bash
python run_all.py
```

---

### 3. 单独运行分析

```bash
python analysis.py
```

---

## 🧩 模块说明

### config/

* 控制实验参数（N, T, K, noise level 等）

### data/

* 生成模拟因子数据与收益

### preprocessing/

* 标准化
* 对齐时间序列

### models/

#### base_model.py

* 所有模型统一接口：

  * fit()
  * predict()

#### baselines/

* 实现传统加权方法

#### mfdan/

* Attention 机制核心实现
* 输出 attention 权重用于解释性分析

---

### evaluation/

* 计算 IC / ICIR / 收益等指标

---

### visualization/

* 所有画图逻辑集中管理
* 被 `analysis.py` 调用

---

### analysis.py

负责：

* 加载实验结果
* 调用 visualization
* 生成所有图表（重点模块）

---

### run_all.py

负责：

1. 数据生成
2. 模型训练
3. 结果评估
4. 保存结果

⚠️ 不负责画图（设计上解耦）

---

## 📌 设计原则

* **模块化**：数据 / 模型 / 评估 / 可视化完全解耦
* **可扩展**：可轻松添加新模型或新因子
* **可解释性**：通过 attention 热图理解模型行为
* **可复现**：统一 config 控制实验

---

## 🔍 研究重点

本项目重点关注：

1. Attention 是否能学到有效因子权重？
2. MFDAN 是否优于传统 IC 加权？
3. 在噪声和因子失效情况下的鲁棒性
4. 因子冗余对模型的影响

---

## 📁 输出示例

```
output/
├── metrics.csv
├── ic_timeseries.png
├── long_short_return.png
├── model_comparison.png
├── attention_heatmap.png
└── robustness_curve.png
```

---

## 🧠 后续扩展方向

* 加入真实市场数据
* 引入更多 deep models（Transformer / GNN）
* 多市场 / 多资产测试
* 风险控制模块

---

