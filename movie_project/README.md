# 基于 PyTorch 的电影推荐系统

基于神经协同过滤（DeepFM）的电影推荐系统，实现端到端的用户-电影评分预测与个性化推荐。

## 技术栈

- 深度学习框架: PyTorch 2.0+
- 数据处理: Pandas, NumPy
- 模型评估: Scikit-learn (RMSE, MAE, NDCG, Recall, Precision)
- 可视化: Matplotlib

## 项目结构

```
movie_project/
├── main.py                          # 入口: 训练/评估/推荐
├── requirements.txt
├── src/
│   ├── config.py                    # 配置
│   ├── data_preprocessing.py        # 数据预处理（含特征工程/归一化）
│   ├── model.py                     # DeepFM 模型（类名 NCF，为向后兼容的别名）
│   ├── trainer.py                   # 训练器（学习率预热/衰减/早停）
│   ├── evaluator.py                 # 评估器
│   ├── inference.py                 # 推理引擎（补传特征/过滤已观看）
│   └── utils.py
├── models/                          # 训练产物（训练时自动生成）
│   ├── best_model.pth               # 最佳模型 checkpoint（含完整配置）
│   ├── latest_model.pth             # 最新模型 checkpoint
│   └── *.pkl                        # 用户/电影/画像编码器
└── data/
    └── ml-1m/                       # MovieLens 1M 数据集
```

## 功能特性

- DeepFM 模型 (FM 二阶特征交叉 + Deep 高阶特征提取)
- 支持用户画像特征(性别/年龄/职业)
- 支持电影类型特征(18种类型 multi-hot)
- 支持用户统计特征(评分均值/方差/数量, 训练与推理统一归一化)
- 端到端流水线: 数据预处理 -> 训练 -> 评估 -> 推荐
- 学习率预热 + ReduceLROnPlateau 衰减 + 早停机制
- 支持已观看电影过滤
- 推理时补传全部特征(消除训练-推理分布不一致)
- 固定随机种子, 训练可复现

## 模型效果

| 指标 | 结果 |
|------|------|
| RMSE | 0.8525 |
| MAE | 0.6715 |
| R2 | 0.4019 |
| Acc@0.5 | 45.69% |
| Acc@1.0 | 77.34% |
| NDCG@10 | 0.8463 |
| Recall@10 | 0.4581 |
| Precision@10 | 0.8064 |

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 训练
python main.py --mode train

# 评估
python main.py --mode eval

# 推荐
python main.py --mode recommend --user-id 4169 --top-n 10
```

## 推荐示例

### 示例1: 用户10 (历史均分4.11, 401条评分, 偏好喜剧/剧情, 兼爱爱情与科幻片)

| 排名 | 电影 | 类型 | 预测评分 |
|------|------|------|---------|
| 1 | It Happened One Night (1934) | Comedy | 4.71 |
| 2 | Some Like It Hot (1959) | Comedy, Crime | 4.70 |
| 3 | Diva (1981) | Action, Drama, Mystery, Romance, Thriller | 4.68 |
| 4 | King and I, The (1956) | Musical | 4.66 |
| 5 | Remember the Titans (2000) | Drama | 4.65 |
| 6 | Adventures of Robin Hood, The (1938) | Action, Adventure | 4.64 |
| 7 | Swing Kids (1993) | Drama, War | 4.62 |
| 8 | Green Mile, The (1999) | Drama, Thriller | 4.62 |
| 9 | Suspicion (1941) | Mystery, Thriller | 4.61 |
| 10 | Gaslight (1944) | Mystery, Thriller | 4.60 |

### 示例2: 用户300 (历史均分4.18, 249条评分, 偏好剧情/动作/喜剧, 兼爱惊悚与战争片)

| 排名 | 电影 | 类型 | 预测评分 |
|------|------|------|---------|
| 1 | Star Wars: Episode IV - A New Hope (1977) | Action, Adventure, Fantasy, Sci-Fi | 4.91 |
| 2 | Usual Suspects, The (1995) | Crime, Thriller | 4.88 |
| 3 | Matrix, The (1999) | Action, Sci-Fi, Thriller | 4.87 |
| 4 | Schindler's List (1993) | Drama, War | 4.83 |
| 5 | Wrong Trousers, The (1993) | Animation, Comedy | 4.78 |
| 6 | Close Shave, A (1995) | Animation, Comedy, Thriller | 4.78 |
| 7 | Seven Samurai (The Magnificent Seven) (Shichinin no samurai) (1954) | Action, Drama | 4.78 |
| 8 | 12 Angry Men (1957) | Drama | 4.77 |
| 9 | Pulp Fiction (1994) | Crime, Drama | 4.74 |
| 10 | Some Folks Call It a Sling Blade (1993) | Drama, Thriller | 4.71 |

两个用户的推荐结果与各自的历史偏好高度一致: 用户10 的高评分电影以喜剧(46%)与剧情(28%)为主, 其 Top-10 亦以经典喜剧/剧情片领衔（It Happened One Night、Some Like It Hot、Remember the Titans）; 用户300 的历史偏好集中于剧情(43%)/动作(34%)/喜剧(32%), 推荐列表同样覆盖这些类型（Schindler's List、Star Wars、Pulp Fiction）。预测评分与用户历史均分基本吻合, 符合实际评分习惯。

## 依赖

torch>=2.0.0
torchvision>=0.15.0
pandas>=1.5.0
numpy>=1.24.0
scikit-learn>=1.6.0  # ndcg_score 自 1.6 起提供
matplotlib>=3.6.0
seaborn>=0.12.0
tqdm>=4.64.0
requests>=2.28.0

## 开源协议

MIT License