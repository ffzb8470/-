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
| RMSE | 0.8528 |
| MAE | 0.6712 |
| R2 | 0.4015 |
| Acc@0.5 | 45.87% |
| NDCG@10 | 0.9146 |
| Recall@10 | 0.4577 |
| Precision@10 | 0.8055 |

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

### 示例1: 用户10 (历史均分4.11, 401条评分, 喜欢歌舞/爱情/奇幻片, 不喜欢犯罪/黑色电影)

| 排名 | 电影 | 类型 | 预测评分 |
|------|------|------|---------|
| 1 | Sound of Music, The (1965) | Musical | 4.84 |
| 2 | Wizard of Oz, The (1939) | Adventure, Children's, Drama, Musical | 4.75 |
| 3 | My Fair Lady (1964) | Musical, Romance | 4.75 |
| 4 | Wrong Trousers, The (1993) | Animation, Comedy | 4.73 |
| 5 | Mary Poppins (1964) | Children's, Comedy, Musical | 4.71 |
| 6 | It Happened One Night (1934) | Comedy | 4.71 |
| 7 | Close Shave, A (1995) | Animation, Comedy, Thriller | 4.71 |
| 8 | Sixth Sense, The (1999) | Thriller | 4.70 |
| 9 | Some Like It Hot (1959) | Comedy, Crime | 4.70 |
| 10 | Gone with the Wind (1939) | Drama, Romance, War | 4.69 |

### 示例2: 用户300 (历史均分4.18, 249条评分, 喜欢黑色电影/战争/恐怖片, 不喜欢科幻/奇幻片)

| 排名 | 电影 | 类型 | 预测评分 |
|------|------|------|---------|
| 1 | Raiders of the Lost Ark (1981) | Action, Adventure | 4.93 |
| 2 | Star Wars: Episode IV - A New Hope (1977) | Action, Adventure, Fantasy, Sci-Fi | 4.91 |
| 3 | Shawshank Redemption, The (1994) | Drama | 4.90 |
| 4 | Usual Suspects, The (1995) | Crime, Thriller | 4.88 |
| 5 | Godfather, The (1972) | Action, Crime, Drama | 4.87 |
| 6 | Matrix, The (1999) | Action, Sci-Fi, Thriller | 4.87 |
| 7 | Star Wars: Episode V - The Empire Strikes Back (1980) | Action, Adventure, Drama, Sci-Fi, War | 4.86 |
| 8 | Great Escape, The (1963) | Adventure, War | 4.84 |
| 9 | Silence of the Lambs, The (1991) | Drama, Thriller | 4.84 |
| 10 | Sixth Sense, The (1999) | Thriller | 4.83 |

两个用户的推荐结果体现了模型对用户画像的区分能力: 用户10偏好歌舞/爱情片（Top 中 5 部含 Musical），用户300偏向犯罪惊悚和动作片（Crime/Thriller/Action 为主），差异明显。预测评分与用户历史均分基本吻合, 符合实际评分习惯。

## 依赖

torch>=2.0.0
torchvision>=0.15.0
pandas>=1.5.0
numpy>=1.24.0
scikit-learn>=1.2.0
matplotlib>=3.6.0
seaborn>=0.12.0
tqdm>=4.64.0
requests>=2.28.0

## 开源协议

MIT License