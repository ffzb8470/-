import torch
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, ndcg_score, precision_score, recall_score
import json
from pathlib import Path
from collections import defaultdict

class Evaluator:
    """评估器（含排序指标）"""
    def __init__(self, model, test_loader, device, n_movies=None):
        self.model = model
        self.test_loader = test_loader
        self.device = device
        self.n_movies = n_movies
    
    def compute_ranking_metrics(self, k=10):
        """计算排序指标：NDCG@K, Recall@K, Precision@K"""
        self.model.eval()
        user_preds = defaultdict(list)
        user_true = defaultdict(list)
        
        with torch.no_grad():
            for batch in self.test_loader:
                user = batch['user'].to(self.device, non_blocking=True)
                movie = batch['movie'].to(self.device, non_blocking=True)
                rating = batch['rating'].to(self.device, non_blocking=True)
                genres = batch.get('genres', None)
                if genres is not None:
                    genres = genres.to(self.device, non_blocking=True)
                user_stats = batch.get('user_stats', None)
                if user_stats is not None:
                    user_stats = user_stats.to(self.device, non_blocking=True)
                user_features = batch.get('user_features', None)
                if user_features is not None:
                    user_features = user_features.to(self.device, non_blocking=True)
                
                kwargs = {}
                if genres is not None:
                    kwargs['genres'] = genres
                if user_stats is not None:
                    kwargs['user_stats'] = user_stats
                if user_features is not None:
                    kwargs['user_features'] = user_features
                
                predictions = self.model(user, movie, **kwargs)
                
                for u, p, r in zip(user.cpu().numpy(), predictions.cpu().numpy(), rating.cpu().numpy()):
                    user_preds[int(u)].append(float(p))
                    user_true[int(u)].append(float(r))
        
        ndcg_list, recall_list, precision_list = [], [], []
        
        for uid in user_preds:
            preds = np.array(user_preds[uid])
            true = np.array(user_true[uid])
            if len(preds) < k:
                continue
            
            # 真实相关标签：评分>=4视为"喜欢"
            y_true = (true >= 4.0).astype(int)
            
            # 预测相关标签：预测得分最高的前 k 个
            top_k_idx = np.argsort(preds)[-k:][::-1]
            y_pred = np.zeros_like(y_true)
            y_pred[top_k_idx] = 1
            
            # NDCG@K
            ndcg_list.append(ndcg_score(y_true.reshape(1, -1), preds.reshape(1, -1), k=k))
            
            # Precision@K / Recall@K；zero_division=0：无相关项时返回 0.0 而非告警
            precision_list.append(precision_score(y_true, y_pred, zero_division=0))
            recall_list.append(recall_score(y_true, y_pred, zero_division=0))
        
        return {
            'NDCG@10': np.mean(ndcg_list) if ndcg_list else 0.0,
            'Recall@10': np.mean(recall_list) if recall_list else 0.0,
            'Precision@10': np.mean(precision_list) if precision_list else 0.0,
        }
    
    def compute_metrics(self) -> dict:
        """计算回归指标（MSE, RMSE, MAE, R²）"""
        self.model.eval()
        all_preds = []
        all_true = []
        
        with torch.no_grad():
            for batch in self.test_loader:
                user = batch['user'].to(self.device, non_blocking=True)
                movie = batch['movie'].to(self.device, non_blocking=True)
                rating = batch['rating'].to(self.device, non_blocking=True)
                genres = batch.get('genres', None)
                if genres is not None:
                    genres = genres.to(self.device, non_blocking=True)
                user_stats = batch.get('user_stats', None)
                if user_stats is not None:
                    user_stats = user_stats.to(self.device, non_blocking=True)
                user_features = batch.get('user_features', None)
                if user_features is not None:
                    user_features = user_features.to(self.device, non_blocking=True)
                
                kwargs = {}
                if genres is not None:
                    kwargs['genres'] = genres
                if user_stats is not None:
                    kwargs['user_stats'] = user_stats
                if user_features is not None:
                    kwargs['user_features'] = user_features
                
                predictions = self.model(user, movie, **kwargs)
                
                all_preds.extend(predictions.cpu().numpy())
                all_true.extend(rating.cpu().numpy())
        
        # 计算指标
        all_preds = np.array(all_preds)
        all_true = np.array(all_true)
        mse = mean_squared_error(all_true, all_preds)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(all_true, all_preds)
        r2 = r2_score(all_true, all_preds)
        
        # 约束准确率（预测在±0.5分内的比例）
        acc_05 = np.mean(np.abs(all_preds - all_true) < 0.5)
        acc_1 = np.mean(np.abs(all_preds - all_true) < 1.0)
        
        metrics = {
            'MSE': float(mse),
            'RMSE': float(rmse),
            'MAE': float(mae),
            'R2': float(r2),
            'Acc@0.5': float(acc_05),
            'Acc@1.0': float(acc_1),
            'predictions': all_preds.tolist(),
            'ground_truth': all_true.tolist()
        }
        
        # 添加排序指标
        ranking = self.compute_ranking_metrics(k=10)
        metrics.update(ranking)
        
        return metrics
    
    def evaluate(self, save_path: str = "evaluation_results.json"):
        """执行评估并保存结果"""
        print("\n 开始评估测试集...")
        metrics = self.compute_metrics()
        
        print("\n" + "="*40)
        print("测试集评估结果:")
        print("="*40)
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"{key:>10}: {value:.4f}")
        
        # 保存结果
        save_path = Path(save_path)
        save_path.parent.mkdir(exist_ok=True)
        
        with open(save_path, 'w') as f:
            json.dump({k: v for k, v in metrics.items() if k not in ['predictions', 'ground_truth']}, 
                     f, indent=2)
        
        print(f"\n 评估结果已保存至: {save_path}")
        return metrics