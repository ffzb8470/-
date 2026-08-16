import torch
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from typing import List, Dict, Optional
from src.model import NCF
from src.config import Config, DataConfig, ModelConfig, TrainingConfig
from src.data_preprocessing import ALL_GENRES, normalize_user_stats

# 注册安全全局变量（修复⑧后checkpoint存完整Config，需注册全部配置类）
torch.serialization.add_safe_globals([Config, DataConfig, ModelConfig, TrainingConfig])

class InferenceEngine:
    """推理引擎（支持过滤已观看电影；推理时补传 genres/user_stats/user_features 消除train-serve skew）"""
    def __init__(self, model_path: str, movies_path: str, encoders_path: str = "models",
                 ratings_path: Optional[str] = None, users_path: Optional[str] = None):
        self.encoders_path = encoders_path
        self.ratings_path = ratings_path
        self.users_path = users_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 加载依赖组件（顺序调整：先加载编码器，再加载模型）
        self.user_encoder, self.movie_encoder = self._load_encoders()
        self.gender_encoder, self.age_encoder, self.occupation_encoder = self._load_profile_encoders()
        self.movies = self._load_movies(movies_path)
        self.model = self._load_model(model_path)
        # 用户统计特征/画像缓存（懒加载）
        self._user_stats_df = None
        self._users_df = None

    def _load_profile_encoders(self) -> tuple:
        """加载用户画像编码器（性别/年龄/职业）；文件缺失则返回 None（特征降级为不传）"""
        encoders_dir = Path(self.encoders_path)
        encoders = []
        for name in ['gender_encoder', 'age_encoder', 'occupation_encoder']:
            p = encoders_dir / f"{name}.pkl"
            if p.exists():
                with open(p, "rb") as f:
                    encoders.append(pickle.load(f))
            else:
                encoders.append(None)
        return tuple(encoders)

    def _load_model(self, model_path: str) -> NCF:
        """加载模型（修复配置问题）"""
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"模型文件未找到: {model_path}")
        
        # 安全加载checkpoint
        checkpoint = torch.load(
            model_path,
            map_location=self.device,
            weights_only=True
        )
        
        # 验证必要字段
        required_keys = ['model_state_dict']
        for key in required_keys:
            if key not in checkpoint:
                raise ValueError(f"Checkpoint缺少必要字段: {key}")
        
        # 处理模型配置（兼容多种保存方式）
        if 'config' in checkpoint and isinstance(checkpoint['config'], Config):
            model_config = checkpoint['config'].model
        elif 'model_config' in checkpoint:
            model_config = ModelConfig(**checkpoint['model_config'])
        else:
            model_config = ModelConfig()
        
        # 获取用户/电影数量（从编码器优先，最准确）
        try:
            n_users = len(self.user_encoder.classes_)
            n_movies = len(self.movie_encoder.classes_)
        except Exception as e:
            if 'stats' in checkpoint:
                n_users = checkpoint['stats']['n_users']
                n_movies = checkpoint['stats']['n_movies']
            else:
                raise ValueError(
                    "无法获取用户/电影数量！请确保：\n"
                    "1. 编码器文件（user_encoder.pkl/movie_encoder.pkl）存在且完整\n"
                    "或\n"
                    "2. 训练时将stats保存到checkpoint中"
                ) from e
        
        # 初始化并加载模型（DeepFM）
        model = NCF(
            n_users=n_users,
            n_movies=n_movies,
            embedding_dim=model_config.embedding_dim,
            hidden_dims=model_config.hidden_dims,
            dropout=model_config.dropout,
            n_genres=getattr(model_config, 'n_genres', 18),
            n_user_stats=getattr(model_config, 'n_user_stats', 3),
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        return model

    def _load_encoders(self) -> tuple[pickle.Pickler, pickle.Pickler]:
        """加载用户/电影编码器（LabelEncoder）"""
        encoders_dir = Path(self.encoders_path)
        if not encoders_dir.exists():
            raise FileNotFoundError(f"编码器目录未找到: {encoders_dir}")
        
        # 加载用户编码器
        user_encoder_path = encoders_dir / "user_encoder.pkl"
        if not user_encoder_path.exists():
            raise FileNotFoundError(f"用户编码器未找到: {user_encoder_path}")
        with open(user_encoder_path, "rb") as f:
            user_encoder = pickle.load(f)
        
        # 加载电影编码器
        movie_encoder_path = encoders_dir / "movie_encoder.pkl"
        if not movie_encoder_path.exists():
            raise FileNotFoundError(f"电影编码器未找到: {movie_encoder_path}")
        with open(movie_encoder_path, "rb") as f:
            movie_encoder = pickle.load(f)
        
        return user_encoder, movie_encoder

    def _load_movies(self, movies_path: str) -> pd.DataFrame:
        """加载电影数据（含合法性校验）"""
        movies_path = Path(movies_path)
        if not movies_path.exists():
            raise FileNotFoundError(f"电影数据文件未找到: {movies_path}")
        
        movies = pd.read_csv(movies_path)
        movies['movieId'] = movies['movieId'].astype(int)
        
        # 校验必要列
        required_cols = ['movieId', 'title', 'genres']
        for col in required_cols:
            if col not in movies.columns:
                raise ValueError(f"电影数据文件缺少必要列: {col}")
        
        return movies

    def _get_genres_matrix(self, movie_ids: List[int]) -> Optional[np.ndarray]:
        """为候选电影构造 multi-hot 类型矩阵 [N, n_genres]；数据缺失返回 None"""
        if 'genres' not in self.movies.columns:
            return None
        genre_map = self.movies.set_index('movieId')['genres'].to_dict()
        matrix = np.zeros((len(movie_ids), len(ALL_GENRES)), dtype=np.float32)
        for i, mid in enumerate(movie_ids):
            genres_str = genre_map.get(mid, '')
            for g in str(genres_str).split('|'):
                if g in ALL_GENRES:
                    matrix[i, ALL_GENRES.index(g)] = 1.0
        return matrix

    def _get_user_stats(self, user_id: int) -> Optional[np.ndarray]:
        """计算目标用户统计特征 [均值, 方差, 数量]（与训练同一套归一化）；数据缺失或用户不在返回 None"""
        if self.ratings_path is None or not Path(self.ratings_path).exists():
            return None
        if self._user_stats_df is None:
            ratings = pd.read_csv(self.ratings_path)
            stats = ratings.groupby('userId').agg(
                user_rating_mean=('rating', 'mean'),
                user_rating_std=('rating', 'std'),
                user_rating_count=('rating', 'count'),
            )
            stats['user_rating_std'] = stats['user_rating_std'].fillna(0)
            self._user_stats_df = stats
        if user_id not in self._user_stats_df.index:
            return None
        row = self._user_stats_df.loc[user_id]
        # 必须与训练侧 data_preprocessing.normalize_user_stats 完全一致
        return np.array(normalize_user_stats(
            row['user_rating_mean'], row['user_rating_std'], row['user_rating_count']
        ), dtype=np.float32)

    def _get_user_features(self, user_id: int) -> Optional[np.ndarray]:
        """编码目标用户画像特征 [性别, 年龄, 职业]；任一环节缺失返回 None"""
        if self.users_path is None or not Path(self.users_path).exists():
            return None
        if self.gender_encoder is None or self.age_encoder is None or self.occupation_encoder is None:
            return None
        if self._users_df is None:
            self._users_df = pd.read_csv(self.users_path).set_index('userId')
        if user_id not in self._users_df.index:
            return None
        row = self._users_df.loc[user_id]
        try:
            return np.array([
                self.gender_encoder.transform([row['gender']])[0],
                self.age_encoder.transform([row['age']])[0],
                self.occupation_encoder.transform([row['occupation']])[0],
            ], dtype=np.int64)
        except Exception:
            return None

    def recommend(
        self, 
        user_id: int, 
        top_n: int = 10, 
        watched_movie_ids: Optional[List[int]] = None
    ) -> List[Dict]:
        """为用户生成Top-N推荐（支持过滤已观看电影）"""
        # 1. 验证用户ID有效性
        if user_id not in self.user_encoder.classes_:
            raise ValueError(f"用户ID {user_id} 不在训练数据中（有效用户ID需在编码器记录中）")
        
        # 2. 编码用户ID
        user_encoded = self.user_encoder.transform([user_id])[0]
        
        # 3. 处理已观看电影（默认空列表）
        if watched_movie_ids is None:
            watched_movie_ids = []
        # 过滤掉不在电影数据中的ID
        watched_movie_ids = [mid for mid in watched_movie_ids if mid in self.movies['movieId'].values]
        
        # 4. 获取待推荐电影（未观看 + 在训练集中出现过）
        all_movie_ids = self.movies['movieId'].tolist()
        candidate_movie_ids = [
            mid for mid in all_movie_ids
            if mid not in watched_movie_ids  # 过滤已观看
            and mid in self.movie_encoder.classes_  # 过滤训练集外的电影
        ]
        
        if not candidate_movie_ids:
            raise ValueError(f"用户 {user_id} 已观看所有训练集中的电影，无新推荐")
        
        # 4.5 预计算用户级特征（一次性，供所有候选电影复用）
        user_stats_vec = self._get_user_stats(user_id)       # np.ndarray [3] 或 None
        user_feat_vec = self._get_user_features(user_id)     # np.ndarray [3] 或 None
        genres_matrix = self._get_genres_matrix(candidate_movie_ids)  # [N, n_genres] 或 None
        
        # 5. 批处理预测（避免显存溢出）
        batch_size = 1024
        all_scores = []
        for i in range(0, len(candidate_movie_ids), batch_size):
            batch_mids = candidate_movie_ids[i:i+batch_size]
            # 编码电影ID
            batch_movies_encoded = self.movie_encoder.transform(batch_mids)
            # 转换为tensor
            user_tensor = torch.tensor([user_encoded] * len(batch_mids), dtype=torch.long).to(self.device)
            movie_tensor = torch.tensor(batch_movies_encoded, dtype=torch.long).to(self.device)
            
            kwargs = {}
            if genres_matrix is not None:
                kwargs['genres'] = torch.tensor(
                    genres_matrix[i:i+len(batch_mids)], dtype=torch.float32).to(self.device)
            if user_stats_vec is not None:
                kwargs['user_stats'] = torch.tensor(
                    np.tile(user_stats_vec, (len(batch_mids), 1)), dtype=torch.float32).to(self.device)
            if user_feat_vec is not None:
                kwargs['user_features'] = torch.tensor(
                    np.tile(user_feat_vec, (len(batch_mids), 1)), dtype=torch.long).to(self.device)
            
            # 预测评分
            with torch.no_grad():
                batch_scores = self.model(user_tensor, movie_tensor, **kwargs)
                all_scores.extend(batch_scores.cpu().numpy().flatten())
        
        # 6. 按评分排序，取Top-N
        movie_score_pairs = list(zip(candidate_movie_ids, all_scores))
        movie_score_pairs.sort(key=lambda x: x[1], reverse=True)
        top_pairs = movie_score_pairs[:top_n]
        
        # 7. 格式化推荐结果
        recommendations = []
        for movie_id, score in top_pairs:
            movie_info = self.movies[self.movies['movieId'] == movie_id].iloc[0]
            recommendations.append({
                'movieId': int(movie_id),
                'title': movie_info['title'].strip(),
                'genres': movie_info['genres'].strip(),
                'predicted_rating': round(float(score), 2)  # 评分保留2位小数
            })
        
        return recommendations

    def batch_recommend(
        self, 
        user_ids: List[int], 
        top_n: int = 10, 
        watched_movie_ids_dict: Optional[Dict[int, List[int]]] = None
    ) -> Dict[int, List[Dict] | Dict[str, str]]:
        """批量生成推荐（单用户失败不影响其他用户）"""
        if watched_movie_ids_dict is None:
            watched_movie_ids_dict = {}
        
        recommendations = {}
        for uid in user_ids:
            try:
                watched = watched_movie_ids_dict.get(uid, [])
                recommendations[uid] = self.recommend(uid, top_n, watched)
            except ValueError as e:
                recommendations[uid] = {'error': str(e)}
            except Exception as e:
                recommendations[uid] = {'error': f"未知错误: {str(e)}"}
        
        return recommendations