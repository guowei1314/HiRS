import os
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.data.dataloader import default_collate
from sklearn.utils import shuffle
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from utils import set_random_seed

def load_mat_dataset(mat_path, seed=20):
    full_path = "./datasets/" + mat_path + "_mtv.mat"
    data = sio.loadmat(full_path)
    X_cell = data['X'][0]

    X_list = [np.array(X_cell[i], dtype=np.float32) for i in range(len(X_cell))]

    gt_mat = np.array(data['gt'], dtype=np.float64).flatten()
    gt = (gt_mat - 1).astype(np.int32)

    N = X_list[0].shape[1]
    assert gt.shape[0] == N, "标签数量与样本数量不一致"

    normalized_X_list = []
    for X in X_list:
        X_min = X.min(axis=1, keepdims=True)
        X_max = X.max(axis=1, keepdims=True)
        X_norm = (X - X_min) / (X_max - X_min + 1e-8)
        normalized_X_list.append(X_norm)

    np.random.seed(seed)
    
    # ==== 逻辑修正：这里只是全局同步洗牌，样本依然完美配对，因此恢复 shuffle 命名 ====
    shuffle_idx = np.random.permutation(N)
    shuffled_gt = gt[shuffle_idx]
    shuffled_X_list = [X[:, shuffle_idx] for X in normalized_X_list]

    return shuffled_X_list, shuffled_gt


def get_best_template_view(data_list, n_classes, random_state=42):
    best_view_idx = 0
    best_score = -1.0
    
    print("  [Auto-Anchor] 开始计算各视图的轮廓系数...")
    for v_idx, X_v in enumerate(data_list):
        features = np.array(X_v)
        kmeans = KMeans(n_clusters=n_classes, random_state=random_state, n_init=10)
        cluster_labels = kmeans.fit_predict(features)
        
        score = silhouette_score(features, cluster_labels)
        print(f"    - View {v_idx} Silhouette Score: {score:.4f}")
        
        if score > best_score:
            best_score = score
            best_view_idx = v_idx
            
    print(f"  [Auto-Anchor] -> 动态锚定模板视图为: View {best_view_idx} (Score: {best_score:.4f})")
    return best_view_idx


def generate_misaligned_indices(n_samples, n_views, unpaired_rate_s, t_idx):
    """
    【升级版：全局蓄水池隔离机制】
    - 隔离绝对对齐样本 (N - pool_size)
    - 划定公共打乱池 (pool_size)
    - 模板视图保持绝对静止，其他视图在打乱池内独立洗牌
    """
    # 1. 计算出需要被打乱的精确样本总数 (公共打乱池容量)
    num_to_shuffle = int(n_samples * unpaired_rate_s)
    
    # 2. 划定全局公共打乱池 (Pool)
    # 从 0 到 n_samples-1 中随机挑出 num_to_shuffle 个位置作为打乱区
    # 剩下的位置自然成为了“神圣不可侵犯”的对齐保护区
    pool_indices = np.random.choice(n_samples, size=num_to_shuffle, replace=False)
    
    flag_list = []
    indices_all = []
    
    for v in range(n_views):
        # 初始状态：假设所有样本都在原位 (0, 1, 2, ..., N-1)
        idx_final = np.arange(n_samples)
        
        # 初始化掩码：默认全为 True (代表该样本是对齐/可靠的)
        flag = np.ones(n_samples, dtype=bool)
        
        # 只要被划入了打乱池，无论它在哪个视图，我们在 flag 中都将其标记为 False (不对齐)
        if num_to_shuffle > 0:
            flag[pool_indices] = False
            
        # 3. 核心视图处理逻辑
        if v == t_idx:
            # 【模板视图】：绝对参考系，不作任何移动！
            # idx_final 保持为原始的 np.arange(n_samples)
            pass 
        else:
            # 【非模板视图】：仅在“公共打乱池”内部进行独立洗牌
            if num_to_shuffle > 1:
                # 针对当前视图，对池子里的索引产生一个独立的局部乱序
                shuffled_pool = np.random.permutation(pool_indices)
                
                # 将洗牌后的新索引，覆盖回打乱池对应的位置
                # 这样就保证了只有池子里的位置发生了错位，保护区纹丝不动
                idx_final[pool_indices] = shuffled_pool
                
        flag_list.append(flag)
        indices_all.append(idx_final)

    return flag_list, indices_all


def get_multiview_dataloader(data_name, root='./data/', unpaired_rate_s=None, t_idx=-1, batch_size=256, view_list=None, seed=42):
    set_random_seed(seed)

    # ==== 逻辑修正：接收恢复命名后的 shuffled 变量 ====
    shuffled_X_list, true_label = load_mat_dataset(data_name, seed=seed)
    data_list = [X.T for X in shuffled_X_list]
    
    if view_list is not None:
        data_list = [data_list[v] for v in view_list]

    n_samples = len(true_label)
    n_views = len(data_list)
    n_classes = len(np.unique(true_label))
    dim_list = [X.shape[-1] for X in data_list]

    if t_idx == -1:
        real_t_idx = get_best_template_view(data_list, n_classes, random_state=seed)
    else:
        real_t_idx = t_idx if t_idx < n_views else 0
        print(f"  [Manual-Anchor] 手动指定特征融合锚点视图为: View {real_t_idx}")

    X_list = []
    if unpaired_rate_s is not None:
        flag_list, indices_all = generate_misaligned_indices(n_samples, n_views, unpaired_rate_s, real_t_idx)
        for v in range(n_views):
            X_list.append(data_list[v][indices_all[v]])
            
        aligned_true_label = true_label[indices_all[real_t_idx]]
    else:
        flag_list = [np.ones(n_samples, dtype=bool) for _ in range(n_views)]
        X_list = data_list
        aligned_true_label = true_label

    X_tensors = [torch.from_numpy(x).float() for x in X_list]
    y_tensor = torch.tensor(aligned_true_label, dtype=torch.long)
    f_tensors = [torch.tensor(f, dtype=torch.bool) for f in flag_list]
    idx_tensor = torch.arange(n_samples, dtype=torch.long)

    dataset = TensorDataset(*X_tensors, y_tensor, *f_tensors, idx_tensor)

    def collate_wrapper(batch):
        batched = default_collate(batch)
        xs = list(batched[:n_views])
        y = batched[n_views]
        fs = list(batched[n_views + 1 : -1])
        idx = batched[-1]
        return xs, y, fs, idx

    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_wrapper)

    meta_info = {
        'n_samples': n_samples,
        'n_views': n_views,
        'n_classes': n_classes,
        'dim_list': dim_list,
        't_idx': real_t_idx
    }
    
    return train_loader, meta_info