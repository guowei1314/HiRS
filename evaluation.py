import numpy as np
from sklearn.metrics import adjusted_rand_score, accuracy_score, f1_score, precision_score, recall_score
from sklearn.metrics.cluster import normalized_mutual_info_score
from scipy.optimize import linear_sum_assignment

def purity(y_true, y_pred):
    """
    Calculate purity for clustering.
    """
    y_true = np.copy(y_true) # 防止原地修改真实标签
    y_voted_labels = np.zeros(y_true.shape)
    labels = np.unique(y_true)
    ordered_labels = np.arange(labels.shape[0])
    for k in range(labels.shape[0]):
        y_true[y_true == labels[k]] = ordered_labels[k]
    labels = np.unique(y_true)
    bins = np.concatenate((labels, [np.max(labels)+1]), axis=0)

    for cluster in np.unique(y_pred):
        hist, _ = np.histogram(y_true[y_pred == cluster], bins=bins)
        winner = np.argmax(hist)
        y_voted_labels[y_pred == cluster] = winner
    pur = accuracy_score(y_true, y_voted_labels)

    return pur

def evaluate(y_true, y_pred):
    """
    Evaluate the clustering performance.

    Parameters
    - y_true: The ground truth
    - y_pred: The predicted label

    Return
    - acc: Clustering accuracy.
    - nmi: Normalized mutual information.
    - purity: Purity.
    - fscore: Macro F1-score.
    - precision: Macro Precision.
    - recall: Macro Recall.
    - ari: Adjusted rand index.
    """
    # 1. 计算无需对齐标签即可计算的指标
    nmi = normalized_mutual_info_score(y_true, y_pred, average_method='arithmetic')
    ari = adjusted_rand_score(y_true, y_pred)
    pur = purity(y_true, y_pred)
    
    # 2. 标签对齐 (利用匈牙利算法匹配真实类别和预测类别)
    y_true_aligned = y_true.astype(np.int64)
    y_pred_aligned = y_pred.astype(np.int64)
    D = max(y_pred_aligned.max(), y_true_aligned.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred_aligned.size):
        w[y_pred_aligned[i], y_true_aligned[i]] += 1
        
    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    
    # 构建对齐后的预测标签
    new_pred = np.zeros(y_pred_aligned.size, dtype=np.int64)
    for i in range(y_pred_aligned.size):
        # 找到预测标签 y_pred[i] 对应的真实标签映射
        mapping_idx = np.where(row_ind == y_pred_aligned[i])[0]
        if len(mapping_idx) > 0:
            new_pred[i] = col_ind[mapping_idx[0]]
        else:
            new_pred[i] = y_pred_aligned[i]

    # 3. 计算基于分类的聚类指标 (使用对齐后的标签)
    acc = accuracy_score(y_true_aligned, new_pred)
    fscore = f1_score(y_true_aligned, new_pred, average='macro')
    precision = precision_score(y_true_aligned, new_pred, average='macro', zero_division=0)
    recall = recall_score(y_true_aligned, new_pred, average='macro', zero_division=0)

    # 严格按照要求的顺序返回
    return acc, nmi, pur, fscore, precision, recall, ari