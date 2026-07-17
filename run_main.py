import os
import time
import torch
import argparse
import copy
import warnings

from datasets import get_multiview_dataloader
from model import Model
from train import train
from utils import set_random_seed

warnings.simplefilter("ignore")

BEST_LAMBDA_PRESETS = {
    'Handwritten': {
        0.5: {'lambda1': 0.5, 'lambda2': 0.05},
        0.8: {'lambda1': 1, 'lambda2': 0.05}
    }
}

def run_single_experiment(config, data_loader, seed=42):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_random_seed(seed)
    
    model = Model(in_dim_list=config['in_dim'], emb_dim=config['emb_dim'], hidden_dim=config['hidden_dim'], device=device).to(device)
    optimizer = torch.optim.Adam(params=model.parameters(), lr=float(config['lr']), weight_decay=float(config['weight_decay']))
    
    best_eva = train(model, optimizer, data_loader, config, None, seed, device)
    acc, nmi, purity, fscore, precision, recall, ari = best_eva[0:7]

    del model, optimizer
    if torch.cuda.is_available(): 
        torch.cuda.empty_cache()
        
    return acc, nmi, purity, fscore, precision, recall, ari

def main():
    parser = argparse.ArgumentParser(description="Single Experiment with Best Params (No CSV)")
    
    parser.add_argument('--dataset', type=str, default='Handwritten', help='Dataset to run')
    parser.add_argument('--unpaired_ratio', type=float, default=0.8, help='Unpaired ratio (s)')
    parser.add_argument('--template_view', type=int, default=0, help='Manual template view index. Set to -1 for dynamic selection.')
    
    parser.add_argument('--epochs', type=int, default=200, help='Number of training epochs.')
    parser.add_argument('--batch_size', type=int, default=2000, help='Batch Size.')
    parser.add_argument('--lr', type=float, default=1e-4, help='Initial learning rate.')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='Weight decay rate.')
    parser.add_argument('--hidden_dim', type=int, default=2000, help='Hidden dimension for Graph Autoencoder.')
    parser.add_argument('--emb_dim', type=int, default=100, help='Dimension of the learned embeddings.')
    parser.add_argument('--tau', type=float, default=1.0, help='Temperature parameter for SMC loss.')
    
    parser.add_argument('--gpu', type=str, default='0', help='GPU ID to use (sets CUDA_VISIBLE_DEVICES).')
    
    args = parser.parse_args()
    
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    
    base_config = vars(args)
    base_config['train'] = True 

    d_name = args.dataset                               
    unpaired_ratio = args.unpaired_ratio                         

    preset = BEST_LAMBDA_PRESETS.get(d_name, {}).get(unpaired_ratio)
    if not preset:
        print(f"找不到数据集 [{d_name}] 在未配对率 [{unpaired_ratio}]的参数，退出运行！")
        return
    
    l1 = preset['lambda1']
    l2 = preset['lambda2']

    print("\n" + "="*95)
    print(f"开始单次实验: 数据集 [{d_name}] | 全局未配对率 s = [{unpaired_ratio}] | 运行设备 GPU:[{args.gpu}]")
    print(f"固定参数: L1 = {l1}, L2 = {l2}")
    print("="*95)
    
    config = copy.deepcopy(base_config)
    config['dataset'] = d_name
    config['lambda1'] = l1
    config['lambda2'] = l2
    
    seed = 42 
    
    data_loader, meta = get_multiview_dataloader(
        data_name=d_name, 
        root="./datasets/", 
        unpaired_rate_s=unpaired_ratio, 
        t_idx=config['template_view'],
        batch_size=config['batch_size'],
        seed=seed
    )
    
    config['n_samples'] = meta['n_samples']
    config['n_classes'] = meta['n_classes']
    config['n_views']   = meta['n_views']
    config['in_dim']    = meta['dim_list']
    config['t_idx']     = meta['t_idx'] 
    
    
    start_time = time.time()
    acc, nmi, purity, fscore, precision, recall, ari = run_single_experiment(config, data_loader, seed=seed)
    elapsed_time = round(time.time() - start_time, 2)
    
    # 直接在控制台打印结果
    print("\n" + "-" * 95)
    print(f"ACC:  {acc * 100:5.2f}%")
    print(f"NMI:  {nmi * 100:5.2f}%")
    print(f"PUR:  {purity * 100:5.2f}%")
    print(f"ARI:  {ari * 100:5.2f}%")
    print(f"F1:   {fscore * 100:5.2f}%")
    print(f"PREC: {precision * 100:5.2f}%")
    print(f"REC:  {recall * 100:5.2f}%")
    print("-" * 95 + "\n")

if __name__ == '__main__':
    main()