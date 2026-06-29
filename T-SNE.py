import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import torch.nn.functional as F
import torch
import tqdm
from model import *
from torch.utils.data import DataLoader
import torch
import os
from tqdm import tqdm, trange
import eval_dataset
import numpy as np
from backbone.rawaasist import *
torch.multiprocessing.set_start_method('spawn', force=True)
import config
import json
import argparse





def init():
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--model_path', type=str, required=True, help="Path to the save model file")
    parser.add_argument("--gpu", type=str, help="GPU index", default="4")
    parser.add_argument("--task", type=str, help="Task type", default="speech", 
                        choices=['speech', 'sound', 'singing', 'music'])
    parser.add_argument("--batch_size", type=int, default=None)
    
    temp_args, _ = parser.parse_known_args()
    
    json_path = os.path.join(temp_args.model_path, 'args.json')
    with open(json_path, 'r') as f:
        json_args = json.load(f)
    
    for key, value in json_args.items():
            if key not in vars(temp_args):
                if isinstance(value, bool):
                    parser.add_argument(f'--{key}', 
                        action='store_true' if value else 'store_false',
                        default=value)
                else:
                    parser.add_argument(f'--{key}', 
                        type=type(value), 
                        default=value)   
    args = parser.parse_args()
    

    if args.batch_size is None:
        args.batch_size = json_args.get('batch_size', None)
    print(args.gpu)
    
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    args.cuda = torch.cuda.is_available()
    args.device = torch.device("cuda" if args.cuda else "cpu")

    return args

import pandas as pd


def extract_feats_and_labels(model, testDataLoader, args, task_type):
    all_feats = []
    all_labels = []
    all_filenames = []
    all_task_types = []

    class_counter = {'real': 0, 'fake': 0}
    max_samples_per_class = 5000

    # 【精准适配您的 dev.csv】
    print(f">>> 正在读取开发集标签文件进行特征关联: {args.atadd_t1_dev_label}")
    try:
        df_label = pd.read_csv(args.atadd_t1_dev_label)

        # 提取 'name' 和 'label' 列。
        # 为了防止 Dataloader 里的文件名没带后缀，我们统一把 CSV 里的 '.flac' 抹掉来进行最安全的裸名匹配
        names = df_label['name'].astype(str).str.replace('.flac', '').str.replace('.wav', '').str.strip()
        labels = df_label['label'].astype(str).str.strip().str.lower()

        # 建立字典：裸文件名 -> 'real' / 'fake'
        label_dict = dict(zip(names, labels))
        print(f">>> 标签字典构建成功，共包含 {len(label_dict)} 条音频映射。")
    except Exception as e:
        print(f"警告：读取 CSV 标签失败 ({e})，将启用全 0 状态进行防御性聚类。")
        label_dict = {}

    with torch.no_grad():
        for data_slice in tqdm(testDataLoader):
            waveform = data_slice[0]
            filename = data_slice[1]

            feats, w2v2_outputs = model(waveform)
            scores = F.softmax(w2v2_outputs, dim=1)[:, 0].detach().cpu().numpy()

            # 安全构建当前批次的 labels
            labels = []
            for fn in filename:
                # 把 Dataloader 里的后缀也抹掉，保证和字典里的 key 完美对齐
                fn_clean = str(fn).replace('.flac', '').replace('.wav', '').strip()

                # 查字典：查不到默认当真样本 'real'
                actual_label = label_dict.get(fn_clean, 'real')

                # 精准判断：只要标签里有 'fake' 或 'spoof'，就是伪造 (1)
                if 'fake' in actual_label or 'spoof' in actual_label:
                    labels.append(1)
                else:
                    labels.append(0)

            # 统计并收集
            for fn, score, label in zip(filename, scores, labels):
                if label == 1 and class_counter['fake'] < max_samples_per_class:
                    all_feats.append(feats.cpu().numpy())
                    all_labels.append(1)
                    all_filenames.append(fn.strip())
                    all_task_types.append(task_type)
                    class_counter['fake'] += 1
                elif label == 0 and class_counter['real'] < max_samples_per_class:
                    all_feats.append(feats.cpu().numpy())
                    all_labels.append(0)
                    all_filenames.append(fn.strip())
                    all_task_types.append(task_type)
                    class_counter['real'] += 1

            if class_counter['real'] >= max_samples_per_class and class_counter['fake'] >= max_samples_per_class:
                break

    all_feats = np.vstack(all_feats)
    all_labels = np.array(all_labels)
    all_task_types = np.array(all_task_types)

    print(f"最终收集成功 -> Real样本数: {sum(all_labels == 0)}, Fake样本数: {sum(all_labels == 1)}")
    return all_feats, all_labels, all_task_types


def plot_tsne(all_feats, all_labels, all_task_types):
    tsne = TSNE(n_components=2, random_state=42)
    reduced_feats = tsne.fit_transform(all_feats)

    plt.figure(figsize=(10, 8))

    # 定义真伪样本的颜色：Real(蓝)，Fake(红)
    for label, color, label_name in zip([0, 1], ['blue', 'red'], ['Real (Bonafide)', 'Fake (Spoof)']):
        mask = (all_labels == label)
        # alpha=0.6 让重叠的散点更有层次感，s=15 控制点的大小
        plt.scatter(reduced_feats[mask, 0], reduced_feats[mask, 1],
                    c=color, label=label_name, alpha=0.6, s=15, marker='o')

    # 隐藏坐标轴刻度，让图看起来更干净学术
    plt.xticks([])
    plt.yticks([])

    # 添加图例
    plt.legend(fontsize=16, loc='upper right')

    # 自动保存到指定的 output 文件夹（如果没有就存在当前目录）
    save_dir = "figure"
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, "TSNE_ft.png"), dpi=300, bbox_inches='tight')
    plt.show()

def test_and_plot_tsne(model, args):

    all_feats = []
    all_labels = []
    all_task_types = []

    # 1. 提取语音特征（保留）
    test_set = eval_dataset.atadd_eval_dataset(
        path_to_audio=args.atadd_t1_dev_audio,  # <- 改为 dev 路径
        audio_length=args.audio_len
    )
    testDataLoader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0)
    feats, labels, task_types = extract_feats_and_labels(model, testDataLoader, args, 'speech')
    all_feats.append(feats)
    all_labels.append(labels)
    all_task_types.append(task_types)

    # 2. 以下关于 sound, singing, music 的代码块全部注释掉！
    # test_set = eval_dataset.codecfakesound(...)
    # ...
    # all_task_types.append(task_types)

    all_feats = np.vstack(all_feats)
    all_labels = np.concatenate(all_labels)
    all_task_types = np.concatenate(all_task_types)

    plot_tsne(all_feats, all_labels, all_task_types)


if __name__ == "__main__":
    args = init()
    
    # load model
    ckpt_path = os.path.join(args.model_path, "atadd_model.pt")
    checkpoint = torch.load(ckpt_path)
    
    if args.model == 'aasist':
        feat_model = Rawaasist().cuda()
    if args.model == 'specresnet':
        feat_model = ResNet18ForAudio().cuda()
    if args.model == 'fr-w2v2aasist':
        feat_model = XLSRAASIST(model_dir=args.xlsr).cuda()
    if args.model == 'fr-wavlmaasist':
        feat_model = WAVLMAASIST(model_dir=args.wavlm).cuda()
    if args.model == 'fr-mertaasist':
        feat_model = MERTAASIST(model_dir=args.mert).cuda()
    if args.model == 'ft-w2v2aasist':
        feat_model = XLSRAASIST(model_dir=args.xlsr, freeze=False).cuda()
    if args.model == 'ft-wavlmaasist':
        feat_model = WAVLMAASIST(model_dir=args.wavlm, freeze=False).cuda()
    if args.model == 'ft-mertaasist':
        feat_model = MERTAASIST(model_dir=args.mert, freeze=False).cuda()
    if args.model == 'pt-w2v2aasist':
        feat_model = PTW2V2AASIST(model_dir=args.xlsr, prompt_dim=args.prompt_dim,
                                  num_prompt_tokens=args.num_prompt_tokens, dropout=args.pt_dropout).cuda()
    if args.model == "wpt-w2v2aasist":
        feat_model = WPTW2V2AASIST(model_dir=args.xlsr, prompt_dim=args.prompt_dim,
                                   num_prompt_tokens=args.num_prompt_tokens, num_wavelet_tokens=args.num_wavelet_tokens,
                                   dropout=args.pt_dropout).cuda()
    if args.model == 'shpt-w2v2aasist':
        feat_model = PTW2V2AASIST_shallow(model_dir=args.xlsr, prompt_dim=args.prompt_dim,
                                          num_prompt_tokens=args.num_prompt_tokens, dropout=args.pt_dropout).cuda()
    if args.model == 'pt-wavlmaasist':
        feat_model = PTWAVLMAASIST(model_dir=args.wavlm, prompt_dim=args.prompt_dim,
                                   num_prompt_tokens=args.num_prompt_tokens, dropout=args.pt_dropout).cuda()
    if args.model == "wpt-wavlmaasist":
        feat_model = WPTWAVLMAASIST(model_dir=args.wavlm, prompt_dim=args.prompt_dim,
                                    num_prompt_tokens=args.num_prompt_tokens, num_wavelet_tokens=args.num_wavelet_tokens,
                                    dropout=args.pt_dropout).cuda()
    if args.model == 'pt-mertaasist':
        feat_model = PTMERTAASIST(model_dir=args.mert, prompt_dim=args.prompt_dim,
                                  num_prompt_tokens=args.num_prompt_tokens, dropout=args.pt_dropout).cuda()
    if args.model == "wpt-mertaasist":
        feat_model = WPTMERTAASIST(model_dir=args.mert, prompt_dim=args.prompt_dim,
                                   num_prompt_tokens=args.num_prompt_tokens, num_wavelet_tokens=args.num_wavelet_tokens,
                                   dropout=args.pt_dropout).cuda()

    feat_model.load_state_dict(checkpoint)
    feat_model.eval()

    # Run the T-SNE visualization
    test_and_plot_tsne(feat_model, args)
