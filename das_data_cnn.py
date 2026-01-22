# coding = UTF-8
import sys
import argparse
import numpy as np
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from tqdm import tqdm
import os
import random
from datetime import datetime

def set_seed(seed=42):
    # 1. Python & OS 级别
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    # 2. PyTorch CPU 级别
    torch.manual_seed(seed)
    # 3. PyTorch GPU 级别
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # 如果使用多张显卡
    # 4. 锁定 CUDNN 算法 (最关键)
    # 禁用非确定性算法，确保每次计算路径一致
    torch.backends.cudnn.deterministic = True
    # 禁用基准测试模式，不让 CUDNN 自动寻找最快算法
    torch.backends.cudnn.benchmark = False

set_seed(42)

# 导入你的自定义模块
from models import CNN
from models import CRNN
from mydataset import MyDataset


def get_save_dir(args):
    # 创建基础目录
    base_res = "save_result"
    if not os.path.exists(base_res):
        os.makedirs(base_res)
    # 构造文件夹名称：模型名_归一化_学习率_时间戳
    # 例如：CNN_z-score_lr0.0001_1223_1430
    timestamp = datetime.now().strftime("%m%d_%H%M")
    folder_name = f"{args.model}_{args.norm_type}_lr{args.lr}_bs{args.batch_size}_{timestamp}"
    save_path = os.path.join(base_res, folder_name)
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    return save_path



class Logger(object):
    def __init__(self, filename='result.log', stream=sys.stdout):
        self.terminal = stream
        self.log = open(filename, 'w', encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.terminal.flush()
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def test(model, dataset, criterion):
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_batch_num = 0
    val_loss = 0
    prediction = []
    labels = []
    all_features = []

    # 为测试集添加进度条 (leave=False 结束后自动消失，保持界面干净)
    pbar = tqdm(dataset, desc="  [Testing]", leave=False)

    with torch.no_grad():
        for i in pbar:
            total_batch_num += 1
            batch_x = i['data'].unsqueeze(1).float().to(device)
            batch_y = i['label'].to(device).long()

            feature, probs = model(batch_x)
            loss = criterion(probs, batch_y)
            _, pred = torch.max(probs, dim=1)

            val_loss += loss.item()
            prediction.extend(pred.cpu().tolist())
            labels.extend(batch_y.cpu().tolist())

            batch_label = batch_y.unsqueeze(1).float()
            feat_combined = torch.cat((feature, batch_label), dim=1)
            all_features.append(feat_combined.cpu())

    feature_list = torch.cat(all_features, dim=0)
    accuracy = accuracy_score(labels, prediction)
    C = confusion_matrix(labels, prediction)
    return accuracy, val_loss / total_batch_num, feature_list, C


def train_step(model, train_x, train_y, optimizer, criterion):
    model.train()
    optimizer.zero_grad()
    _, probs = model(train_x)
    loss = criterion(probs, train_y)
    _, pred = torch.max(probs, dim=1)

    loss.backward()
    optimizer.step()

    return train_y.tolist(), pred.tolist(), loss.item()


def draw(train_acc, train_loss, test_acc, test_loss, save_path):
    plt.figure(figsize=(10, 8))
    plt.subplot(2, 1, 1)
    plt.plot(train_acc, 'o-', label="train", color='b')
    plt.plot(test_acc, 'o-', label="test", color='r')
    plt.legend(loc='upper left')
    plt.title('Accuracy vs. Epochs')
    plt.ylabel('Accuracy')

    plt.subplot(2, 1, 2)
    plt.plot(train_loss, '.-', label="train", color='b')
    plt.plot(test_loss, '.-', label="test", color='r')
    plt.legend(loc='upper left')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.savefig(os.path.join(save_path, "accuracy_loss.jpg"))
    plt.close()


def draw_result(C, save_path):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111)
    df = pd.DataFrame(C)
    labels_name = ['background', 'digging', 'knocking', 'watering', 'shaking', 'walking']
    sns.heatmap(df, fmt='g', annot=True, robust=True,
                annot_kws={'size': 10},
                xticklabels=labels_name,
                yticklabels=labels_name,
                cmap='Blues')
    ax.set_xlabel('Predicted label', fontsize=15)
    ax.set_ylabel('True label', fontsize=15)
    plt.savefig(os.path.join(save_path, 'confusion_matrix.jpg'))
    plt.close()

    total_samples = np.sum(C)
    Acc = np.trace(C) / total_samples
    print(f'\n--- Best Statistics ---')
    print(f'Overall Accuracy: {Acc:.4f}')

    column_sum = np.sum(C, axis=0)
    row_sum = np.sum(C, axis=1)

    for i in range(6):
        prec = C[i][i] / column_sum[i] if column_sum[i] > 0 else 0
        recall = C[i][i] / row_sum[i] if row_sum[i] > 0 else 0
        f1 = 2 * prec * recall / (prec + recall) if (prec + recall) > 0 else 0
        print(f'Class {i} | Precision: {prec:.3f} | Recall: {recall:.3f} | F1: {f1:.3f}')


def main(args):
    save_path = get_save_dir(args)
    sys.stdout = Logger(os.path.join(save_path, 'result.log'), sys.stdout)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- 模型选择逻辑 ---
    if args.model.upper() == "CNN":
        model = CNN().to(device)
        print("已加载 CNN 模型")
    elif args.model.upper() == "CRNN":
        model = CRNN().to(device)
        print("已加载 CRNN 模型")
    else:
        raise ValueError(f"未知的模型类型: {args.model}")

    # 数据加载 (增加 args.norm_type 参数)
    train_dataset = MyDataset(args.root, args.txtpath, norm_type=args.norm_type)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,pin_memory=True)
    test_dataset = MyDataset(args.root2, args.txtpath2, norm_type=args.norm_type)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,pin_memory=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    criterion = nn.CrossEntropyLoss()

    # mode='max': 因为我们要监测准确率（Acc），越大越好
    # factor=0.5: 触发时学习率减半
    # patience=5: 如果连续 5 个 epoch 准确率不上升，就减速
    # min_lr=1e-6: 设置学习率下限，防止变得太小导致模型不动
    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.8, patience=5, min_lr=1e-6,
    #                                                        verbose=True)

    scaler = torch.cuda.amp.GradScaler()

    train_loss_list, train_acc_list = [], []
    test_loss_list, test_acc_list = [], []
    best_acc = 0.0

    total_start_time = time.time()

    for epoch in range(args.epochs):
        epoch_tic = time.time()
        train_predict, train_label = [], []  # 用于收集统计数据
        runloss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{args.epochs}]")
        model.train()  # 确保模型处于训练模式
        for i in pbar:
            batch_x = i['data'].unsqueeze(1).float().to(device)
            batch_y = i['label'].to(device).long()

            with torch.cuda.amp.autocast():
                _, probs = model(batch_x)
                loss = criterion(probs, batch_y)

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            runloss += loss.item()
            _, preds = torch.max(probs, 1)
            train_predict.extend(preds.cpu().numpy())
            train_label.extend(batch_y.cpu().numpy())
            # 在进度条实时显示当前 batch 的 loss
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        taccuracy = accuracy_score(train_label, train_predict)
        avg_train_loss = runloss / len(train_loader)

        # 验证集测试
        acc_score, loss_score, feature_list, C = test(model, test_loader, criterion)
        # scheduler.step(acc_score)

        # --- 打印本轮总结 (会同时写入文件和控制台) ---
        print(f"Epoch {epoch + 1} Summary: Train_Acc: {taccuracy:.3f} | Val_Acc: {acc_score:.3f} | Best_Acc: {max(best_acc, acc_score):.3f}")

        train_acc_list.append(taccuracy)
        train_loss_list.append(avg_train_loss)
        test_acc_list.append(acc_score)
        test_loss_list.append(loss_score)

        if acc_score > best_acc:
            best_acc = acc_score
            torch.save(model.state_dict(), os.path.join(save_path, 'best_model.pth'))
            feature_array = feature_list.detach().numpy()
            draw_result(C, save_path)

    total_duration = time.time() - total_start_time
    print(f'\nTraining complete! Total time: {total_duration:.2f} seconds')
    draw(train_acc_list, train_loss_list, test_acc_list, test_loss_list,save_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CNN for classification")
    rootpath = r'E:\Desktop\Phi-OTDR_dataset_and_codes-main\dataset'
    parser.add_argument("--root", type=str, default=rootpath + '/train')
    parser.add_argument("--root2", type=str, default=rootpath + '/test')
    parser.add_argument("--txtpath", type=str, default=rootpath + '/train/label.txt')
    parser.add_argument("--txtpath2", type=str, default=rootpath + '/test/label.txt')
    parser.add_argument("--model", type=str, default="CNN", choices=["CNN", "CRNN"])
    parser.add_argument("--norm_type", type=str, default="255", choices=["0-1", "z-score", "255"])
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    my_args = parser.parse_args()

    main(my_args)
