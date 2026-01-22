import numpy as np
import os
import scipy.io as scio
from tqdm import tqdm
from torch.utils.data import Dataset



class MyDataset(Dataset):
    def __init__(self, root_dir, names_file,norm_type='255', transform=None):
        self.root_dir = root_dir
        self.norm_type = norm_type
        self.transform = transform

        with open(names_file, 'r') as f:
            # 使用 strip() 去除换行符，防止拼接路径时出错
            self.names_list = [line.strip() for line in f.readlines() if line.strip()]

        self.data_all = []
        self.labels_all = []

        print(f"正在预加载数据: {root_dir} | 归一化方式: {norm_type}")

        for line in tqdm(self.names_list, desc="Loading Data"):
            line = line.strip()  # 建议加上这一句，防止行尾换行符干扰
            parts = line.split()  # 建议用 split() 不带参数，可以同时处理空格和制表符

            # 去掉路径开头的 / 或 \，防止 os.path.join 把它当成绝对路径
            rel_path = parts[0].lstrip('/').lstrip('\\')
            label = int(parts[1])
            data_path = os.path.join(self.root_dir, rel_path)

            if os.path.isfile(data_path):
                rawdata = scio.loadmat(data_path)['data']
                # 归一化
                data = self._normalize(rawdata)

                self.data_all.append(data)
                self.labels_all.append(label)

        if len(self.data_all) == 0:
            raise FileNotFoundError(f"错误：在路径 {self.root_dir} 下未找到数据文件！")

        self.data_all = np.array(self.data_all)
        self.labels_all = np.array(self.labels_all)
        print(f"成功加载 {len(self.data_all)} 条数据！")

    def _normalize(self, data):
        data = data.astype(np.float32)
        eps = 1e-8  # 防止除以0的极小值

        if self.norm_type == '255':
            # 归一化到 0-255
            d_min, d_max = np.min(data), np.max(data)
            if d_max == d_min: return np.zeros_like(data)
            return np.round((data - d_min) / (d_max - d_min) * 255)

        elif self.norm_type == 'z-score':
            # Z-Score 归一化 (均值0, 标准差1)
            mean = np.mean(data)
            std = np.std(data)
            return (data - mean) / (std + eps)

        elif self.norm_type == '0-1':
            # 归一化到 0-1
            d_min, d_max = np.min(data), np.max(data)
            d_range = d_max - d_min
            if d_range < eps: return np.zeros_like(data)
            return (data - d_min) / d_range

        else:
            # 如果是 'none' 或其他，不进行归一化
            return data

    def __getitem__(self, idx):
        # 这里的 idx 是 DataLoader 传进来的索引
        sample = {'data': self.data_all[idx], 'label': self.labels_all[idx]}
        if self.transform:
            sample = self.transform(sample)
        return sample

    def __len__(self):
        return len(self.data_all)
