"""
基础数据加载器模块
包含各种数据集的加载器类，已重构移除重复代码
"""

import copy
import os
import numpy as np
import pandas as pd
import glob
import re
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from .m4 import M4Dataset, M4Meta
from .uea import (
    subsample,
    interpolate_missing,
    Normalizer,
    normalize_batch_ts,
    bandpass_filter_func,
)
from sktime.datasets import load_from_tsfile_to_dataframe
import warnings
import random
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
from natsort import natsorted
import csv
from collections import Counter

# 导入分离的模块
from .processing import DataEnhancer, create_data_enhancer_from_args
from .utils import (
    SampleEEGDataset, create_sample_data, calculate_class_statistics,
    analyze_eeg_signal_quality, get_quality_grade, normalize_eeg_data,
    print_data_summary
)
from .manager import DataLoaderManager
from .epi_loader import EPILoader, EPIAugmentedLoader
from .epi2_loader import EPI2Loader, EPI2AugmentedLoader

warnings.filterwarnings("ignore")


def custom_collate_fn(batch):
    """
    自定义collate函数，正确处理包含字符串的batch数据

    Args:
        batch: list of tuples or dicts, 每个元素可能是:
            - (features, label)
            - (features, label, filename)
            - dict: {'eeg_features': ..., 'clip_features': ..., 'label': ..., 'segment_info': ...}

    Returns:
        如果是字典格式(多模态)，返回(eeg_features, clip_features, labels, segment_info)
        如果包含文件名，返回(batch_features, batch_labels, batch_filenames)
        否则返回(batch_features, batch_labels)
    """
    if len(batch) == 0:
        return None

    # 检查第一个样本的格式
    first_sample = batch[0]

    # 处理字典格式（多模态数据）
    if isinstance(first_sample, dict):
        eeg_features_list = []
        labels_list = []
        segment_info_list = []

        # 检查是否是多模态格式（包含clip_features）
        has_clip_features = 'clip_features' in first_sample

        if has_clip_features:
            # 多模态格式：包含EEG和CLIP特征
            clip_features_list = []

            for sample in batch:
                eeg_features_list.append(sample['eeg_features'])
                clip_features_list.append(sample['clip_features'])
                labels_list.append(sample['label'])
                segment_info_list.append(sample['segment_info'])

            # 转换为tensor
            batch_eeg_features = torch.stack(eeg_features_list)
            batch_clip_features = torch.stack(clip_features_list)
            batch_labels = torch.stack(labels_list)

            return batch_eeg_features, batch_clip_features, batch_labels, segment_info_list
        else:
            # 单模态格式：仅包含EEG特征
            for sample in batch:
                eeg_features_list.append(sample['eeg_features'])
                labels_list.append(sample['label'])
                segment_info_list.append(sample['segment_info'])

            # 转换为tensor
            batch_eeg_features = torch.stack(eeg_features_list)
            batch_labels = torch.stack(labels_list)

            return batch_eeg_features, batch_labels, segment_info_list

    elif len(first_sample) == 2:
        # 格式: (features, label)
        features_list = []
        labels_list = []

        for features, label in batch:
            features_list.append(features)
            labels_list.append(label)

        # 转换为tensor
        batch_features = torch.stack(features_list)
        batch_labels = torch.tensor(labels_list)

        return batch_features, batch_labels

    elif len(first_sample) == 3:
        # 格式: (features, label, filename)
        features_list = []
        labels_list = []
        filenames_list = []

        for features, label, filename in batch:
            features_list.append(features)
            labels_list.append(label)
            filenames_list.append(filename)  # 保持字符串格式

        # 转换为tensor（除了文件名）
        batch_features = torch.stack(features_list)
        batch_labels = torch.tensor(labels_list)

        return batch_features, batch_labels, filenames_list

    else:
        # 未知格式，使用默认处理
        from torch.utils.data.dataloader import default_collate
        return default_collate(batch)


class DependentLoader(Dataset):
    def __init__(self, args, root_path, flag=None):
        self.root_path = root_path
        self.data_path = os.path.join(root_path, 'Feature/')
        self.label_path = os.path.join(root_path, 'Label/label.npy')

        # load data in subject-dependent manner
        self.X, self.y = self.load_dependent(self.data_path, self.label_path, flag=flag)

        # pre_process
        # self.X = bandpass_filter_func(self.X, fs=256, lowcut=0.5, highcut=45)
        self.X = normalize_batch_ts(self.X)

        self.max_seq_len = self.X.shape[1]

    def load_dependent(self, data_path, label_path, flag=None):
        '''
        Loads data from npy files in data_path based on flag and ids in label_path
        Args:
            data_path: directory of data files
            label_path: directory of label.npy file
            flag: 'train', 'val', or 'test'
        Returns:
            X: (num_samples, seq_len, feat_dim) np.array of features
            y: (num_samples, ) np.array of labels
        '''
        feature_list = []
        label_list = []
        filenames = []
        # The first column is the label; the second column is the patient ID
        subject_label = np.load(label_path)
        for filename in os.listdir(data_path):
            filenames.append(filename)
        filenames = natsorted(filenames)
        # print(filenames)
        for j in range(len(filenames)):
            trial_label = subject_label[j]
            path = data_path + filenames[j]
            subject_feature = np.load(path)
            for trial_feature in subject_feature:
                feature_list.append(trial_feature)
                label_list.append(trial_label)

        # 60 : 20 : 20
        X_train, y_train = np.array(feature_list), np.array(label_list)
        X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X_train, y_train, test_size=0.25, random_state=42)

        if flag == 'TRAIN':
            return X_train, y_train[:, 0]
        elif flag == 'VAL':
            return X_val, y_val[:, 0]
        elif flag == 'TEST':
            return X_test, y_test[:, 0]
        else:
            raise Exception('flag must be TRAIN, VAL, or TEST')

    def __getitem__(self, index):
        return torch.from_numpy(self.X[index]), \
               torch.from_numpy(np.asarray(self.y[index]))

    def __len__(self):
        return len(self.y)


class APAVALoader(Dataset):
    def __init__(self, args, root_path, flag=None):
        self.root_path = root_path
        self.data_path = os.path.join(root_path, "Feature/")
        self.label_path = os.path.join(root_path, "Label/label.npy")

        data_list = np.load(self.label_path)

        all_ids = list(data_list[:, 1])  # id of all samples
        val_ids = [15, 16, 19, 20]  # 15, 19 are AD; 16, 20 are HC
        test_ids = [1, 2, 17, 18]  # 1, 17 are AD; 2, 18 are HC
        train_ids = [int(i) for i in all_ids if i not in val_ids + test_ids]
        # list of IDs for training, val, and test sets
        self.train_ids, self.val_ids, self.test_ids = train_ids, val_ids, test_ids

        self.X, self.y = self.load_apava(self.data_path, self.label_path, flag=flag)

        # pre_process
        self.X = normalize_batch_ts(self.X)
        # self.X = bandpass_filter_func(self.X, fs=256, lowcut=0.5, highcut=45)

        self.max_seq_len = self.X.shape[1]

    def load_apava(self, data_path, label_path, flag=None):
        """
        Loads APAVA data from npy files in data_path based on flag and ids in label_path
        Args:
            data_path: directory of data files
            label_path: directory of label.npy file
            flag: 'train', 'val', or 'test'
        Returns:
            X: (num_samples, seq_len, feat_dim) np.array of features
            y: (num_samples, ) np.array of labels
        """
        feature_list = []
        label_list = []
        filenames = []
        # The first column is the label; the second column is the patient ID
        subject_label = np.load(label_path)
        for filename in os.listdir(data_path):
            filenames.append(filename)
        filenames = natsorted(filenames)
        if flag == "TRAIN":
            ids = self.train_ids
            print("train ids:", ids)
        elif flag == "VAL":
            ids = self.val_ids
            print("val ids:", ids)
        elif flag == "TEST":
            ids = self.test_ids
            print("test ids:", ids)
        else:
            ids = subject_label[:, 1]
            print("all ids:", ids)

        for j in range(len(filenames)):
            trial_label = subject_label[j]
            path = data_path + filenames[j]
            subject_feature = np.load(path)
            for trial_feature in subject_feature:
                # load data by ids
                if j + 1 in ids:  # id starts from 1, not 0.
                    feature_list.append(trial_feature)
                    label_list.append(trial_label)
        # reshape and shuffle
        X = np.array(feature_list)
        y = np.array(label_list)
        X, y = shuffle(X, y, random_state=42)

        return X, y[:, 0]  # only use the first column (label)

    def __getitem__(self, index):
        return torch.from_numpy(self.X[index]), torch.from_numpy(
            np.asarray(self.y[index])
        )

    def __len__(self):
        return len(self.y)


class TDBRAINLoader(Dataset):
    def __init__(self, args, root_path, flag=None):
        self.root_path = root_path
        self.data_path = os.path.join(root_path, "Feature/")
        self.label_path = os.path.join(root_path, "Label/label.npy")

        train_ids = list(range(1, 18)) + list(
            range(29, 46)
        )  # specify patient ID for training, validation, and test set
        val_ids = [18, 19, 20, 21] + [46, 47, 48, 49]  # 8 patients, 4 positive 4 healthy
        test_ids = [22, 23, 24, 25] + [50, 51, 52, 53]  # 8 patients, 4 positive 4 healthy

        # list of IDs for training, val, and test sets
        self.train_ids, self.val_ids, self.test_ids = train_ids, val_ids, test_ids

        self.X, self.y = self.load_tdbrain(self.data_path, self.label_path, flag=flag)

        # pre_process
        self.X = normalize_batch_ts(self.X)
        # self.X = bandpass_filter_func(self.X, fs=256, lowcut=0.5, highcut=45)

        self.max_seq_len = self.X.shape[1]

    def load_tdbrain(self, data_path, label_path, flag=None):
        """
        Loads tdbrain data from npy files in data_path based on flag and ids in label_path
        Args:
            data_path: directory of data files
            label_path: directory of label.npy file
            flag: 'train', 'val', or 'test'
        Returns:
            X: (num_samples, seq_len, feat_dim) np.array of features
            y: (num_samples, ) np.array of labels
        """
        feature_list = []
        label_list = []
        filenames = []
        # The first column is the label; the second column is the patient ID
        subject_label = np.load(label_path)
        for filename in os.listdir(data_path):
            filenames.append(filename)
        filenames = natsorted(filenames)
        if flag == "TRAIN":
            ids = self.train_ids
            print("train ids:", ids)
        elif flag == "VAL":
            ids = self.val_ids
            print("val ids:", ids)
        elif flag == "TEST":
            ids = self.test_ids
            print("test ids:", ids)
        else:
            ids = subject_label[:, 1]
            print("all ids:", ids)

        for j in range(len(filenames)):
            trial_label = subject_label[j]
            path = data_path + filenames[j]
            subject_feature = np.load(path)
            for trial_feature in subject_feature:
                # load data by ids
                if j + 1 in ids:  # id starts from 1, not 0.
                    feature_list.append(trial_feature)
                    label_list.append(trial_label)
        # reshape and shuffle
        X = np.array(feature_list)
        y = np.array(label_list)
        X, y = shuffle(X, y, random_state=42)

        return X, y[:, 0]  # only use the first column (label)

    def __getitem__(self, index):
        return torch.from_numpy(self.X[index]), torch.from_numpy(
            np.asarray(self.y[index])
        )

    def __len__(self):
        return len(self.y)


class ADFTDLoader(Dataset):
    def __init__(self, args, root_path, flag=None):
        self.root_path = root_path
        self.data_path = os.path.join(root_path, "Feature/")
        self.label_path = os.path.join(root_path, "Label/label.npy")

        a, b = 0.6, 0.8

        # list of IDs for training, val, and test sets
        self.train_ids, self.val_ids, self.test_ids = self.load_train_val_test_list(
            self.label_path, a, b
        )
        self.X, self.y = self.load_adfd(self.data_path, self.label_path, flag=flag)

        # pre_process
        # self.X = bandpass_filter_func(self.X, fs=256, lowcut=0.5, highcut=45)
        self.X = normalize_batch_ts(self.X)

        self.max_seq_len = self.X.shape[1]

    def load_train_val_test_list(self, label_path, a=0.6, b=0.8):
        """
        Loads IDs for training, validation, and test sets
        Args:
            label_path: directory of label.npy file
            a: ratio of ids in training set
            b: ratio of ids in training and validation set
        Returns:
            train_ids: list of IDs for training set
            val_ids: list of IDs for validation set
            test_ids: list of IDs for test set
        """
        data_list = np.load(label_path)
        cn_list = list(data_list[np.where(data_list[:, 0] == 0)][:, 1])  # healthy IDs
        ftd_list = list(
            data_list[np.where(data_list[:, 0] == 1)][:, 1]
        )  # Frontotemporal Dementia IDs
        ad_list = list(
            data_list[np.where(data_list[:, 0] == 2)][:, 1]
        )  # Alzheimer's disease IDs

        train_ids = (
            cn_list[: int(a * len(cn_list))]
            + ftd_list[: int(a * len(ftd_list))]
            + ad_list[: int(a * len(ad_list))]
        )
        val_ids = (
            cn_list[int(a * len(cn_list)) : int(b * len(cn_list))]
            + ftd_list[int(a * len(ftd_list)) : int(b * len(ftd_list))]
            + ad_list[int(a * len(ad_list)) : int(b * len(ad_list))]
        )
        test_ids = (
            cn_list[int(b * len(cn_list)) :]
            + ftd_list[int(b * len(ftd_list)) :]
            + ad_list[int(b * len(ad_list)) :]
        )

        return train_ids, val_ids, test_ids

    def load_adfd(self, data_path, label_path, flag=None):
        """
        Loads adfd or cnbpm data from npy files in data_path based on flag and ids in label_path
        Args:
            data_path: directory of data files
            label_path: directory of label.npy file
            flag: 'train', 'val', or 'test'
        Returns:
            X: (num_samples, seq_len, feat_dim) np.array of features
            y: (num_samples, ) np.array of labels
        """
        feature_list = []
        label_list = []
        filenames = []
        # The first column is the label; the second column is the patient ID
        subject_label = np.load(label_path)
        for filename in os.listdir(data_path):
            filenames.append(filename)
        filenames = natsorted(filenames)
        if flag == "TRAIN":
            ids = self.train_ids
            print("train ids:", ids)
        elif flag == "VAL":
            ids = self.val_ids
            print("val ids:", ids)
        elif flag == "TEST":
            ids = self.test_ids
            print("test ids:", ids)
        else:
            ids = subject_label[:, 1]
            print("all ids:", ids)

        for j in range(len(filenames)):
            trial_label = subject_label[j]
            path = data_path + filenames[j]
            subject_feature = np.load(path)
            for trial_feature in subject_feature:
                # load data by ids
                if j + 1 in ids:  # id starts from 1, not 0.
                    feature_list.append(trial_feature)
                    label_list.append(trial_label)
        # reshape and shuffle
        X = np.array(feature_list)
        y = np.array(label_list)
        X, y = shuffle(X, y, random_state=42)

        return X, y[:, 0]  # only use the first column (label)

    def __getitem__(self, index):
        return torch.from_numpy(self.X[index]), torch.from_numpy(
            np.asarray(self.y[index])
        )

    def __len__(self):
        return len(self.y)


class PTBLoader(Dataset):
    def __init__(self, args, root_path, flag=None):
        self.root_path = root_path
        self.data_path = os.path.join(root_path, "Feature/")
        self.label_path = os.path.join(root_path, "Label/label.npy")

        a, b = 0.55, 0.7

        # list of IDs for training, val, and test sets
        self.train_ids, self.val_ids, self.test_ids = self.load_train_val_test_list(
            self.label_path, a, b
        )

        self.X, self.y = self.load_ptb(self.data_path, self.label_path, flag=flag)

        # pre_process
        self.X = normalize_batch_ts(self.X)
        # self.X = bandpass_filter_func(self.X, fs=250, lowcut=0.5, highcut=45)

        self.max_seq_len = self.X.shape[1]

    def load_train_val_test_list(self, label_path, a=0.6, b=0.8):
        """
        Loads IDs for training, validation, and test sets
        Args:
            label_path: directory of label.npy file
            a: ratio of ids in training set
            b: ratio of ids in training and validation set
        Returns:
            train_ids: list of IDs for training set
            val_ids: list of IDs for validation set
            test_ids: list of IDs for test set
        """
        data_list = np.load(label_path)
        hc_list = list(data_list[np.where(data_list[:, 0] == 0)][:, 1])  # healthy IDs
        my_list = list(
            data_list[np.where(data_list[:, 0] == 1)][:, 1]
        )  # Myocardial infarction IDs

        train_ids = hc_list[: int(a * len(hc_list))] + my_list[: int(a * len(my_list))]
        val_ids = (
            hc_list[int(a * len(hc_list)) : int(b * len(hc_list))]
            + my_list[int(a * len(my_list)) : int(b * len(my_list))]
        )
        test_ids = hc_list[int(b * len(hc_list)) :] + my_list[int(b * len(my_list)) :]

        return train_ids, val_ids, test_ids

    def load_ptb(self, data_path, label_path, flag=None):
        """
        Loads ptb data from npy files in data_path based on flag and ids in label_path
        Args:
            data_path: directory of data files
            label_path: directory of label.npy file
            flag: 'train', 'val', or 'test'
        Returns:
            X: (num_samples, seq_len, feat_dim) np.array of features
            y: (num_samples, ) np.array of labels
        """
        feature_list = []
        label_list = []
        filenames = []
        # The first column is the label; the second column is the patient ID
        subject_label = np.load(label_path)
        for filename in os.listdir(data_path):
            filenames.append(filename)
        filenames = natsorted(filenames)
        if flag == "TRAIN":
            ids = self.train_ids
            print("train ids:", ids)
        elif flag == "VAL":
            ids = self.val_ids
            print("val ids:", ids)
        elif flag == "TEST":
            ids = self.test_ids
            print("test ids:", ids)
        else:
            ids = subject_label[:, 1]
            print("all ids:", ids)

        for j in range(len(filenames)):
            trial_label = subject_label[j]
            path = data_path + filenames[j]
            subject_feature = np.load(path)
            for trial_feature in subject_feature:
                # load data by ids
                if j + 1 in ids:  # id starts from 1, not 0.
                    feature_list.append(trial_feature)
                    label_list.append(trial_label)
        # reshape and shuffle
        X = np.array(feature_list)
        y = np.array(label_list)
        X, y = shuffle(X, y, random_state=42)

        return X, y[:, 0]  # only use the first column (label)

    def __getitem__(self, index):
        return torch.from_numpy(self.X[index]), torch.from_numpy(
            np.asarray(self.y[index])
        )

    def __len__(self):
        return len(self.y)


class PTBXLLoader(Dataset):
    def __init__(self, args, root_path, flag=None):
        self.root_path = root_path
        self.data_path = os.path.join(root_path, "Feature/")
        self.label_path = os.path.join(root_path, "Label/label.npy")

        a, b = 0.6, 0.8

        # list of IDs for training, val, and test sets
        self.train_ids, self.val_ids, self.test_ids = self.load_train_val_test_list(
            self.label_path, a, b
        )

        self.X, self.y = self.load_ptbxl(self.data_path, self.label_path, flag=flag)

        # pre_process
        self.X = normalize_batch_ts(self.X)
        # self.X = bandpass_filter_func(self.X, fs=250, lowcut=0.5, highcut=45)

        self.max_seq_len = self.X.shape[1]

    def load_train_val_test_list(self, label_path, a=0.6, b=0.8):
        """
        Loads IDs for training, validation, and test sets
        Args:
            label_path: directory of label.npy file
            a: ratio of ids in training set
            b: ratio of ids in training and validation set
        Returns:
            train_ids: list of IDs for training set
            val_ids: list of IDs for validation set
            test_ids: list of IDs for test set
        """
        data_list = np.load(label_path)
        no_list = list(
            data_list[np.where(data_list[:, 0] == 0)][:, 1]
        )  # Normal ECG IDs
        mi_list = list(
            data_list[np.where(data_list[:, 0] == 1)][:, 1]
        )  # Myocardial Infarction IDs
        sttc_list = list(
            data_list[np.where(data_list[:, 0] == 2)][:, 1]
        )  # ST/T Change IDs
        cd_list = list(
            data_list[np.where(data_list[:, 0] == 3)][:, 1]
        )  # Conduction Disturbance IDs
        hyp_list = list(
            data_list[np.where(data_list[:, 0] == 4)][:, 1]
        )  # Hypertrophy IDs

        train_ids = (
            no_list[: int(a * len(no_list))]
            + mi_list[: int(a * len(mi_list))]
            + sttc_list[: int(a * len(sttc_list))]
            + cd_list[: int(a * len(cd_list))]
            + hyp_list[: int(a * len(hyp_list))]
        )
        val_ids = (
            no_list[int(a * len(no_list)) : int(b * len(no_list))]
            + mi_list[int(a * len(mi_list)) : int(b * len(mi_list))]
            + sttc_list[int(a * len(sttc_list)) : int(b * len(sttc_list))]
            + cd_list[int(a * len(cd_list)) : int(b * len(cd_list))]
            + hyp_list[int(a * len(hyp_list)) : int(b * len(hyp_list))]
        )
        test_ids = (
            no_list[int(b * len(no_list)) :]
            + mi_list[int(b * len(mi_list)) :]
            + sttc_list[int(b * len(sttc_list)) :]
            + cd_list[int(b * len(cd_list)) :]
            + hyp_list[int(b * len(hyp_list)) :]
        )

        return train_ids, val_ids, test_ids

    def load_ptbxl(self, data_path, label_path, flag=None):
        """
        Loads ptb-xl data from npy files in data_path based on flag and ids in label_path
        Args:
            data_path: directory of data files
            label_path: directory of label.npy file
            flag: 'train', 'val', or 'test'
        Returns:
            X: (num_samples, seq_len, feat_dim) np.array of features
            y: (num_samples, ) np.array of labels
        """
        feature_list = []
        label_list = []
        filenames = []
        # The first column is the label; the second column is the patient ID
        subject_label = np.load(label_path)
        for filename in os.listdir(data_path):
            filenames.append(filename)
        filenames = natsorted(filenames)
        if flag == "TRAIN":
            ids = self.train_ids
            print("train ids:", ids)
        elif flag == "VAL":
            ids = self.val_ids
            print("val ids:", ids)
        elif flag == "TEST":
            ids = self.test_ids
            print("test ids:", ids)
        else:
            ids = subject_label[:, 1]
            print("all ids:", ids)

        for j in range(len(filenames)):
            trial_label = subject_label[j]
            path = data_path + filenames[j]
            subject_feature = np.load(path)
            for trial_feature in subject_feature:
                # load data by ids
                if j + 1 in ids:  # id starts from 1, not 0.
                    feature_list.append(trial_feature)
                    label_list.append(trial_label)
        # reshape and shuffle
        X = np.array(feature_list)
        y = np.array(label_list)
        X, y = shuffle(X, y, random_state=42)

        return X, y[:, 0]  # only use the first column (label)

    def __getitem__(self, index):
        return torch.from_numpy(self.X[index]), torch.from_numpy(
            np.asarray(self.y[index])
        )

    def __len__(self):
        return len(self.y)



class FLAAPLoader(Dataset):
    def __init__(self, args, root_path, flag=None):
        self.root_path = root_path
        self.data_path = os.path.join(root_path, 'Feature/feature.npy')
        self.label_path = os.path.join(root_path, 'Label/label.npy')

        self.X, self.y = self.load_flaap_dependent(self.data_path, self.label_path, flag=flag)

        # pre_process
        self.X = normalize_batch_ts(self.X)

        self.max_seq_len = self.X.shape[1]

    def load_flaap_dependent(self, data_path, label_path, flag=None):
        '''
        Loads fl-aap data from npy files in data_path based on flag and ids in label_path
        Args:
            data_path: directory of data files
            label_path: directory of label.npy file
            flag: 'train', 'val', or 'test'
        Returns:
            X: (num_samples, seq_len, feat_dim) np.array of features
            y: (num_samples, ) np.array of labels
        '''
        X_train = np.load(data_path)
        y_train = np.load(label_path)
        # print(X_train.shape, y_train.shape)

        # 60 : 20 : 20
        X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X_train, y_train, test_size=0.25, random_state=42)

        if flag == 'TRAIN':
            return X_train, y_train
        elif flag == 'VAL':
            return X_val, y_val
        elif flag == 'TEST':
            return X_test, y_test
        else:
            raise Exception('flag must be TRAIN, VAL, or TEST')

    def __getitem__(self, index):
        return torch.from_numpy(self.X[index]), \
            torch.from_numpy(np.asarray(self.y[index]))

    def __len__(self):
        return len(self.y)


class UCIHARLoader(Dataset):
    def __init__(self, args, root_path, flag=None):
        self.root_path = root_path
        self.data_path = os.path.join(root_path, 'Feature/feature.npy')
        self.label_path = os.path.join(root_path, 'Label/label.npy')

        self.X, self.y = self.load_har_dependent(self.data_path, self.label_path, flag=flag)

        # pre_process
        self.X = normalize_batch_ts(self.X)

        self.max_seq_len = self.X.shape[1]

    def load_har_dependent(self, data_path, label_path, flag=None):
        '''
        Loads fl-aap data from npy files in data_path based on flag and ids in label_path
        Args:
            data_path: directory of data files
            label_path: directory of label.npy file
            flag: 'train', 'val', or 'test'
        Returns:
            X: (num_samples, seq_len, feat_dim) np.array of features
            y: (num_samples, ) np.array of labels
        '''
        X_train = np.load(data_path)
        y_train = np.load(label_path)
        # print(X_train.shape, y_train.shape)

        X_test = X_train[-2947:]
        y_test = y_train[-2947:]

        X_train, X_val, y_train, y_val = train_test_split(X_train[:-2947], y_train[:-2947], test_size=0.2, random_state=42)
        # X_train, X_test, y_train, y_test = train_test_split(X_train, y_train, test_size=0.25, random_state=42)

        if flag == 'TRAIN':
            return X_train, y_train
        elif flag == 'VAL':
            return X_val, y_val
        elif flag == 'TEST':
            return X_test, y_test
        else:
            raise Exception('flag must be TRAIN, VAL, or TEST')

    def __getitem__(self, index):
        return torch.from_numpy(self.X[index]), \
            torch.from_numpy(np.asarray(self.y[index]))

    def __len__(self):
        return len(self.y)


# ============================================================================
# 数据处理和验证工具（从data_enhancement.py迁移）
# ============================================================================

# DataEnhancer 已移动到 processing.py 模块


# SampleEEGDataset 和 create_sample_data 已移动到 utils.py 模块


# 数据统计分析函数已移动到 utils.py 模块


# 数据分析函数已移动到 utils.py 模块

def _analyze_eeg_signal_quality(eeg_data):
    """
    分析EEG信号质量

    Args:
        eeg_data: EEG数据 (batch_size, num_channels, time_steps)

    Returns:
        dict: 信号质量分析结果
    """
    if len(eeg_data.shape) != 3:
        raise ValueError(f"EEG数据应为3维数组，当前为{len(eeg_data.shape)}维")

    batch_size, num_channels, time_steps = eeg_data.shape

    # 基础统计
    signal_mean = np.mean(eeg_data)
    signal_std = np.std(eeg_data)
    signal_min = np.min(eeg_data)
    signal_max = np.max(eeg_data)

    # 信号范围分析
    signal_range = signal_max - signal_min

    # 检测异常值
    q75, q25 = np.percentile(eeg_data, [75, 25])
    iqr = q75 - q25
    outlier_threshold_low = q25 - 1.5 * iqr
    outlier_threshold_high = q75 + 1.5 * iqr

    outliers = np.sum((eeg_data < outlier_threshold_low) |
                     (eeg_data > outlier_threshold_high))
    outlier_percentage = outliers / eeg_data.size * 100

    # 通道间相关性分析
    channel_correlations = []
    for batch_idx in range(min(batch_size, 5)):  # 只分析前5个样本
        batch_data = eeg_data[batch_idx]  # (num_channels, time_steps)
        corr_matrix = np.corrcoef(batch_data)
        # 取上三角部分（不包括对角线）
        upper_tri_indices = np.triu_indices_from(corr_matrix, k=1)
        correlations = corr_matrix[upper_tri_indices]
        channel_correlations.extend(correlations)

    avg_correlation = np.mean(channel_correlations)
    max_correlation = np.max(channel_correlations)

    # 频域分析（简化版）
    # 计算每个通道的能量
    channel_energies = np.mean(np.square(eeg_data), axis=2)  # (batch_size, num_channels)
    avg_channel_energy = np.mean(channel_energies)
    channel_energy_std = np.std(channel_energies)

    # 信号质量评估
    quality_score = 100.0
    quality_issues = []

    # 检查信号范围
    if signal_range > 500 or signal_range < 1:
        quality_score -= 20
        quality_issues.append(f"信号范围异常: {signal_range:.2f}")

    # 检查异常值比例
    if outlier_percentage > 5:
        quality_score -= 15
        quality_issues.append(f"异常值过多: {outlier_percentage:.1f}%")

    # 检查通道相关性
    if avg_correlation > 0.9:
        quality_score -= 10
        quality_issues.append(f"通道相关性过高: {avg_correlation:.3f}")
    elif avg_correlation < 0.1:
        quality_score -= 10
        quality_issues.append(f"通道相关性过低: {avg_correlation:.3f}")

    # 检查能量分布
    if channel_energy_std / avg_channel_energy > 2.0:
        quality_score -= 10
        quality_issues.append("通道能量分布不均")

    quality_score = max(0, quality_score)

    return {
        'basic_stats': {
            'mean': signal_mean,
            'std': signal_std,
            'min': signal_min,
            'max': signal_max,
            'range': signal_range
        },
        'outlier_analysis': {
            'outlier_count': int(outliers),
            'outlier_percentage': outlier_percentage,
            'q25': q25,
            'q75': q75,
            'iqr': iqr
        },
        'correlation_analysis': {
            'avg_channel_correlation': avg_correlation,
            'max_channel_correlation': max_correlation,
            'correlation_count': len(channel_correlations)
        },
        'energy_analysis': {
            'avg_channel_energy': avg_channel_energy,
            'channel_energy_std': channel_energy_std,
            'energy_cv': channel_energy_std / avg_channel_energy
        },
        'quality_assessment': {
            'quality_score': quality_score,
            'quality_grade': get_quality_grade(quality_score),
            'issues': quality_issues
        },
        'data_shape': {
            'batch_size': batch_size,
            'num_channels': num_channels,
            'time_steps': time_steps,
            'total_points': eeg_data.size
        }
    }


def get_quality_grade(score):
    """根据质量分数获取等级"""
    if score >= 90:
        return "优秀"
    elif score >= 80:
        return "良好"
    elif score >= 70:
        return "一般"
    elif score >= 60:
        return "较差"
    else:
        return "很差"


def normalize_eeg_data(eeg_data, method='zscore', axis=-1):
    """
    标准化EEG数据

    Args:
        eeg_data: EEG数据
        method: 标准化方法 ('zscore', 'minmax', 'robust')
        axis: 标准化轴

    Returns:
        标准化后的数据
    """
    if method == 'zscore':
        mean = np.mean(eeg_data, axis=axis, keepdims=True)
        std = np.std(eeg_data, axis=axis, keepdims=True)
        std = np.where(std == 0, 1, std)  # 避免除零
        return (eeg_data - mean) / std

    elif method == 'minmax':
        min_val = np.min(eeg_data, axis=axis, keepdims=True)
        max_val = np.max(eeg_data, axis=axis, keepdims=True)
        range_val = max_val - min_val
        range_val = np.where(range_val == 0, 1, range_val)
        return (eeg_data - min_val) / range_val

    elif method == 'robust':
        median = np.median(eeg_data, axis=axis, keepdims=True)
        mad = np.median(np.abs(eeg_data - median), axis=axis, keepdims=True)
        mad = np.where(mad == 0, 1, mad)
        return (eeg_data - median) / (1.4826 * mad)

    else:
        raise ValueError(f"未知的标准化方法: {method}")


def print_data_summary(eeg_data, labels, title="数据摘要"):
    """打印数据摘要信息"""
    print(f"\n📊 === {title} ===")

    # 基础信息
    print(f"数据形状: {eeg_data.shape}")
    print(f"数据类型: {eeg_data.dtype}")
    print(f"标签形状: {labels.shape}")
    print(f"标签类型: {labels.dtype}")

    # 类别统计
    class_stats = calculate_class_statistics(labels)
    print(f"\n🏷️ 类别统计:")
    for class_id, count in class_stats['class_counts'].items():
        percentage = class_stats['class_percentages'][class_id]
        class_name = "癫痫" if class_id == 1 else "正常"
        print(f"   {class_name}(ID={class_id}): {count}个样本 ({percentage:.1f}%)")

    print(f"   类别平衡比: {class_stats['imbalance_ratio']:.2f}")
    print(f"   数据平衡: {'是' if class_stats['is_balanced'] else '否'}")

    # 信号质量分析
    print(f"\n🔍 信号质量分析:")
    quality_info = analyze_eeg_signal_quality(eeg_data)

    basic_stats = quality_info['basic_stats']
    print(f"   信号范围: [{basic_stats['min']:.3f}, {basic_stats['max']:.3f}]")
    print(f"   信号均值: {basic_stats['mean']:.3f}")
    print(f"   信号标准差: {basic_stats['std']:.3f}")

    quality_assessment = quality_info['quality_assessment']
    print(f"   质量分数: {quality_assessment['quality_score']:.1f}")
    print(f"   质量等级: {quality_assessment['quality_grade']}")

    if quality_assessment['issues']:
        print(f"   质量问题: {', '.join(quality_assessment['issues'])}")
    else:
        print(f"   质量问题: 无")

    print("=" * 40)


# DataArgs 和 DataLoaderManager 已移动到 manager.py 模块
# 请使用: from .manager import DataArgs, DataLoaderManager


# EPIAugmentedLoader 已移动到 epi_loader.py 模块
# 请使用: from .epi_loader import EPIAugmentedLoader
