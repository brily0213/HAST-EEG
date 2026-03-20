from .data_loader import (
    APAVALoader,
    ADFTDLoader,
    DependentLoader,
    TDBRAINLoader,
    PTBLoader,
    PTBXLLoader,
    FLAAPLoader,
    UCIHARLoader,
    EPILoader,
    EPI2Loader,  # 新增EPI2增强型数据加载器
    EPIAugmentedLoader,  # 新增：EPI数据增强版本
    EPI2AugmentedLoader,  # 新增：EPI2数据增强版本
    custom_collate_fn,  # 导入自定义collate函数
    # EPIEnhancedLoader已删除，使用内联数据增强模式替代
)
# 导入EPI5Loader - 支持原版和懒加载版本
from .epi5_loader import EPI5Loader, EPI5AugmentedLoader
from .epi5_loader_lazy import EPI5LoaderLazy, EPI5AugmentedLoaderLazy  # 🚀 懒加载版本
from torch.utils.data import DataLoader
import os

# 🚀 配置：是否使用懒加载版本（推荐）
USE_LAZY_LOADING = True  # True=懒加载（快速启动，低内存），False=预加载（慢启动，高内存）

# 根据配置选择EPI5Loader版本
if USE_LAZY_LOADING:
    print("🚀 使用EPI5懒加载模式（Lazy Loading）- 快速启动，低内存占用")
    _EPI5_Loader = EPI5LoaderLazy
    _EPI5_AugmentedLoader = EPI5AugmentedLoaderLazy
else:
    print("⚠️  使用EPI5预加载模式（Eager Loading）- 慢启动，高内存占用")
    _EPI5_Loader = EPI5Loader
    _EPI5_AugmentedLoader = EPI5AugmentedLoader

data_dict = {
    # Subject-Dependent setup
    "ADFTD-Dependent": DependentLoader,  # dataset ADFTD with subject-dependent setup

    # Subject-Independent setup
    "APAVA": APAVALoader,  # dataset APAVA
    "TDBRAIN": TDBRAINLoader,  # dataset TDBRAIN
    "ADFTD": ADFTDLoader,  # dataset ADFTD
    "PTB": PTBLoader,  # dataset PTB
    "PTB-XL": PTBXLLoader,  # dataset PTB-XL
    "FLAAP": FLAAPLoader,  # dataset FLAAP
    "UCI-HAR": UCIHARLoader,  # dataset HAR
    "EPI": EPILoader,  # dataset EPI for epilepsy diagnosis
    "EPI2": EPI2Loader,  # dataset EPI2 增强型癫痫诊断数据集（支持采样比例、特征缩放、多模态）
    "EPI5": _EPI5_Loader,  # dataset EPI5 多模态数据集(EEG + 视频特征) - 🚀 支持懒加载

    # 数据增强版本 (使用内联增强模式)
    "EPIAugmented": EPIAugmentedLoader,  # EPI + 数据增强
    "EPI2Augmented": EPI2AugmentedLoader,  # EPI2 + 数据增强
    "EPI5Augmented": _EPI5_AugmentedLoader,  # EPI5 + 数据增强 (多模态) - 🚀 支持懒加载
}


def data_provider(args, flag, model_type=None):
    # 在函数内部导入，避免循环导入
    from .uea import collate_fn

    # 检查是否需要使用支持文件名的collate函数
    use_name_collate = hasattr(args, 'data') and args.data in [
        'EPI', 'EPI2', 'EPI5', 'EPILoader', 'EPI2Loader', 'EPI5Loader',
        'EPIAugmented', 'EPI2Augmented', 'EPI5Augmented'
    ]

    Data = data_dict[args.data]
    timeenc = 0 if args.embed != "timeF" else 1

    if flag == "test":
        shuffle_flag = False
        drop_last = True
        if args.task_name == "classification":
            batch_size = args.batch_size
        else:
            batch_size = 1  # bsz=1 for evaluation
        freq = args.freq
    else:
        shuffle_flag = True
        drop_last = True
        batch_size = args.batch_size  # bsz for train and valid
        freq = args.freq

    if args.task_name == "classification":
        drop_last = False

        # 🔧 EPI5数据集需要特殊处理 - 使用JSON文件路径
        if args.data in ['EPI5', 'EPI5Augmented']:
            # 确定JSON数据集文件路径
            if hasattr(args, 'dataset_json_path') and args.dataset_json_path:
                dataset_json_path = args.dataset_json_path
            else:
                # 默认在数据目录下查找dataset.json文件
                dataset_json_path = os.path.join(args.root_path, "dataset.json")

            print(f"🔄 使用EPI5Loader（多模态），JSON数据集路径: {dataset_json_path}")

            data_set = Data(
                args=args,
                dataset_json_path=dataset_json_path,
                flag=flag,
            )
        else:
            # 其他数据集使用标准参数
            data_set = Data(
                root_path=args.root_path,
                args=args,
                flag=flag,
            )

        # 🔧 针对EPI数据集使用支持文件名的collate函数
        if use_name_collate:
            print(f"📝 使用支持文件名的collate函数处理{args.data}数据集")
            data_loader = DataLoader(
                data_set,
                batch_size=batch_size,
                shuffle=shuffle_flag,
                num_workers=args.num_workers,
                drop_last=drop_last,
                collate_fn=custom_collate_fn  # 使用自定义collate函数，正确处理字符串
            )
        else:
            # 使用标准collate函数
            data_loader = DataLoader(
                data_set,
                batch_size=batch_size,
                shuffle=shuffle_flag,
                num_workers=args.num_workers,
                drop_last=drop_last,
                collate_fn=lambda x: collate_fn(
                    x, max_len=args.seq_len, model_type=model_type
                ),  # 传递模型类型参数
            )
        return data_set, data_loader
    else:
        if args.data == "m4":
            drop_last = False
        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            timeenc=timeenc,
            freq=freq,
            seasonal_patterns=args.seasonal_patterns,
        )
        print(flag, len(data_set))
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last,
        )
        return data_set, data_loader
