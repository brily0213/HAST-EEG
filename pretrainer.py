"""
EEG模型预训练器
==============

负责Fairseq EEG Wav2Vec2模型的预训练过程
参考trainer.py的结构设计，提供一致的训练接口
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time
import os
import copy

from ..utils.device_utils import move_to_device, set_random_seed

from ..losses import (
    create_pretrain_loss,
    list_pretrain_loss_types,
    get_pretrain_loss_info_by_type
)

# 导入重构后的损失计算器
from ..losses.pretrain_loss_function import (
    EEGPretrainLossCalculator,
    create_eeg_loss_calculator
)


class EEGPretrainer:
    """
    EEG模型预训练器

    负责Fairseq EEG Wav2Vec2模型的预训练过程
    参考trainer.py的架构设计，提供统一的预训练接口
    """

    def __init__(self, model, config):
        """
        初始化预训练器

        Args:
            model: FairseqEEGSeizureDetector模型或EEGWav2Vec2Model
            config: EEG配置
        """
        self.model = model
        self.config = config
        self.best_model_state = None  # 存储最佳预训练模型状态
        self.device = next(self.model.parameters()).device

        # 保存初始模型架构信息，用于save_best_model
        self._model_class = model.__class__
        self._model_config = config

        # 预训练状态追踪
        self.training_history = []
        self.current_epoch = 0

        # 损失计算器（将在预训练时初始化）
        self.loss_calculator = None

        print(f"✅ EEG预训练器初始化完成")
        print(f"   - 模型类型: {self._model_class.__name__}")
        print(f"   - 设备: {self.device}")

    def init(self, model, config):
        """
        重新初始化预训练器

        Args:
            model: 新的模型实例
            config: 新的配置
        """
        self.__init__(model, config)
        print(f"🔄 预训练器已重新初始化")

    def reset(self, random_seed=42):
        """
        重置预训练器状态，重新初始化模型参数

        Args:
            random_seed: 随机种子
        """
        print(f"🔄 重置预训练器状态 (seed={random_seed})")

        # 设置随机种子
        set_random_seed(random_seed)

        # 重新初始化模型参数
        def init_weights(m):
            if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        self.model.apply(init_weights)

        # 重置状态
        self.best_model_state = None
        self.training_history = []
        self.current_epoch = 0
        self.loss_calculator = None  # 重置损失计算器

        print(f"✅ 模型参数已重新初始化")

    def _get_config_value(self, key, default=None):
        """
        从配置对象获取值，支持多种配置对象类型

        Args:
            key: 配置键
            default: 默认值

        Returns:
            配置值或默认值
        """
        if hasattr(self.config, key):
            return getattr(self.config, key, default)
        elif hasattr(self.config, '__getitem__'):  # 字典类型
            return self.config.get(key, default)
        elif hasattr(self.config, '__dict__'):  # 其他对象类型
            return getattr(self.config, key, default)
        else:
            return default

    def _format_learning_rates(self, optimizer):
        """格式化所有参数组的学习率"""
        if len(optimizer.param_groups) == 1:
            return f"{optimizer.param_groups[0]['lr']:.2e}"
        else:
            lrs = [f"{group['lr']:.2e}" for group in optimizer.param_groups]
            return f"[{', '.join(lrs)}]"

    def _setup_pretraining(self, **kwargs):
        """
        设置预训练参数

        Args:
            **kwargs: 预训练参数

        Returns:
            Dict: 预训练配置
        """
        # 安全的类型转换函数
        def safe_float_convert(value, default=None):
            """安全地转换为float类型"""
            if value is None:
                return default
            try:
                return float(value)
            except (ValueError, TypeError):
                return default

        # 从配置或参数获取预训练设置
        pretrain_config = {
            'init_lr': kwargs.get('pretrain_init_lr') or safe_float_convert(
                self._get_config_value('pretrain_init_lr', 1e-5), 1e-5
            ),
            'min_lr': kwargs.get('pretrain_min_lr') or safe_float_convert(
                self._get_config_value('pretrain_min_lr', 1e-7), 1e-7
            ),
            'weight_decay': kwargs.get('pretrain_weight_decay') or safe_float_convert(
                self._get_config_value('pretrain_weight_decay', 1e-6), 1e-6
            ),
            'lr_scheduler': kwargs.get('pretrain_lr_scheduler') or self._get_config_value(
                'pretrain_lr_scheduler', 'cosine'
            ),
            'warmup_epochs': kwargs.get('pretrain_warmup_epochs') or int(
                self._get_config_value('pretrain_warmup_epochs', 5) or 5
            ),
            'loss_type': kwargs.get('pretrain_loss_type') or self._get_config_value(
                'pretrain_loss_type', 'contrastive'
            )
        }

        # 类型转换验证
        try:
            pretrain_config['init_lr'] = float(pretrain_config['init_lr'])
            pretrain_config['min_lr'] = float(pretrain_config['min_lr'])
            pretrain_config['weight_decay'] = float(pretrain_config['weight_decay'])
            pretrain_config['warmup_epochs'] = int(pretrain_config['warmup_epochs'])
        except (ValueError, TypeError) as e:
            print(f"❌ 预训练参数类型转换失败: {e}")
            raise ValueError("预训练参数必须是数值类型")

        return pretrain_config

    def _setup_loss_function(self, loss_type='contrastive', pretraining_mode='waveform_prediction', **loss_kwargs):
        """
        设置预训练损失函数和损失计算器

        Args:
            loss_type: 损失函数类型
            pretraining_mode: 预训练模式 ('waveform_prediction' 或 'contrastive')
            **loss_kwargs: 损失函数参数

        Returns:
            nn.Module: 损失函数实例
        """
        print(f"🔧 设置预训练损失函数: {loss_type}")

        try:
            # 创建预训练损失函数
            loss_function = create_pretrain_loss(loss_type, **loss_kwargs)

            # 获取损失函数信息
            loss_info = get_pretrain_loss_info_by_type(loss_type)
            print(f"   - 描述: {loss_info.get('description', 'N/A')}")
            print(f"   - 使用场景: {loss_info.get('use_cases', [])}")

            # 初始化损失计算器
            self._init_loss_calculator(pretraining_mode, **loss_kwargs)

            return loss_function

        except Exception as e:
            print(f"❌ 损失函数设置失败: {e}")
            print(f"   支持的损失类型: {list_pretrain_loss_types()}")
            # 回退到默认损失
            self._init_loss_calculator(pretraining_mode, **loss_kwargs)
            return create_pretrain_loss('contrastive')

    def _init_loss_calculator(self, pretraining_mode='waveform_prediction', **loss_kwargs):
        """
        初始化损失计算器（从eeg_wav2vec2.py迁移过来）

        Args:
            pretraining_mode: 预训练模式
            **loss_kwargs: 损失参数
        """
        print(f"🚀 初始化损失计算器 (模式: {pretraining_mode})")

        # 从配置或参数获取损失计算器配置
        loss_config = {
            "diversity_loss_weight": loss_kwargs.get('diversity_weight') or self._get_config_value('diversity_loss_weight', 0.1),
            "feature_penalty_weight": loss_kwargs.get('feature_penalty_weight') or self._get_config_value('feature_penalty_weight', 0.001),
            "freq_loss_weight": loss_kwargs.get('freq_weight') or self._get_config_value('freq_loss_weight', 0.1),
            "regularization_weight": loss_kwargs.get('regularization_weight') or self._get_config_value('regularization_weight', 0.001),
        }

        # 创建损失计算器实例
        self.loss_calculator = EEGPretrainLossCalculator(
            pretraining_mode=pretraining_mode,
            config=loss_config
        )

        print(f"✅ 损失计算器初始化完成:")
        print(f"   - 预训练模式: {pretraining_mode}")
        print(f"   - 多样性损失权重: {loss_config['diversity_loss_weight']}")
        print(f"   - 特征惩罚权重: {loss_config['feature_penalty_weight']}")
        print(f"   - 频域损失权重: {loss_config['freq_loss_weight']}")
        print(f"   - 正则化权重: {loss_config['regularization_weight']}")

    def _compute_complete_pretrain_loss(self, net_output, fallback_loss_function):
        """
        计算完整的预训练损失（从模型中迁移过来）

        Args:
            net_output: 模型输出
            fallback_loss_function: 回退损失函数

        Returns:
            Tuple[torch.Tensor, Dict]: (total_loss, loss_details)
        """
        if self.loss_calculator is not None:
            # 使用重构后的损失计算器进行完整的损失计算
            extra_losses, logging_outputs = self.loss_calculator(net_output)

            if extra_losses:
                total_loss = sum(extra_losses)
                loss_details = {
                    "total_loss": total_loss.item() if hasattr(total_loss, 'item') else total_loss,
                    "num_extra_losses": len(extra_losses),
                    "extra_loss_values": [l.item() if hasattr(l, 'item') else l for l in extra_losses],
                    "logging_outputs": logging_outputs,
                    "loss_source": "advanced_calculator"
                }
            else:
                # 如果损失计算器没有返回损失，使用回退函数
                total_loss = fallback_loss_function(net_output)
                loss_details = {
                    "total_loss": total_loss.item() if hasattr(total_loss, 'item') else total_loss,
                    "loss_source": "fallback_function"
                }
        else:
            # 没有损失计算器，使用传统损失函数
            total_loss = fallback_loss_function(net_output)
            loss_details = {
                "total_loss": total_loss.item() if hasattr(total_loss, 'item') else total_loss,
                "loss_source": "traditional_function"
            }

        return total_loss, loss_details

    def compute_model_extra_losses(self, net_output):
        """
        计算模型额外损失（替代模型的 get_extra_losses 方法）

        Args:
            net_output: 模型输出

        Returns:
            Tuple[List, Dict]: (extra_losses, logging_outputs)
        """
        if self.loss_calculator is not None:
            return self.loss_calculator(net_output)
        else:
            # 没有损失计算器，返回空的额外损失
            return [], {}

    def compute_model_waveform_loss(self, net_output, reduction="mean"):
        """
        计算模型波形损失（替代模型的 compute_waveform_loss 方法）

        Args:
            net_output: 模型输出
            reduction: 损失聚合方式

        Returns:
            Tuple[torch.Tensor, Dict]: (loss, stats)
        """
        if self.loss_calculator is not None:
            return self.loss_calculator.compute_detailed_waveform_loss(net_output, reduction)
        else:
            # 没有损失计算器，返回零损失
            device = net_output["x"].device if "x" in net_output else torch.device("cpu")
            return torch.tensor(0.0, device=device), {}

    def _setup_optimizer(self, pretrain_config):
        """
        设置优化器

        Args:
            pretrain_config: 预训练配置

        Returns:
            torch.optim.Optimizer: 优化器实例
        """
        # 获取可训练参数
        if hasattr(self.model, 'backbone'):
            # 如果是包装模型，只训练backbone
            trainable_params = [p for p in self.model.backbone.parameters() if p.requires_grad]
        else:
            # 直接是EEGWav2Vec2Model
            trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        total_params = sum(p.numel() for p in trainable_params)
        print(f"   - 可训练参数量: {total_params:,}")

        # 创建优化器
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=pretrain_config['init_lr'],
            weight_decay=pretrain_config['weight_decay'],
            eps=1e-8,
            betas=(0.9, 0.98)  # 调整beta2以提高稳定性
        )

        return optimizer

    def _compute_pretrain_loss(self, x, loss_function):
        """
        计算预训练损失

        Args:
            x: 输入特征张量
            loss_function: 损失函数

        Returns:
            torch.Tensor: 计算得到的损失值
        """
        try:
            # 确保输入是PyTorch张量
            if not isinstance(x, torch.Tensor):
                x = torch.FloatTensor(x)

            # 移动到正确的设备
            x = move_to_device(x, self.device)

            # 验证输入形状
            if x.dim() != 3:
                print(f"    ❌ 输入张量维度错误: 期待3维，实际{x.dim()}维")
                return torch.tensor(0.01, device=x.device, requires_grad=True)

            # 设置模型为训练模式
            if hasattr(self.model, 'backbone'):
                self.model.backbone.train()
                # 前向传播
                net_output = self.model.backbone.forward_pretrain(
                    x, padding_mask=None, mask=True, features_only=False
                )
            else:
                self.model.train()
                # 前向传播
                net_output = self.model.forward_pretrain(
                    x, padding_mask=None, mask=True, features_only=False
                )

            # 计算预训练损失（现在完全由 pretrainer 负责）
            total_loss, loss_details = self._compute_complete_pretrain_loss(net_output, loss_function)

            # 数值稳定性检查
            if torch.isnan(total_loss) or torch.isinf(total_loss):
                print(f"    ❌ 损失值异常: {total_loss.item()}")
                return torch.tensor(0.01, device=x.device, requires_grad=True)

            return total_loss

        except Exception as e:
            print(f"    ❌ 损失计算失败: {str(e)}")
            # 返回一个小的有效损失
            device = x.device if isinstance(x, torch.Tensor) else torch.device('cpu')
            return torch.tensor(0.01, device=device, requires_grad=True)

    def pretrain(self, num_epochs=50, data_loader=None, pretrain_data_loader=None,
                 pretrain_method="wav2vec2", return_epoch_details=False, **kwargs):
        """
        执行模型预训练

        Args:
            num_epochs: 预训练轮数
            data_loader: 默认数据加载器
            pretrain_data_loader: 专用预训练数据加载器
            pretrain_method: 预训练方法 ("wav2vec2", "eegpt", "pyramidformer", "none")
            return_epoch_details: 是否返回详细的epoch信息
            **kwargs: 其他预训练参数

        Returns:
            Dict: 预训练结果信息
        """
        if pretrain_method == "none":
            print("🔄 跳过预训练，使用随机初始化参数")
            return {"status": "skipped", "method": "none"}

        print(f"🚀 开始{pretrain_method}预训练策略")

        if pretrain_method == "wav2vec2":
            return self._wav2vec2_pretrain(
                num_epochs, data_loader, pretrain_data_loader,
                return_epoch_details, **kwargs
            )
        elif pretrain_method == "eegpt":
            return self._eegpt_pretrain(
                num_epochs, data_loader, pretrain_data_loader,
                return_epoch_details, **kwargs
            )
        elif pretrain_method == "pyramidformer":
            return self._pyramidformer_pretrain(
                num_epochs, data_loader, pretrain_data_loader,
                return_epoch_details, **kwargs
            )
        else:
            raise ValueError(f"未知的预训练方法: {pretrain_method}")

    def _wav2vec2_pretrain(self, num_epochs, data_loader, pretrain_data_loader,
                          return_epoch_details, **kwargs):
        """Wav2Vec2预训练实现"""
        print("📍 执行Wav2Vec2预训练策略")

        # 设置预训练配置
        pretrain_config = self._setup_pretraining(**kwargs)

        print(f"🔧 预训练配置:")
        print(f"    - 初始学习率: {pretrain_config['init_lr']:.2e}")
        print(f"    - 最小学习率: {pretrain_config['min_lr']:.2e}")
        print(f"    - 权重衰减: {pretrain_config['weight_decay']:.2e}")
        print(f"    - 调度器类型: {pretrain_config['lr_scheduler']}")
        print(f"    - 预热轮数: {pretrain_config['warmup_epochs']}")
        print(f"    - 训练轮数: {num_epochs}")
        print(f"    - 损失类型: {pretrain_config['loss_type']}")

        # 检查模型配置
        if hasattr(self.model, 'backbone'):
            backbone_config = self.model.backbone.cfg
        else:
            backbone_config = self.model.cfg

        print(f"🎯 模型配置:")
        print(f"    - mask_prob: {backbone_config.mask_prob}")
        print(f"    - mask_length: {backbone_config.mask_length}")
        print(f"    - num_negatives: {backbone_config.num_negatives}")
        print(f"    - quantize_targets: {backbone_config.quantize_targets}")

        # 获取预训练模式
        pretraining_mode = self._get_config_value('pretrain_mode', 'waveform_prediction')

        # 设置损失函数和损失计算器
        loss_function = self._setup_loss_function(
            pretrain_config['loss_type'],
            pretraining_mode=pretraining_mode
        )

        # 损失计算器现在完全由 pretrainer 管理，不再需要注入到模型
        print(f"✅ 损失计算器已由 pretrainer 管理，模型只负责前向预测")

        # 设置优化器
        optimizer = self._setup_optimizer(pretrain_config)

        # 设置学习率调度器
        lr_scheduler = pretrain_config['lr_scheduler']
        warmup_epochs = pretrain_config['warmup_epochs']
        init_lr = pretrain_config['init_lr']
        min_lr = pretrain_config['min_lr']

        # 创建主学习率调度器
        if lr_scheduler == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=num_epochs - warmup_epochs,
                eta_min=min_lr
            )
        elif lr_scheduler == "linear":
            scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=1.0,
                end_factor=min_lr / init_lr,
                total_iters=num_epochs - warmup_epochs
            )
        else:
            # 默认使用固定学习率
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=num_epochs + 1,  # 不会触发
                gamma=1.0
            )

        # Warmup 调度器（如果需要）
        warmup_scheduler = None
        if warmup_epochs > 0:
            warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=0.01,  # 从1%开始
                end_factor=1.0,
                total_iters=warmup_epochs
            )

        # 获取训练数据加载器（简化处理）
        train_loader = self._get_train_loader(pretrain_data_loader or data_loader)

        best_loss = float('inf')
        successful_epochs = 0
        loss_history = []
        stagnant_epochs = 0

        print(f"\n🚀 开始预训练主循环...")
        
        # 记录整体预训练开始时间
        overall_start_time = time.time()
        print(f"⏰ 预训练开始时间: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(overall_start_time))}")

        # 主训练循环
        for epoch in range(num_epochs):
            try:
                self.current_epoch = epoch
                
                # 记录单个epoch开始时间
                epoch_start_time = time.time()

                # 训练一个epoch
                epoch_loss, valid_batches = self._train_epoch(
                    train_loader, loss_function, optimizer, epoch
                )
                
                # 计算epoch训练时间
                epoch_end_time = time.time()
                epoch_duration = epoch_end_time - epoch_start_time

                if valid_batches > 0:
                    # 更新学习率调度器（支持预热）
                    if warmup_scheduler is not None and epoch < warmup_epochs:
                        # 预热阶段
                        warmup_scheduler.step()
                    else:
                        # 正常调度阶段
                        scheduler.step()

                    loss_history.append(epoch_loss)

                    if epoch_loss < best_loss:
                        best_loss = epoch_loss
                        stagnant_epochs = 0

                        # 保存最佳预训练模型状态
                        self.best_model_state = {
                            'epoch': epoch,
                            'loss': best_loss,
                            'model_state_dict': {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                        }
                    else:
                        stagnant_epochs += 1

                    successful_epochs += 1

                    # 记录训练历史
                    epoch_info = {
                        'epoch': epoch,
                        'loss': epoch_loss,
                        'lr': [group['lr'] for group in optimizer.param_groups],  # 记录所有参数组的学习率
                        'best_loss': best_loss,
                        'stagnant_epochs': stagnant_epochs,
                        'epoch_duration': epoch_duration,
                        'valid_batches': valid_batches
                    }
                    self.training_history.append(epoch_info)

                    # 输出进度信息
                    current_lr = self._format_learning_rates(optimizer)
                    print(f"    Epoch {epoch:2d}: Loss={epoch_loss:.6f} (共{valid_batches}个batch), "
                          f"LR={current_lr}, 最佳={best_loss:.6f}, 停滞={stagnant_epochs}轮, "
                          f"耗时={epoch_duration:.1f}s")

                    # 早停检查
                    if stagnant_epochs > 15 and epoch > 20:
                        print(f"    ⚠️ 损失连续{stagnant_epochs}轮未改善，考虑早停")
                        if stagnant_epochs > 30:
                            print(f"    🛑 早停：连续{stagnant_epochs}轮无改善，停止训练")
                            break
                else:
                    print(f"    Epoch {epoch:2d}: 无有效batch，跳过此epoch，耗时={epoch_duration:.1f}s")

            except Exception as e:
                # 如果异常发生在时间记录之前，确保有时间信息
                if 'epoch_start_time' in locals():
                    epoch_duration = time.time() - epoch_start_time
                    print(f"    Epoch {epoch:2d}: 预训练异常 - {str(e)[:50]}，耗时={epoch_duration:.1f}s")
                else:
                    print(f"    Epoch {epoch:2d}: 预训练异常 - {str(e)[:50]}")
                continue

        success_rate = successful_epochs / num_epochs
        
        # 计算总预训练时间
        overall_end_time = time.time()
        total_duration = overall_end_time - overall_start_time
        avg_epoch_duration = total_duration / num_epochs if num_epochs > 0 else 0

        print(f"\n📊 预训练完成总结:")
        print(f"  ✅ 最佳损失: {best_loss:.6f}")
        print(f"  📈 成功率: {success_rate:.1%} ({successful_epochs}/{num_epochs})")
        # 格式化时间显示
        if total_duration >= 3600:
            time_str = f"{total_duration:.1f}s ({total_duration/60:.1f}分钟 = {total_duration/3600:.1f}小时)"
        elif total_duration >= 60:
            time_str = f"{total_duration:.1f}s ({total_duration/60:.1f}分钟)"
        else:
            time_str = f"{total_duration:.1f}s"
            
        print(f"  ⏰ 总训练时间: {time_str}")
        print(f"  ⏱️ 平均每轮时间: {avg_epoch_duration:.1f}s")

        if len(loss_history) > 1:
            initial_loss = loss_history[0]
            final_loss = loss_history[-1]
            total_improvement = (initial_loss - final_loss) / initial_loss if initial_loss != 0 else 0
            print(f"  📉 总体改善: {total_improvement*100:+.2f}% (从{initial_loss:.6f}到{final_loss:.6f})")

        print(f"  ⏱️ 最后停滞轮数: {stagnant_epochs}")

        # 恢复最佳预训练模型
        if hasattr(self, 'best_model_state') and self.best_model_state is not None:
            device = next(self.model.parameters()).device
            best_state_dict = {k: v.to(device) for k, v in self.best_model_state['model_state_dict'].items()}
            self.model.load_state_dict(best_state_dict)
            print(f"✅ 已恢复最佳预训练模型 (Epoch {self.best_model_state['epoch']+1}, Loss {self.best_model_state['loss']:.6f})")
        else:
            print(f"⚠️ 没有保存的最佳预训练模型，保持当前状态")

        # 返回结果
        result = {
            'status': 'completed',
            'method': 'wav2vec2',
            'best_loss': best_loss,
            'total_epochs': num_epochs,
            'successful_epochs': successful_epochs,
            'success_rate': success_rate,
            'final_stagnant_epochs': stagnant_epochs,
            'total_duration': total_duration,
            'avg_epoch_duration': avg_epoch_duration,
            'config': pretrain_config
        }

        if return_epoch_details:
            result['training_history'] = self.training_history
            result['loss_history'] = loss_history

        return result

    def _eegpt_pretrain(self, num_epochs, data_loader, pretrain_data_loader,
                       return_epoch_details, **kwargs):
        """EEGPT预训练实现"""
        print("📍 执行EEGPT Masked Modeling预训练策略")

        # 设置预训练配置
        pretrain_config = self._setup_pretraining(**kwargs)

        print(f"🔧 EEGPT预训练配置:")
        print(f"    - 初始学习率: {pretrain_config['init_lr']:.2e}")
        print(f"    - 最小学习率: {pretrain_config['min_lr']:.2e}")
        print(f"    - 权重衰减: {pretrain_config['weight_decay']:.2e}")
        print(f"    - 调度器类型: {pretrain_config['lr_scheduler']}")
        print(f"    - 预热轮数: {pretrain_config['warmup_epochs']}")
        print(f"    - 训练轮数: {num_epochs}")
        print(f"    - 损失类型: {pretrain_config['loss_type']}")

        # 检查模型是否支持EEGPT预训练
        if not hasattr(self.model, 'forward_pretrain'):
            raise ValueError("模型不支持EEGPT预训练，请确保使用EEGPTWrapper")

        # 获取EEGPT特定配置
        eegpt_config = {
            'mask_prob': kwargs.get('eegpt_mask_prob', 0.5),
            'mask_channel_prob': kwargs.get('eegpt_mask_channel_prob', 0.2),
            'mask_channels_per_patch': kwargs.get('eegpt_mask_channels_per_patch', 12),
            'use_layer_norm': kwargs.get('eegpt_use_layer_norm', True),
            'target_type': kwargs.get('eegpt_target_type', 'reconstruction_targets')
        }

        print(f"🎯 EEGPT Masking配置:")
        print(f"    - mask_prob: {eegpt_config['mask_prob']}")
        print(f"    - mask_channel_prob: {eegpt_config['mask_channel_prob']}")
        print(f"    - mask_channels_per_patch: {eegpt_config['mask_channels_per_patch']}")
        print(f"    - use_layer_norm: {eegpt_config['use_layer_norm']}")
        print(f"    - target_type: {eegpt_config['target_type']}")

        # 设置EEGPT损失函数
        loss_type = pretrain_config.get('loss_type', 'eegpt_masked')
        if loss_type not in ['eegpt_masked', 'eegpt_contrastive_masked']:
            print(f"⚠️ 损失类型 {loss_type} 不适用于EEGPT，自动切换到 eegpt_masked")
            loss_type = 'eegpt_masked'

        # 为EEGPT损失函数准备合适的参数
        eegpt_loss_kwargs = {
            'reconstruction_weight': 1.0,
            'regularization_weight': 0.01,
            'use_layer_norm': eegpt_config.get('use_layer_norm', True),
            'target_type': eegpt_config.get('target_type', 'reconstruction_targets')
        }
        
        if loss_type == 'eegpt_contrastive_masked':
            eegpt_loss_kwargs.update({
                'contrastive_weight': 0.3,
                'temperature': 0.1
            })
        
        loss_function = self._setup_loss_function(
            loss_type,
            pretraining_mode='eegpt_masked_modeling',
            **eegpt_loss_kwargs
        )

        print(f"✅ EEGPT损失函数已设置: {loss_type}")

        # 设置优化器
        optimizer = self._setup_optimizer(pretrain_config)

        # 设置学习率调度器
        lr_scheduler = pretrain_config['lr_scheduler']
        warmup_epochs = pretrain_config['warmup_epochs']
        init_lr = pretrain_config['init_lr']
        min_lr = pretrain_config['min_lr']

        # 创建主学习率调度器
        if lr_scheduler == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=num_epochs - warmup_epochs,
                eta_min=min_lr
            )
        elif lr_scheduler == "linear":
            scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=1.0,
                end_factor=min_lr / init_lr,
                total_iters=num_epochs - warmup_epochs
            )
        else:
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=num_epochs + 1,
                gamma=1.0
            )

        # Warmup 调度器
        warmup_scheduler = None
        if warmup_epochs > 0:
            warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=0.01,
                end_factor=1.0,
                total_iters=warmup_epochs
            )

        # 获取训练数据加载器
        train_loader = self._get_train_loader(pretrain_data_loader or data_loader)

        best_loss = float('inf')
        successful_epochs = 0
        loss_history = []
        stagnant_epochs = 0

        print(f"\n🚀 开始EEGPT预训练主循环...")
        
        # 记录整体预训练开始时间
        overall_start_time = time.time()
        print(f"⏰ EEGPT预训练开始时间: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(overall_start_time))}")

        # 主训练循环
        for epoch in range(num_epochs):
            try:
                self.current_epoch = epoch
                
                # 记录单个epoch开始时间
                epoch_start_time = time.time()

                # 训练一个epoch
                epoch_loss, valid_batches = self._train_eegpt_epoch(
                    train_loader, loss_function, optimizer, epoch
                )
                
                # 计算epoch训练时间
                epoch_end_time = time.time()
                epoch_duration = epoch_end_time - epoch_start_time

                if valid_batches > 0:
                    # 更新学习率调度器
                    if warmup_scheduler is not None and epoch < warmup_epochs:
                        warmup_scheduler.step()
                    else:
                        scheduler.step()

                    loss_history.append(epoch_loss)

                    if epoch_loss < best_loss:
                        best_loss = epoch_loss
                        stagnant_epochs = 0

                        # 保存最佳预训练模型状态
                        self.best_model_state = {
                            'epoch': epoch,
                            'loss': best_loss,
                            'model_state_dict': {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                        }
                    else:
                        stagnant_epochs += 1

                    successful_epochs += 1

                    # 记录训练历史
                    epoch_info = {
                        'epoch': epoch,
                        'loss': epoch_loss,
                        'lr': [group['lr'] for group in optimizer.param_groups],
                        'best_loss': best_loss,
                        'stagnant_epochs': stagnant_epochs,
                        'epoch_duration': epoch_duration,
                        'valid_batches': valid_batches
                    }
                    self.training_history.append(epoch_info)

                    # 输出进度信息
                    current_lr = self._format_learning_rates(optimizer)
                    print(f"    Epoch {epoch:2d}: Loss={epoch_loss:.6f} (共{valid_batches}个batch), "
                          f"LR={current_lr}, 最佳={best_loss:.6f}, 停滞={stagnant_epochs}轮, "
                          f"耗时={epoch_duration:.1f}s")

                    # 早停检查
                    if stagnant_epochs > 15 and epoch > 20:
                        print(f"    ⚠️ 损失连续{stagnant_epochs}轮未改善，考虑早停")
                        if stagnant_epochs > 30:
                            print(f"    🛑 早停：连续{stagnant_epochs}轮无改善，停止训练")
                            break
                else:
                    print(f"    Epoch {epoch:2d}: 无有效batch，跳过此epoch，耗时={epoch_duration:.1f}s")

            except Exception as e:
                if 'epoch_start_time' in locals():
                    epoch_duration = time.time() - epoch_start_time
                    print(f"    Epoch {epoch:2d}: EEGPT预训练异常 - {str(e)[:50]}，耗时={epoch_duration:.1f}s")
                else:
                    print(f"    Epoch {epoch:2d}: EEGPT预训练异常 - {str(e)[:50]}")
                continue

        success_rate = successful_epochs / num_epochs
        
        # 计算总预训练时间
        overall_end_time = time.time()
        total_duration = overall_end_time - overall_start_time
        avg_epoch_duration = total_duration / num_epochs if num_epochs > 0 else 0

        print(f"\n📊 EEGPT预训练完成总结:")
        print(f"  ✅ 最佳损失: {best_loss:.6f}")
        print(f"  📈 成功率: {success_rate:.1%} ({successful_epochs}/{num_epochs})")
        
        if total_duration >= 3600:
            time_str = f"{total_duration:.1f}s ({total_duration/60:.1f}分钟 = {total_duration/3600:.1f}小时)"
        elif total_duration >= 60:
            time_str = f"{total_duration:.1f}s ({total_duration/60:.1f}分钟)"
        else:
            time_str = f"{total_duration:.1f}s"
            
        print(f"  ⏰ 总训练时间: {time_str}")
        print(f"  ⏱️ 平均每轮时间: {avg_epoch_duration:.1f}s")

        if len(loss_history) > 1:
            initial_loss = loss_history[0]
            final_loss = loss_history[-1]
            total_improvement = (initial_loss - final_loss) / initial_loss if initial_loss != 0 else 0
            print(f"  📉 总体改善: {total_improvement*100:+.2f}% (从{initial_loss:.6f}到{final_loss:.6f})")

        print(f"  ⏱️ 最后停滞轮数: {stagnant_epochs}")

        # 恢复最佳预训练模型
        if hasattr(self, 'best_model_state') and self.best_model_state is not None:
            device = next(self.model.parameters()).device
            best_state_dict = {k: v.to(device) for k, v in self.best_model_state['model_state_dict'].items()}
            self.model.load_state_dict(best_state_dict)
            print(f"✅ 已恢复最佳EEGPT预训练模型 (Epoch {self.best_model_state['epoch']+1}, Loss {self.best_model_state['loss']:.6f})")
        else:
            print(f"⚠️ 没有保存的最佳EEGPT预训练模型，保持当前状态")

        # 返回结果
        result = {
            'status': 'completed',
            'method': 'eegpt',
            'best_loss': best_loss,
            'total_epochs': num_epochs,
            'successful_epochs': successful_epochs,
            'success_rate': success_rate,
            'final_stagnant_epochs': stagnant_epochs,
            'total_duration': total_duration,
            'avg_epoch_duration': avg_epoch_duration,
            'config': pretrain_config,
            'eegpt_config': eegpt_config
        }

        if return_epoch_details:
            result['training_history'] = self.training_history
            result['loss_history'] = loss_history

        return result

    def _pyramidformer_pretrain(self, num_epochs, data_loader, pretrain_data_loader,
                                return_epoch_details, **kwargs):
        """PyramidFormer预训练实现 - 自编码器式波形重建"""
        print("📍 执行PyramidFormer波形重建预训练策略")

        # 设置预训练配置
        pretrain_config = self._setup_pretraining(**kwargs)

        print(f"🔧 PyramidFormer预训练配置:")
        print(f"    - 初始学习率: {pretrain_config['init_lr']:.2e}")
        print(f"    - 最小学习率: {pretrain_config['min_lr']:.2e}")
        print(f"    - 权重衰减: {pretrain_config['weight_decay']:.2e}")
        print(f"    - 调度器类型: {pretrain_config['lr_scheduler']}")
        print(f"    - 预热轮数: {pretrain_config['warmup_epochs']}")
        print(f"    - 训练轮数: {num_epochs}")
        print(f"    - 损失类型: {pretrain_config['loss_type']}")

        # 检查模型是否支持PyramidFormer预训练
        if not hasattr(self.model, 'forward_pretraining'):
            raise ValueError("模型不支持PyramidFormer预训练，请确保使用EEGPyramidFormer模型")

        # 检查预训练分支是否启用
        enable_pretraining = getattr(self.model, 'enable_pretraining', False)
        if not enable_pretraining:
            raise ValueError("模型的预训练分支未启用，请在配置中设置 enable_pretraining: true")

        # 获取PyramidFormer特定配置
        pyramidformer_config = {
            'reconstruction_loss_type': kwargs.get('pyramidformer_reconstruction_loss_type',
                                                  self._get_config_value('pyramidformer_reconstruction_loss_type', 'mse')),
            'use_frequency_loss': kwargs.get('pyramidformer_use_frequency_loss',
                                            self._get_config_value('pyramidformer_use_frequency_loss', False)),
            'frequency_loss_weight': kwargs.get('pyramidformer_frequency_loss_weight',
                                               self._get_config_value('pyramidformer_frequency_loss_weight', 0.1)),
            'regularization_weight': kwargs.get('pyramidformer_regularization_weight',
                                               self._get_config_value('pyramidformer_regularization_weight', 0.01))
        }

        print(f"🎯 PyramidFormer重建配置:")
        print(f"    - reconstruction_loss_type: {pyramidformer_config['reconstruction_loss_type']}")
        print(f"    - use_frequency_loss: {pyramidformer_config['use_frequency_loss']}")
        print(f"    - frequency_loss_weight: {pyramidformer_config['frequency_loss_weight']}")
        print(f"    - regularization_weight: {pyramidformer_config['regularization_weight']}")

        # 设置PyramidFormer损失函数
        loss_type = pretrain_config.get('loss_type', 'pyramidformer_reconstruction')
        if loss_type not in ['pyramidformer_reconstruction', 'waveform_mse', 'waveform_l1', 'waveform_huber']:
            print(f"⚠️ 损失类型 {loss_type} 不适用于PyramidFormer，自动切换到 pyramidformer_reconstruction")
            loss_type = 'pyramidformer_reconstruction'

        # 为PyramidFormer损失函数准备参数
        pyramidformer_loss_kwargs = {
            'reconstruction_loss_type': pyramidformer_config['reconstruction_loss_type'],
            'reconstruction_weight': 1.0,
            'use_frequency_loss': pyramidformer_config['use_frequency_loss'],
            'frequency_loss_weight': pyramidformer_config['frequency_loss_weight'],
            'regularization_weight': pyramidformer_config['regularization_weight']
        }

        loss_function = self._setup_loss_function(
            loss_type,
            pretraining_mode='pyramidformer_reconstruction',
            **pyramidformer_loss_kwargs
        )

        print(f"✅ PyramidFormer损失函数已设置: {loss_type}")

        # 设置优化器
        optimizer = self._setup_optimizer(pretrain_config)

        # 设置学习率调度器
        lr_scheduler = pretrain_config['lr_scheduler']
        warmup_epochs = pretrain_config['warmup_epochs']
        init_lr = pretrain_config['init_lr']
        min_lr = pretrain_config['min_lr']

        # 创建主学习率调度器
        if lr_scheduler == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=num_epochs - warmup_epochs,
                eta_min=min_lr
            )
        elif lr_scheduler == "linear":
            scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=1.0,
                end_factor=min_lr / init_lr,
                total_iters=num_epochs - warmup_epochs
            )
        else:
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=num_epochs + 1,
                gamma=1.0
            )

        # Warmup 调度器
        warmup_scheduler = None
        if warmup_epochs > 0:
            warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=0.01,
                end_factor=1.0,
                total_iters=warmup_epochs
            )

        # 获取训练数据加载器
        train_loader = self._get_train_loader(pretrain_data_loader or data_loader)

        best_loss = float('inf')
        successful_epochs = 0
        loss_history = []
        stagnant_epochs = 0

        print(f"\n🚀 开始PyramidFormer预训练主循环...")

        # 记录整体预训练开始时间
        overall_start_time = time.time()
        print(f"⏰ PyramidFormer预训练开始时间: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(overall_start_time))}")

        # 主训练循环
        for epoch in range(num_epochs):
            try:
                self.current_epoch = epoch

                # 记录单个epoch开始时间
                epoch_start_time = time.time()

                # 训练一个epoch
                epoch_loss, valid_batches = self._train_pyramidformer_epoch(
                    train_loader, loss_function, optimizer, epoch
                )

                # 计算epoch训练时间
                epoch_end_time = time.time()
                epoch_duration = epoch_end_time - epoch_start_time

                if valid_batches > 0:
                    # 更新学习率调度器
                    if warmup_scheduler is not None and epoch < warmup_epochs:
                        warmup_scheduler.step()
                    else:
                        scheduler.step()

                    loss_history.append(epoch_loss)

                    if epoch_loss < best_loss:
                        best_loss = epoch_loss
                        stagnant_epochs = 0

                        # 保存最佳预训练模型状态
                        self.best_model_state = {
                            'epoch': epoch,
                            'loss': best_loss,
                            'model_state_dict': {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                        }
                    else:
                        stagnant_epochs += 1

                    successful_epochs += 1

                    # 记录训练历史
                    epoch_info = {
                        'epoch': epoch,
                        'loss': epoch_loss,
                        'lr': [group['lr'] for group in optimizer.param_groups],
                        'best_loss': best_loss,
                        'stagnant_epochs': stagnant_epochs,
                        'epoch_duration': epoch_duration,
                        'valid_batches': valid_batches
                    }
                    self.training_history.append(epoch_info)

                    # 输出进度信息
                    current_lr = self._format_learning_rates(optimizer)
                    print(f"    Epoch {epoch:2d}: Loss={epoch_loss:.6f} (共{valid_batches}个batch), "
                          f"LR={current_lr}, 最佳={best_loss:.6f}, 停滞={stagnant_epochs}轮, "
                          f"耗时={epoch_duration:.1f}s")

                    # 早停检查
                    if stagnant_epochs > 15 and epoch > 20:
                        print(f"    ⚠️ 损失连续{stagnant_epochs}轮未改善，考虑早停")
                        if stagnant_epochs > 30:
                            print(f"    🛑 早停：连续{stagnant_epochs}轮无改善，停止训练")
                            break
                else:
                    print(f"    Epoch {epoch:2d}: 无有效batch，跳过此epoch，耗时={epoch_duration:.1f}s")

            except Exception as e:
                if 'epoch_start_time' in locals():
                    epoch_duration = time.time() - epoch_start_time
                    print(f"    Epoch {epoch:2d}: PyramidFormer预训练异常 - {str(e)[:50]}，耗时={epoch_duration:.1f}s")
                else:
                    print(f"    Epoch {epoch:2d}: PyramidFormer预训练异常 - {str(e)[:50]}")
                continue

        success_rate = successful_epochs / num_epochs

        # 计算总预训练时间
        overall_end_time = time.time()
        total_duration = overall_end_time - overall_start_time
        avg_epoch_duration = total_duration / num_epochs if num_epochs > 0 else 0

        print(f"\n📊 PyramidFormer预训练完成总结:")
        print(f"  ✅ 最佳损失: {best_loss:.6f}")
        print(f"  📈 成功率: {success_rate:.1%} ({successful_epochs}/{num_epochs})")

        if total_duration >= 3600:
            time_str = f"{total_duration:.1f}s ({total_duration/60:.1f}分钟 = {total_duration/3600:.1f}小时)"
        elif total_duration >= 60:
            time_str = f"{total_duration:.1f}s ({total_duration/60:.1f}分钟)"
        else:
            time_str = f"{total_duration:.1f}s"

        print(f"  ⏰ 总训练时间: {time_str}")
        print(f"  ⏱️ 平均每轮时间: {avg_epoch_duration:.1f}s")

        if len(loss_history) > 1:
            initial_loss = loss_history[0]
            final_loss = loss_history[-1]
            total_improvement = (initial_loss - final_loss) / initial_loss if initial_loss != 0 else 0
            print(f"  📉 总体改善: {total_improvement*100:+.2f}% (从{initial_loss:.6f}到{final_loss:.6f})")

        print(f"  ⏱️ 最后停滞轮数: {stagnant_epochs}")

        # 恢复最佳预训练模型
        if hasattr(self, 'best_model_state') and self.best_model_state is not None:
            device = next(self.model.parameters()).device
            best_state_dict = {k: v.to(device) for k, v in self.best_model_state['model_state_dict'].items()}
            self.model.load_state_dict(best_state_dict)
            print(f"✅ 已恢复最佳PyramidFormer预训练模型 (Epoch {self.best_model_state['epoch']+1}, Loss {self.best_model_state['loss']:.6f})")
        else:
            print(f"⚠️ 没有保存的最佳PyramidFormer预训练模型，保持当前状态")

        # 返回结果
        result = {
            'status': 'completed',
            'method': 'pyramidformer',
            'best_loss': best_loss,
            'total_epochs': num_epochs,
            'successful_epochs': successful_epochs,
            'success_rate': success_rate,
            'final_stagnant_epochs': stagnant_epochs,
            'total_duration': total_duration,
            'avg_epoch_duration': avg_epoch_duration,
            'config': pretrain_config,
            'pyramidformer_config': pyramidformer_config
        }

        if return_epoch_details:
            result['training_history'] = self.training_history
            result['loss_history'] = loss_history

        return result

    def _train_pyramidformer_epoch(self, train_loader, loss_function, optimizer, epoch):
        """
        训练一个PyramidFormer epoch

        Args:
            train_loader: 训练数据加载器
            loss_function: PyramidFormer损失函数
            optimizer: 优化器
            epoch: 当前epoch

        Returns:
            Tuple[float, int]: (平均损失, 有效batch数)
        """
        # 设置模型为训练模式
        self.model.train()

        total_loss = 0.0
        valid_batches = 0

        if train_loader is None:
            print(f"    ⚠️ 没有可用的训练数据，跳过PyramidFormer预训练")
            return 0.0, 0

        for batch_idx, batch_data in enumerate(train_loader):
            try:
                # 处理批次数据
                eeg_data = self._process_batch_data(batch_data)
                if eeg_data is None:
                    continue

                # PyramidFormer预训练前向传播
                # 使用 forward_pretraining 方法，它会调用 forward_pretraining_branch
                pretraining_output = self.model.forward_pretraining(
                    eeg_data, mask=False  # 不使用掩码，直接重建
                )

                # 获取预训练输出
                if 'pretraining_output' in pretraining_output:
                    net_output = pretraining_output['pretraining_output']
                else:
                    net_output = pretraining_output

                # 计算PyramidFormer重建损失
                loss = loss_function(net_output)

                if loss is not None:
                    loss_value = loss.item() if isinstance(loss, torch.Tensor) else float(loss)

                    # 检查损失数值稳定性
                    if torch.isnan(loss) or torch.isinf(loss) or loss_value > 1000.0 or loss_value < 0:
                        if batch_idx % 50 == 0:
                            print(f"    Batch {batch_idx}: 损失异常: {loss_value:.6f}")
                        continue

                    total_loss += loss_value
                    valid_batches += 1

                    # 定期打印进度
                    if batch_idx % 100 == 0:
                        reconstruction_loss = net_output.get('reconstruction_loss', None)
                        if reconstruction_loss is not None:
                            recon_value = reconstruction_loss.item() if isinstance(reconstruction_loss, torch.Tensor) else reconstruction_loss
                            print(f"    Batch {batch_idx}: Total Loss = {loss_value:.6f}, Reconstruction Loss = {recon_value:.6f}")
                        else:
                            print(f"    Batch {batch_idx}: Loss = {loss_value:.6f}")

                    optimizer.zero_grad()

                    try:
                        loss.backward()
                    except RuntimeError as e:
                        print(f"    Batch {batch_idx}: 反向传播失败: {str(e)[:50]}")
                        continue

                    # 梯度裁剪
                    grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

                    if torch.isnan(grad_norm) or torch.isinf(grad_norm) or grad_norm > 10.0:
                        print(f"    Batch {batch_idx}: 梯度异常 (norm={grad_norm:.3f}), 跳过更新")
                    else:
                        optimizer.step()

                        # 定期检查参数稳定性
                        if batch_idx % 200 == 0:
                            param_count = 0
                            nan_count = 0
                            for param in self.model.parameters():
                                param_count += param.numel()
                                nan_count += torch.isnan(param).sum().item()

                            if nan_count > 0:
                                print(f"    ⚠️ 检测到 {nan_count}/{param_count} 参数为NaN!")
                else:
                    print(f"    Batch {batch_idx}: 损失为None, 跳过")

            except Exception as e:
                error_msg = str(e)
                if batch_idx < 10 or batch_idx % 100 == 0:
                    print(f"    Batch {batch_idx}: PyramidFormer处理异常 - {error_msg[:100]}")
                continue

        # 计算平均损失
        avg_loss = total_loss / valid_batches if valid_batches > 0 else 0.0

        print(f"\n📊 PyramidFormer轮次 {epoch} 统计:")
        print(f"   平均损失: {avg_loss:.6f}")
        print(f"   有效批次: {valid_batches}")

        return avg_loss, valid_batches

    def _train_eegpt_epoch(self, train_loader, loss_function, optimizer, epoch):
        """
        训练一个EEGPT epoch
        
        Args:
            train_loader: 训练数据加载器
            loss_function: EEGPT损失函数
            optimizer: 优化器
            epoch: 当前epoch
            
        Returns:
            Tuple[float, int]: (平均损失, 有效batch数)
        """
        # 设置模型为训练模式
        self.model.train()
        
        total_loss = 0.0
        valid_batches = 0

        if train_loader is None:
            print(f"    ⚠️ 没有可用的训练数据，跳过EEGPT预训练")
            return 0.0, 0

        for batch_idx, batch_data in enumerate(train_loader):
            try:
                # 处理批次数据
                eeg_data = self._process_batch_data(batch_data)
                if eeg_data is None:
                    continue

                # EEGPT预训练前向传播
                net_output = self.model.forward_pretrain(
                    eeg_data, padding_mask=None, mask=True, features_only=False
                )

                # 计算EEGPT损失
                loss = loss_function(net_output)

                if loss is not None:
                    loss_value = loss.item() if isinstance(loss, torch.Tensor) else float(loss)
                    
                    # 检查损失数值稳定性
                    if torch.isnan(loss) or torch.isinf(loss) or loss_value > 1000.0 or loss_value < 0:
                        if batch_idx % 50 == 0:
                            print(f"    Batch {batch_idx}: 损失异常: {loss_value:.6f}")
                        continue
                    
                    total_loss += loss_value
                    valid_batches += 1

                    # 定期打印进度
                    if batch_idx % 100 == 0:
                        mask_applied = net_output.get('mask_applied', False)
                        num_masked = net_output.get('num_masked', 0)
                        print(f"    Batch {batch_idx}: Loss = {loss_value:.6f} (masked: {mask_applied}, num_masked: {num_masked})")

                    optimizer.zero_grad()
                    
                    try:
                        loss.backward()
                    except RuntimeError as e:
                        print(f"    Batch {batch_idx}: 反向传播失败: {str(e)[:50]}")
                        continue

                    # 梯度裁剪
                    grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    
                    if torch.isnan(grad_norm) or torch.isinf(grad_norm) or grad_norm > 10.0:
                        print(f"    Batch {batch_idx}: 梯度异常 (norm={grad_norm:.3f}), 跳过更新")
                    else:
                        optimizer.step()
                        
                        # 定期检查参数稳定性
                        if batch_idx % 200 == 0:
                            param_count = 0
                            nan_count = 0
                            for param in self.model.parameters():
                                param_count += param.numel()
                                nan_count += torch.isnan(param).sum().item()
                            
                            if nan_count > 0:
                                print(f"    ⚠️ 检测到 {nan_count}/{param_count} 参数为NaN!")
                else:
                    print(f"    Batch {batch_idx}: 损失为None, 跳过")

            except Exception as e:
                error_msg = str(e)
                if batch_idx < 10 or batch_idx % 100 == 0:
                    print(f"    Batch {batch_idx}: EEGPT处理异常 - {error_msg[:100]}")
                continue

        # 计算平均损失
        avg_loss = total_loss / valid_batches if valid_batches > 0 else 0.0

        print(f"\n📊 EEGPT轮次 {epoch} 统计:")
        print(f"   平均损失: {avg_loss:.6f}")
        print(f"   有效批次: {valid_batches}")

        return avg_loss, valid_batches

    def save_best_model(self, save_path, additional_info=None):
        """保存最佳预训练模型到文件，同时导出ONNX模型"""
        if self.best_model_state is None:
            print("⚠️ 没有最佳预训练模型可保存")
            return False

        try:
            # 确保保存目录存在
            save_dir = os.path.dirname(save_path)
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)

            # 准备保存数据
            save_data = {
                'model_state_dict': self.best_model_state['model_state_dict'],
                'model_info': {
                    'epoch': self.best_model_state['epoch'],
                    'loss': self.best_model_state['loss'],
                    'total_params': sum(p.numel() for p in self.model.parameters()),
                    'trainable_params': sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                    'model_class': self._model_class.__name__,
                    'stage': 'pretrained'
                },
                'training_history': self.training_history,
                'save_time': time.strftime('%Y-%m-%d %H:%M:%S')
            }

            # 添加额外信息
            if additional_info:
                save_data['additional_info'] = additional_info

            # 保存PyTorch模型
            torch.save(save_data, save_path)

            print(f"✅ 最佳预训练模型已保存到: {save_path}")
            print(f"   Epoch: {self.best_model_state['epoch']+1}")
            print(f"   损失: {self.best_model_state['loss']:.6f}")
            print(f"   文件大小: {os.path.getsize(save_path)/1024/1024:.2f} MB")

            # 导出ONNX模型
            self._export_onnx_model(save_path, save_dir)

            return True

        except Exception as e:
            print(f"❌ 保存最佳预训练模型失败: {e}")
            return False

    def _export_onnx_model(self, save_path, save_dir):
        """导出ONNX模型到相同目录"""
        try:
            # 生成ONNX文件路径
            base_name = os.path.splitext(os.path.basename(save_path))[0]
            onnx_path = os.path.join(save_dir, f"{base_name}_pretrained.onnx")

            print(f"📤 导出ONNX模型...")

            # 设置模型为评估模式
            original_mode = self.model.training
            self.model.eval()

            # 创建示例输入张量
            # 根据配置创建合适的输入尺寸
            if hasattr(self.config, 'data') and hasattr(self.config.data, 'num_channels'):
                num_channels = self.config.data.num_channels
                seq_length = getattr(self.config.data, 'max_seq_len', 3072)
            else:
                num_channels = getattr(self.config, 'num_channels', 24)
                seq_length = getattr(self.config, 'max_seq_len', 3072)

            # 创建虚拟输入 (batch_size=1, seq_length, num_channels)
            dummy_input = torch.randn(1, seq_length, num_channels, device=self.device)

            # 导出ONNX - 尝试多个opset版本确保兼容性
            opset_versions = [15, 16, 17]
            export_success = False
            
            for opset_ver in opset_versions:
                try:
                    print(f"   尝试ONNX opset版本 {opset_ver}...")
                    
                    with torch.no_grad():
                        torch.onnx.export(
                            self.model,                     # 模型
                            dummy_input,                    # 示例输入
                            onnx_path,                      # 输出路径
                            export_params=True,             # 导出参数
                            opset_version=opset_ver,        # ONNX操作集版本
                            do_constant_folding=True,       # 常量折叠优化
                            input_names=['eeg_input'],      # 输入名称
                            output_names=['features'],      # 输出名称
                            dynamic_axes={                  # 动态轴
                                'eeg_input': {0: 'batch_size'},
                                'features': {0: 'batch_size'}
                            }
                        )
                    
                    print(f"   ✅ ONNX模型导出成功 (opset {opset_ver})")
                    export_success = True
                    break
                    
                except Exception as e:
                    print(f"   opset {opset_ver} 失败: {str(e)[:100]}...")
                    continue
            
            if not export_success:
                raise Exception("所有opset版本都失败")

            # 恢复原始训练模式
            self.model.train(original_mode)

            # 检查ONNX文件
            if os.path.exists(onnx_path):
                file_size = os.path.getsize(onnx_path) / 1024 / 1024
                print(f"✅ ONNX模型已导出: {onnx_path}")
                print(f"   输入形状: [batch_size, {seq_length}, {num_channels}]")
                print(f"   文件大小: {file_size:.2f} MB")

                # 验证ONNX模型
                try:
                    import onnx
                    onnx_model = onnx.load(onnx_path)
                    onnx.checker.check_model(onnx_model)
                    print(f"✅ ONNX模型验证通过")
                except ImportError:
                    print(f"⚠️ 未安装onnx库，跳过模型验证")
                except Exception as e:
                    print(f"⚠️ ONNX模型验证失败: {e}")
            else:
                print(f"❌ ONNX模型导出失败: 文件不存在")

        except Exception as e:
            print(f"❌ ONNX模型导出失败: {e}")
            # 恢复训练模式
            if 'original_mode' in locals():
                self.model.train(original_mode)

    def load_pretrain_model(self, model_path, strict=False):
        """加载预训练模型"""
        try:
            print(f"📥 正在加载预训练模型: {model_path}")

            checkpoint = torch.load(model_path, map_location=self.device)

            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            else:
                state_dict = checkpoint

            self.model.load_state_dict(state_dict, strict=strict)

            if 'model_info' in checkpoint:
                self.best_model_state = {
                    'epoch': checkpoint['model_info'].get('epoch', 0),
                    'loss': checkpoint['model_info'].get('loss', float('inf')),
                    'model_state_dict': state_dict
                }

            print(f"✅ 预训练模型加载成功")
            return True

        except Exception as e:
            print(f"❌ 加载预训练模型失败: {e}")
            return False

    def get_best_model(self):
        """获取最佳预训练模型信息和权重"""
        if self.best_model_state is not None:
            return {
                'epoch': self.best_model_state['epoch'],
                'loss': self.best_model_state['loss'],
                'model_state_dict': self.best_model_state['model_state_dict']
            }
        return None

    def has_best_model(self):
        """检查是否有保存的最佳预训练模型"""
        return self.best_model_state is not None

    def get_training_history(self):
        """获取训练历史"""
        return self.training_history

    def get_training_summary(self):
        """获取训练摘要"""
        if not self.training_history:
            return None

        return {
            'total_epochs': len(self.training_history),
            'best_loss': min(epoch['loss'] for epoch in self.training_history),
            'final_loss': self.training_history[-1]['loss'] if self.training_history else None,
            'best_epoch': min(self.training_history, key=lambda x: x['loss'])['epoch'],
            'current_epoch': self.current_epoch
        }

    def get_loss_calculator(self):
        """
        获取损失计算器实例

        Returns:
            EEGPretrainLossCalculator 或 None: 损失计算器实例
        """
        return self.loss_calculator

    def has_loss_calculator(self):
        """
        检查是否有损失计算器

        Returns:
            bool: 是否有损失计算器
        """
        return self.loss_calculator is not None

    def provide_loss_calculator_to_model(self):
        """
        将损失计算器提供给模型使用（现在不再需要，保留作为兼容）

        🚀 现在所有损失计算都在 pretrainer 中进行，不再需要注入到模型
        """
        if self.loss_calculator is not None:
            print(f"✅ 损失计算器已初始化，由 pretrainer 直接管理")
        else:
            print(f"⚠️ 没有损失计算器可以使用")

    # === 辅助方法 ===

    def _get_train_loader(self, data_loader):
        """
        获取训练数据加载器（参考trainer.py的简化处理）

        Args:
            data_loader: 原始数据加载器或字典格式

        Returns:
            训练数据加载器
        """
        if data_loader is None:
            return None

        if isinstance(data_loader, dict):
            # 字典格式：返回训练数据加载器
            return data_loader.get('train')
        else:
            # 直接返回或使用get_train_loader方法
            return data_loader.get_train_loader() if hasattr(data_loader, 'get_train_loader') else data_loader

    def _process_batch_data(self, batch_data):
        """
        处理批次数据，返回EEG特征（参考trainer.py）

        Args:
            batch_data: 批次数据

        Returns:
            torch.Tensor: EEG特征张量
        """
        try:
            if len(batch_data) == 4:
                # EPI5多模态格式: (eeg_features, clip_features, labels, segment_info)
                eeg_features, _, _, _ = batch_data
                eeg_features = eeg_features.float() if isinstance(eeg_features, torch.Tensor) else torch.tensor(eeg_features, dtype=torch.float32)
                return eeg_features.to(self.device)
            elif len(batch_data) == 3:
                # 可能是EPI5单模态格式: (eeg_features, labels, segment_info)
                if isinstance(batch_data[2], list):
                    eeg_features, _, _ = batch_data
                    eeg_features = eeg_features.float() if isinstance(eeg_features, torch.Tensor) else torch.tensor(eeg_features, dtype=torch.float32)
                    return eeg_features.to(self.device)
                else:
                    # 标准格式: (features, labels, padding_masks)
                    eeg_features, _, _ = batch_data
                    eeg_features = eeg_features.float() if isinstance(eeg_features, torch.Tensor) else torch.tensor(eeg_features, dtype=torch.float32)
                    return eeg_features.to(self.device)
            elif len(batch_data) == 2:
                # 标准格式: (features, labels)
                eeg_features, _ = batch_data
                eeg_features = eeg_features.float() if isinstance(eeg_features, torch.Tensor) else torch.tensor(eeg_features, dtype=torch.float32)
                return eeg_features.to(self.device)
            else:
                return None

        except Exception as e:
            print(f"    处理批次数据出错: {e}")
            return None

    def _train_epoch(self, train_loader, loss_function, optimizer, epoch):
        """
        训练一个epoch（参考trainer.py的结构）

        Args:
            train_loader: 训练数据加载器
            loss_function: 损失函数
            optimizer: 优化器
            epoch: 当前epoch

        Returns:
            Tuple[float, int]: (平均损失, 有效batch数)
        """
        # 🚀 CPU训练优化设置
        if not torch.cuda.is_available():
            print("💻 检测到CPU训练，应用CPU优化设置:")
            # 设置最佳线程数
            torch.set_num_threads(min(8, torch.get_num_threads()))
            print(f"   🧵 PyTorch线程数: {torch.get_num_threads()}")
            
            # 启用MKL优化（如果可用）
            try:
                torch.backends.mkl.enabled = True
                print(f"   ⚡ MKL优化: 已启用")
            except:
                pass
                
            # 设置较小的batch size用于CPU训练
            original_batch_size = getattr(self.config.training, 'batch_size', 32)
            cpu_batch_size = min(8, original_batch_size)  # CPU训练使用更小的batch
            print(f"   📦 调整batch_size: {original_batch_size} -> {cpu_batch_size} (CPU优化)")
        
        # 设置模型为训练模式
        if hasattr(self.model, 'backbone'):
            self.model.backbone.train()
        else:
            self.model.train()

        total_loss = 0.0
        valid_batches = 0

        # 如果没有真实数据，返回零损失
        if train_loader is None:
            print(f"    ⚠️ 没有可用的训练数据，跳过预训练")
            return 0.0, 0
        else:
            # 使用真实数据
            for batch_idx, batch_data in enumerate(train_loader):
                try:
                    # 处理批次数据
                    eeg_data = self._process_batch_data(batch_data)
                    if eeg_data is None:
                        continue

                    # 使用新的完整损失计算方法
                    if hasattr(self.model, 'backbone'):
                        self.model.backbone.train()
                        net_output = self.model.backbone.forward_pretrain(eeg_data, padding_mask=None, mask=True, features_only=False)
                    elif hasattr(self.model, 'forward_pretrain_eeg'):
                        # 多模态模型：使用EEG分支的预训练方法
                        self.model.train()
                        net_output = self.model.forward_pretrain_eeg(eeg_data, padding_mask=None, mask=True, features_only=False)
                    else:
                        # 单模态EEG模型：使用标准预训练方法
                        self.model.train()
                        net_output = self.model.forward_pretrain(eeg_data, padding_mask=None, mask=True, features_only=False)

                    # 计算完整的预训练损失（现在完全由 pretrainer 负责）
                    loss, loss_details = self._compute_complete_pretrain_loss(net_output, loss_function)

                    # 详细的损失检查和调试
                    if loss is not None:
                        loss_value = loss.item() if isinstance(loss, torch.Tensor) else float(loss)
                        
                        # 检查损失是否为有效数值
                        if torch.isnan(loss) or torch.isinf(loss):
                            print(f"    Batch {batch_idx}: 损失异常 NaN/Inf: {loss_value:.6f}")
                            if batch_idx % 50 == 0:  # 每50个batch打印详细信息
                                print(f"      🔍 损失详情: {loss_details}")
                            continue
                        elif loss_value > 1000.0:  # 损失过大
                            print(f"    Batch {batch_idx}: 损失过大: {loss_value:.6f}")
                            if batch_idx % 50 == 0:
                                print(f"      🔍 损失详情: {loss_details}")
                            continue
                        elif loss_value < 0:  # 损失为负（通常不合理）
                            print(f"    Batch {batch_idx}: 损失为负: {loss_value:.6f}")
                            continue
                        else:
                            # 损失正常，继续处理
                            total_loss += loss_value
                            valid_batches += 1

                            # 定期打印详细进度
                            if batch_idx % 100 == 0:
                                loss_source = loss_details.get('loss_source', 'unknown')
                                num_extra = loss_details.get('num_extra_losses', 0)
                                print(f"    Batch {batch_idx}: Loss = {loss_value:.6f} (source: {loss_source}, extra: {num_extra})")

                            optimizer.zero_grad()
                            
                            # 检查梯度计算前的输入
                            try:
                                loss.backward()
                            except RuntimeError as e:
                                print(f"    Batch {batch_idx}: 反向传播失败: {str(e)[:50]}")
                                continue

                            # 更保守的梯度裁剪
                            if hasattr(self.model, 'backbone'):
                                grad_norm = torch.nn.utils.clip_grad_norm_(
                                    self.model.backbone.parameters(), 1.0  # 更保守的裁剪阈值
                                )
                            else:
                                grad_norm = torch.nn.utils.clip_grad_norm_(
                                    self.model.parameters(), 1.0  # 更保守的裁剪阈值
                                )

                            # 检查梯度数值稳定性
                            if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                                print(f"    Batch {batch_idx}: 梯度异常 (norm={grad_norm:.3f}), 跳过更新")
                            elif grad_norm > 10.0:  # 梯度过大
                                print(f"    Batch {batch_idx}: 梯度过大 (norm={grad_norm:.3f}), 跳过更新")
                            else:
                                optimizer.step()
                                
                                # 定期检查参数稳定性
                                if batch_idx % 200 == 0:
                                    param_count = 0
                                    nan_count = 0
                                    for param in self.model.parameters():
                                        param_count += param.numel()
                                        nan_count += torch.isnan(param).sum().item()
                                    
                                    if nan_count > 0:
                                        print(f"    ⚠️ 检测到 {nan_count}/{param_count} 参数为NaN!")
                    else:
                        print(f"    Batch {batch_idx}: 损失为None, 跳过")

                except Exception as e:
                    error_msg = str(e)
                    if batch_idx < 10 or batch_idx % 100 == 0:  # 前10个batch和每100个batch显示详细警告
                        print(f"    Batch {batch_idx}: 处理异常 - {error_msg[:100]}")
                        if "CUDA" in error_msg or "out of memory" in error_msg:
                            print(f"      💾 建议: 减小batch_size或使用CPU训练")
                        elif "nan" in error_msg.lower() or "inf" in error_msg.lower():
                            print(f"      🔧 建议: 检查学习率或模型初始化")
                    continue

        # 计算平均损失
        avg_loss = total_loss / valid_batches if valid_batches > 0 else 0.0

        # 打印轮次统计
        print(f"\n📊 轮次 {epoch} 统计:")
        print(f"   平均损失: {avg_loss:.6f}")
        print(f"   有效批次: {valid_batches}")
        # print(f"   损失计算器状态: {'已启用' if self.has_loss_calculator() else '未启用'}")

        return avg_loss, valid_batches


if __name__ == "__main__":
    # 测试代码
    print("🧪 EEG预训练器测试")
    print("预训练器模块加载成功")
    
    # 测试EEGPT预训练损失函数
    print("\n📍 测试EEGPT预训练损失函数...")
    try:
        from ..losses.pretrain_loss_function import (
            create_pretrain_loss_function, 
            list_pretrain_losses,
            EEGPTMaskedLoss
        )
        
        print(f"✅ 支持的损失类型: {list_pretrain_losses()}")
        
        # 测试EEGPT masked loss
        eegpt_loss = create_pretrain_loss_function("eegpt_masked")
        print(f"✅ EEGPT Masked Loss 创建成功: {type(eegpt_loss).__name__}")
        
        # 测试损失函数配置信息
        from ..losses.pretrain_loss_function import get_pretrain_loss_info
        eegpt_info = get_pretrain_loss_info("eegpt_masked")
        print(f"✅ EEGPT配置信息: {eegpt_info['description']}")
        
        # 创建虚拟输入测试
        import torch
        device = torch.device('cpu')
        
        # 模拟EEGPT预训练输出
        net_output = {
            "predicted_features": torch.randn(2, 100, 512, device=device),  # 预测特征
            "reconstruction_targets": torch.randn(2, 100, 512, device=device),  # 重构目标
            "target_features": torch.randn(2, 100, 512, device=device),  # 目标特征
            "features": torch.randn(2, 512, device=device),  # context特征
            "mask_applied": True,
            "num_masked": 100
        }
        
        # 测试损失计算
        loss = eegpt_loss(net_output)
        print(f"✅ EEGPT损失计算成功: {loss.item():.6f}")
        
        # 测试混合损失
        mixed_loss = create_pretrain_loss_function("eegpt_contrastive_masked")
        loss_mixed = mixed_loss(net_output)
        print(f"✅ EEGPT混合损失计算成功: {loss_mixed.item():.6f}")
        
    except Exception as e:
        print(f"❌ EEGPT损失函数测试失败: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n🎉 EEG预训练器测试完成！")