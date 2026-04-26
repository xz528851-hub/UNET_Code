import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import StepLR
import matplotlib.pyplot as plt
from tqdm import tqdm
import random


# 设置随机数种子
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


# 配置参数
class Config:
    dataset_path = r'D:\NETdata\UNET\UNET\dataset4.0\dataset4.0'  # 数据集根目录
    batch_size = 16
    epochs = 100
    lr = 1e-4
    weight_decay = 1e-5
    step_size = 10  # 学习率衰减步长
    seed = 42  # 随机数种子

    # 新增提前终止参数
    patience = 5  # 连续监控的epoch数
    min_delta = 1e-4  # 损失变化阈值
    early_stop = False  # 是否启用提前终止

    gamma = 0.5  # 学习率衰减因子
    device = torch.device('cpu')
    # 路径参数（后续根据模型和权重生成）
    base_save_dir = 'experiments'  # 基础保存目录
    base_vis_dir = 'frequency_visualizations'  # 基础频域可视化目录
    attention_vis_dir = 'attention_visualizations'  # 注意力可视化目录

    # 损失权重参数
    spatial_weight = 49.0  # 时域（空间域）损失权重


    log_interval = 10  # 日志打印间隔


# 解析命令行参数
def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description='地震数据去噪训练脚本')
    parser.add_argument('--model', type=str, default='unet',
                        choices=['unet'],
                        help='选择使用的模型')
    # 基础路径参数（后续会基于此生成带参数的子目录）
    parser.add_argument('--base-save-dir', type=str, default=config.base_save_dir,
                        help=f'模型保存基础路径（默认：{config.base_save_dir}）')
    # 损失权重参数
    parser.add_argument('--spatial-weight', type=float, default=config.spatial_weight,
                        help=f'时域（空间域）损失权重（默认：{config.spatial_weight}）')
    # 随机数种子参数
    parser.add_argument('--seed', type=int, default=config.seed,
                        help=f'随机数种子（默认：{config.seed}）')
    # 新增恢复训练参数
    parser.add_argument('--resume', action='store_true', help='从上次训练的权重继续训练')
    parser.add_argument('--checkpoint', type=str, default='',
                        help='指定要恢复的检查点文件路径（默认使用最新检查点）')
    # 新增提前终止参数覆盖
    parser.add_argument('--patience', type=int, default=config.patience,
                        help=f'提前终止的耐心值（连续无改进的epoch数，默认：{config.patience}）')
    parser.add_argument('--min-delta', type=float, default=config.min_delta,
                        help=f'损失最小改进阈值（默认：{config.min_delta}）')
    parser.add_argument('--no-early-stop', action='store_true',
                        help='禁用提前终止功能')
    return parser.parse_args()


# 生成带模型和权重参数的文件夹名称
def generate_run_dir(base_dir, spatial_weight):
    """生成带模型和权重参数的文件夹名称"""
    # 基本部分：模型类型 + 时域权重
    dir_name = f"sw_{spatial_weight:.1f}"

    # 组合完整路径
    full_path = os.path.join(base_dir, dir_name)
    os.makedirs(full_path, exist_ok=True)
    return full_path


# 初始化配置
config = Config()
args = parse_args()

# 更新基础配置
config.spatial_weight = args.spatial_weight
config.seed = args.seed
config.patience = args.patience
config.min_delta = args.min_delta
config.early_stop = not args.no_early_stop  # 如果指定了--no-early-stop则禁用

# 设置随机数种子
set_seed(config.seed)

# 生成带模型和权重的保存目录（无时间戳）
config.save_path = generate_run_dir(
    args.base_save_dir,
    config.spatial_weight,
)




# 自定义数据集
class SeismicDataset(Dataset):
    def __init__(self, phase='train'):
        data_path = os.path.join(config.dataset_path, f'{phase}.npy')
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"未找到{phase}数据，请先运行gen_data.py生成")

        self.data = np.load(data_path)
        # 调整数据索引适配实际数据格式
        self.noisy_data = self.data[0]  # 带噪声数据
        # 尝试适配不同的数据格式
        if self.data.shape[0] >= 2:
            self.clean_data = self.data[1]  # 干净数据
        else:
            # 如果数据格式不符合预期，这里可以根据实际情况调整
            self.clean_data = self.data[0].copy()
            print("警告：数据集维度不符合预期，已使用噪声数据副本作为干净数据（仅测试用）")

    def __len__(self):
        return self.noisy_data.shape[0]

    def __getitem__(self, idx):
        # 直接转换为张量，不进行归一化
        noisy = torch.from_numpy(self.noisy_data[idx]).float()
        clean = torch.from_numpy(self.clean_data[idx]).float()
        return noisy, clean


# 加载训练数据（仅保留训练集）
train_dataset = SeismicDataset(phase='train')
train_loader = DataLoader(
    train_dataset,
    batch_size=config.batch_size,
    shuffle=True,  # 保持shuffle，但使用固定种子确保可重复性
    num_workers=0,
    pin_memory=True
)


# 模型加载和配置
def load_model(model_type):
    """根据模型类型加载模型并配置损失计算"""
    if model_type == 'unet':
        from model.unet import UNet  # 导入普通UNet
        model = UNet(n_channels=1, n_classes=1).to(config.device)

        # 普通UNet仅使用MSE损失 - 确保返回Tensor类型
        criterion = nn.MSELoss()

        def compute_loss(output, noisy, clean):
            spatial_loss = config.spatial_weight * criterion(output, clean)  # 应用时域权重
            return spatial_loss  # 返回Tensor

        return model, compute_loss

    else:
        raise ValueError(f"不支持的模型类型: {model_type}")


# 初始化模型和损失函数
model, compute_loss = load_model(args.model)

# 初始化优化器和学习率调度器
optimizer = optim.Adam(
    model.parameters(),
    lr=config.lr,
    weight_decay=config.weight_decay
)
scheduler = StepLR(optimizer, step_size=config.step_size, gamma=config.gamma)


# 查找最新的检查点文件
def find_latest_checkpoint():
    checkpoints = []
    for fname in os.listdir(config.save_path):
        if fname.startswith('epoch_') and fname.endswith('.pth'):
            try:
                epoch_num = int(fname.split('_')[1].split('.')[0])
                checkpoints.append((epoch_num, os.path.join(config.save_path, fname)))
            except:
                continue
    if not checkpoints:
        return None
    # 按epoch编号排序（降序）
    checkpoints.sort(key=lambda x: x[0], reverse=True)
    return checkpoints[0][1]  # 返回最新检查点路径


# 恢复训练状态
def resume_training(checkpoint_path, model, optimizer, scheduler):
    print(f"恢复训练从检查点: {checkpoint_path}")

    # 确保检查点文件存在
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"检查点文件不存在: {checkpoint_path}")

    # 加载检查点
    checkpoint = torch.load(checkpoint_path)

    # 恢复模型状态
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"已加载模型权重 (epoch {checkpoint['epoch']})")
    else:
        raise KeyError("检查点文件中缺少'model_state_dict'")

    # 恢复优化器状态
    if 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"已恢复优化器状态")
    else:
        print("警告: 检查点文件中缺少'optimizer_state_dict'，优化器状态未恢复")

    # 恢复学习率调度器状态（如果存在）
    if 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        print(f"已恢复学习率调度器状态")
    else:
        print("警告: 检查点文件中缺少'scheduler_state_dict'，学习率调度器状态未恢复")

    # 设置起始epoch
    if 'epoch' in checkpoint:
        start_epoch = checkpoint['epoch'] + 1
        print(f"将从epoch {start_epoch}继续训练")
    else:
        print("警告: 检查点文件中缺少'epoch'信息，将从epoch 1开始")
        start_epoch = 1

    # 恢复最佳损失
    best_loss = checkpoint.get('best_loss', float('inf'))
    print(f"最佳损失恢复为: {best_loss:.6f}")

    # 恢复训练指标历史
    train_metrics = checkpoint.get('train_metrics', [])
    print(f"已恢复训练指标历史 ({len(train_metrics)}条记录)")

    # 恢复前一个epoch损失值
    prev_epoch_loss = checkpoint.get('prev_epoch_loss', None)
    if prev_epoch_loss is not None:
        print(f"恢复前一个epoch损失值: {prev_epoch_loss:.6f}")

    return start_epoch, best_loss, train_metrics, prev_epoch_loss


# 创建可重复的数据选择器
class ConsistentDataSelector:
    def __init__(self, dataset_length, seed=42):
        self.dataset_length = dataset_length
        self.seed = seed
        self.rng = np.random.RandomState(seed)

    def get_consistent_sample_indices(self, num_samples, epoch):
        """获取与epoch相关的固定样本索引"""
        # 使用epoch作为种子偏移，确保每个epoch选择固定的样本
        epoch_rng = np.random.RandomState(self.seed + epoch)
        indices = epoch_rng.choice(self.dataset_length, num_samples, replace=False)
        return indices.tolist()


# 初始化数据选择器
data_selector = ConsistentDataSelector(len(train_dataset), seed=config.seed)


# 训练函数
def train():
    # 初始化训练变量
    start_epoch = 1
    best_loss = float('inf')
    train_metrics = []  # 存储(epoch, total_loss, spatial_loss, freq_loss)
    epochs_without_improvement = 0  # 用于跟踪损失未改善的连续epoch数
    prev_epoch_loss = None  # 追踪上一个epoch的损失值，用于计算真实变化率

    # 恢复训练（如果指定）
    if args.resume:
        # 确定检查点路径
        checkpoint_path = args.checkpoint or find_latest_checkpoint()

        if checkpoint_path:
            try:
                (start_epoch,
                 best_loss,
                 train_metrics,
                 prev_epoch_loss) = resume_training(
                    checkpoint_path, model, optimizer, scheduler)
            except Exception as e:
                print(f"恢复训练失败: {e}")
                print("将从头开始训练")
                start_epoch = 1
                best_loss = float('inf')
                train_metrics = []
                prev_epoch_loss = None
        else:
            print("警告: 未找到检查点文件，将从零开始训练")

    for epoch in range(start_epoch, config.epochs + 1):
        # 设置每个epoch的随机数种子，确保可视化数据一致性
        epoch_seed = config.seed + epoch
        set_seed(epoch_seed)

        model.train()
        total_loss = 0.0




        with tqdm(train_loader, unit='batch') as pbar:
            pbar.set_description(f"Epoch {epoch}/{config.epochs} (模型: {args.model})")

            for batch_idx, (noisy, clean) in enumerate(pbar):
                noisy, clean = noisy.to(config.device), clean.to(config.device)

                # 前向传播
                optimizer.zero_grad()
                output = model(noisy)

                # 计算损失（根据模型类型自动适配）
                batch_total = compute_loss(
                    output, noisy, clean
                )

                # 保存用于可视化的样本数据
                # if batch_idx < len(vis_sample_indices) and freq_data is not None:
                #     # 保存干净数据用于可视化
                #     freq_data['clean_time'] = clean[0].detach()
                #     vis_samples_collected.append(freq_data)


                # 反向传播和优化
                batch_total.backward()
                optimizer.step()

                # 累计损失 - 先转为Python数值再累加
                total_loss += batch_total.item()

                # 打印日志
                if (batch_idx + 1) % config.log_interval == 0:
                    postfix = {
                        '总损失': batch_total.item(),
                    }

                    pbar.set_postfix(postfix)

        # 计算平均训练损失
        avg_total = total_loss / len(train_loader)
        train_metrics.append((epoch, avg_total))

        # 计算真实的损失变化率
        if prev_epoch_loss is not None:
            loss_delta = prev_epoch_loss - avg_total  # 计算真实变化值（负值表示增加）
            change_rate = (loss_delta / prev_epoch_loss) * 100 if prev_epoch_loss != 0 else 0
        else:
            loss_delta = 0
            change_rate = 0
        prev_epoch_loss = avg_total  # 更新为当前损失值

        print(f"\nEpoch {epoch} - 训练集指标:")
        print(f"总损失: {avg_total:.6f} ")

        # 输出真实的损失变化率
        print(f"损失变化率: {change_rate:.6f}% (绝对值变化: {loss_delta:.6f})")

        # ======== 提前终止判断逻辑 ========
        # if config.early_stop:
        #     # 检查是否有明显的损失改善
        #     if best_loss - avg_total > config.min_delta:
        #         # 有显著改善，重置计数器
        #         epochs_without_improvement = 0
        #         best_loss = avg_total
        #         print(f"损失改善 {best_loss - avg_total:.6f} > {config.min_delta}，重置提前终止计数器")
        #     else:
        #         # 无显著改善，增加计数器
        #         epochs_without_improvement += 1
        #         print(f"损失未满足改进阈值，提前终止计数: {epochs_without_improvement}/{config.patience}")
        #
        #     # 检查是否达到提前终止条件
        #     if epochs_without_improvement >= config.patience:
        #         print(f"\n连续 {config.patience} 个epoch损失无明显变化（改进 < {config.min_delta}）")
        #         print(f"训练将在epoch {epoch}提前终止")
        #         break
        # ======== 提前终止逻辑结束 ========

        # 学习率衰减
        scheduler.step()



        # 保存模型（基于训练损失）
        model_save_dict = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),  # 保存调度器状态
            'train_loss': avg_total,
            'model_type': args.model,
            'spatial_weight': config.spatial_weight,  # 保存权重参数
            'seed': config.seed,  # 保存随机数种子
            'best_loss': best_loss,  # 保存当前最佳损失
            'train_metrics': train_metrics,  # 保存训练指标历史
            'epochs_without_improvement': epochs_without_improvement,  # 保存提前终止计数器
            'prev_epoch_loss': prev_epoch_loss  # 保存前一个epoch损失值
        }

        # 保存最佳模型（如果当前epoch是最佳模型）
        if avg_total < best_loss:
            best_loss = avg_total
            model_save_dict['best_loss'] = best_loss
            torch.save(model_save_dict, os.path.join(config.save_path, 'best_model.pth'))
            # 新增：保存为统一的best_epoch权重文件
            torch.save(model_save_dict, os.path.join(config.save_path, 'best_epoch.pth'))
            print(f"保存最佳模型 (训练总损失: {best_loss:.6f})")

        # 保存检查点（无论是否最佳模型）
        checkpoint_path = os.path.join(config.save_path, f'epoch_{epoch}.pth')
        torch.save(model_save_dict, checkpoint_path)
        print(f"保存检查点: {checkpoint_path}")

    # 绘制损失曲线
    plot_metrics(train_metrics)


def plot_metrics(train_metrics):
    """绘制训练损失曲线"""

    plt.figure(figsize=(12, 5))
    num_subplots = 2

    if not train_metrics:
        print("警告: 无训练指标数据可供绘制")
        return

    # 总损失曲线
    plt.subplot(1, num_subplots, 1)
    epochs, train_total, _, _ = zip(*train_metrics)
    plt.plot(epochs, train_total, 'b-', label='Total loss')
    plt.xlabel('Epoch')
    plt.ylabel('Total loss')
    plt.title('Total Loss Curve')
    plt.legend()
    plt.grid(True)

    # 保存图片
    loss_curve_path = os.path.join(config.save_path, 'loss_curves.png')
    plt.savefig(loss_curve_path)
    plt.close()
    print(f"损失曲线已保存至 {loss_curve_path}")


# 模型训练完成后的总结
def training_summary():
    """训练完成后的总结信息"""
    print("\n" + "=" * 60)
    print("训练完成总结")
    print("=" * 60)
    print(f"模型类型: {args.model}")
    print(f"训练轮数: {config.epochs}")
    print(f"随机数种子: {config.seed}")
    print(f"最终保存路径: {config.save_path}")
    print(f"提前终止配置: 耐心值={config.patience}, 最小损失变化={config.min_delta}")
    print(f"提前终止功能: {'启用' if config.early_stop else '禁用'}")

    if args.resume:
        print(f"恢复训练模式: {'启用'}")
        if args.checkpoint:
            print(f"指定检查点文件: {args.checkpoint}")
    else:
        print("恢复训练模式: 禁用")

    # 检查是否存在最佳模型
    best_model_path = os.path.join(config.save_path, 'best_model.pth')
    if os.path.exists(best_model_path):
        print("最佳模型已保存为: best_model.pth")
    else:
        print("警告: 未找到最佳模型文件")

    # 检查是否存在best_epoch文件
    best_epoch_path = os.path.join(config.save_path, 'best_epoch.pth')
    if os.path.exists(best_epoch_path):
        print("统一最佳权重文件: best_epoch.pth")
    else:
        print("警告: 未找到统一最佳权重文件")

    # 检查是否存在检查点
    latest_checkpoint = find_latest_checkpoint()
    if latest_checkpoint:
        print(f"最新检查点: {os.path.basename(latest_checkpoint)}")
    else:
        print("警告: 未找到检查点文件")

    print("=" * 60)


# 主函数
if __name__ == "__main__":
    print(f"使用设备: {config.device}")
    print(f"选择模型: {args.model}")
    print(f"随机数种子: {config.seed}")
    print(f"训练数据量: {len(train_dataset)}")
    print(f"批次大小: {config.batch_size}")
    print(f"模型保存路径: {config.save_path}")
    print(f"时域损失权重: {config.spatial_weight}")

    if config.early_stop:
        print(f"提前终止配置: 耐心值={config.patience} epoch, 最小改进阈值={config.min_delta}")
    else:
        print("提前终止功能: 禁用")

    if args.resume:
        print(f"\n恢复训练模式: {'启用'}")
        if args.checkpoint:
            print(f"指定检查点文件: {args.checkpoint}")
        else:
            print("将尝试自动查找最新检查点")

    train()
    training_summary()
