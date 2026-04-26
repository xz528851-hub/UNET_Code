import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import segyio
from tqdm import tqdm
import argparse
from torch.utils.data import DataLoader
from train import Config, SeismicDataset  # 复用配置和数据集类

# 设置中文字体
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]


def create_segy(data, save_path, dx=100, dt=1000, sample_count=10000):
    """
    将地震数据保存为SEGY格式
    :param data: 输入数据，形状为(时间采样数, 道数)
    :param save_path: 保存路径
    :param dx: 道间距（米）
    :param dt: 采样间隔（微秒）
    :param sample_count: 采样点数
    """
    # 创建SEGY文件规范
    spec = segyio.spec()
    spec.samples = list(range(data.shape[0]))  # 时间采样点
    spec.format = 5  # 32位浮点数
    spec.tracecount = data.shape[1]  # 道数

    # 创建并写入SEGY文件
    with segyio.create(save_path, spec, dt) as f:
        # 写入数据道
        for i in range(data.shape[1]):
            f.trace[i] = data[:, i]

            # 设置道头信息
            f.header[i][segyio.TraceField.FieldRecord] = 1
            f.header[i][segyio.TraceField.TraceNumber] = i + 1
            f.header[i][segyio.TraceField.offset] = 0
            f.header[i][segyio.TraceField.GroupX] = i * dx  # 道位置
            f.header[i][segyio.TraceField.SourceX] = 0
            f.header[i][segyio.TraceField.TRACE_SAMPLE_INTERVAL] = dt
            f.header[i][segyio.TraceField.TRACE_SAMPLE_COUNT] = sample_count

            if (i + 1) % 100 == 0:
                print(f"已保存 {i + 1}/{data.shape[1]} 道")

    print(f"SEGY文件已保存至: {save_path}")


def stitch_patches(patches, original_shape, stride, patch_size):
    """
    将图像块拼接成完整图像
    :param patches: 图像块数组，形状为(N, 1, patch_size, patch_size)
    :param original_shape: 原始图像形状 (H, W)
    :param stride: 滑动步长
    :param patch_size: 块大小
    :return: 拼接后的完整图像
    """
    # 计算需要多少行和列
    num_rows = (original_shape[0] + patch_size - 1) // patch_size
    num_cols = (original_shape[1] + patch_size - 1) // patch_size
    # 创建一个与原始图像形状相同的数组，用于存储组合后的图像
    stitched_image = np.zeros(original_shape, dtype=patches[0].dtype)
    print(f"需要的图像块数量: {num_rows * num_cols}")
    print(f"实际的图像块数量: {np.shape(patches)[0]}")

    # 遍历所有图像块，将它们放回正确的位置
    for i in range(num_rows * num_cols):
        # 防止索引超出图像块数量
        if i >= len(patches):
            break

        # 计算行和列索引
        row_idx = i // num_cols
        col_idx = i % num_cols

        # 计算每个图像块在原始图像中的起始索引
        start_row = row_idx * stride
        start_col = col_idx * stride

        # 确保不要超出原始图像的边界
        end_row = min(start_row + patch_size, original_shape[0])
        end_col = min(start_col + patch_size, original_shape[1])

        # 获取当前块并裁剪到正确大小（去除通道维度）
        patch = patches[i].squeeze()
        height = end_row - start_row
        width = end_col - start_col

        # 将图像块赋值到正确的位置
        stitched_image[start_row:end_row, start_col:end_col] = patch[:height, :width]

    return stitched_image


def get_args():
    parser = argparse.ArgumentParser(description='UNet地震数据去噪测试脚本')
    # 添加freq-unet到模型选择
    parser.add_argument('--model', type=str, default='fma_unet',
                        choices=['unet'],
                        help='模型类型选择')
    # 支持从best_epoch文件加载
    parser.add_argument('--model_path', type=str,
                        default=r'experiments/model_fma-unet_sw_49.0_fw_800.0/best_epoch.pth',
                        help='模型权重文件路径，可以是best_epoch或best_model.pth')
    parser.add_argument('--save_dir', type=str,
                        default='denoise_results/model_fma-unet_sw_49.0_fw_800.0',
                        help='结果保存目录')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='测试批次大小')
    parser.add_argument('--original_shape', type=tuple, default=(4608, 2816),
                        help='原始地震数据形状 (高度, 宽度)')
    parser.add_argument('--patch_size', type=int, default=512,
                        help='图像块大小')
    parser.add_argument('--stride', type=int, default=512,
                        help='滑动步长')
    parser.add_argument('--dx', type=int, default=100,
                        help='道间距（米）')
    parser.add_argument('--dt', type=int, default=1000,
                        help='采样间隔（微秒）')
    return parser.parse_args()


def load_model(model_type, model_path, device):
    """根据模型类型加载模型"""
    # 支持加载best_epoch文件（无后缀）
    if os.path.isdir(model_path):
        # 如果提供的是目录，尝试找到最佳模型文件
        possible_files = ['best_epoch', 'best_model.pth']
        for fname in possible_files:
            candidate = os.path.join(model_path, fname)
            if os.path.exists(candidate):
                model_path = candidate
                print(f"找到模型文件: {model_path}")
                break
        else:
            raise FileNotFoundError(f"在目录 {model_path} 中未找到模型文件")

    # 加载检查点
    if model_path.endswith('best_epoch'):
        # 无后缀文件加载
        checkpoint = torch.load(model_path, map_location=device)
    else:
        # 标准pth文件加载
        checkpoint = torch.load(model_path, map_location=device)

    if model_type == 'unet':
        from model.unet import UNet
        model = UNet(n_channels=1, n_classes=1).to(device)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")

    # 加载模型权重
    model.load_state_dict(checkpoint['model_state_dict'])

    # 显示模型信息
    print(f"加载模型: {model_type}")
    print(f"训练轮数: {checkpoint['epoch']}")
    print(f"训练损失: {checkpoint['train_loss']:.6f}")
    print(f"空间权重: {checkpoint.get('spatial_weight', 'N/A')}")

    return model, checkpoint


def denoise_and_save(args):
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)

    # 加载测试数据
    test_dataset = SeismicDataset(phase='test')
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    print(f"测试数据量: {len(test_dataset)}")

    # 加载模型
    if not os.path.exists(args.model_path):
        # 尝试在目录中查找
        if os.path.isdir(args.model_path):
            # 如果提供的是目录，尝试找到最佳模型文件
            possible_files = ['best_epoch', 'best_model.pth']
            for fname in possible_files:
                candidate = os.path.join(args.model_path, fname)
                if os.path.exists(candidate):
                    args.model_path = candidate
                    print(f"找到模型文件: {args.model_path}")
                    break
            else:
                raise FileNotFoundError(f"在目录 {args.model_path} 中未找到模型文件")
        else:
            raise FileNotFoundError(f"未找到模型权重文件: {args.model_path}")

    model, checkpoint = load_model(args.model, args.model_path, Config.device)
    model.eval()

    # 存储所有去噪结果
    denoise_patches = []
    val_loss = 0.0

    with torch.no_grad():
        with tqdm(test_loader, unit='batch') as pbar:
            pbar.set_description("正在去噪")

            for batch_idx, (noisy, clean) in enumerate(pbar):
                noisy, clean = noisy.to(Config.device), clean.to(Config.device)


                output = model(noisy)

                # 计算损失
                criterion = nn.MSELoss()
                loss = criterion(output, clean)
                val_loss += loss.item()

                # 保存去噪结果
                denoise_patches.extend(output.cpu().numpy())

                pbar.set_postfix(loss=loss.item())

    # 计算平均损失
    avg_loss = val_loss / len(test_loader)
    print(f"测试集平均损失: {avg_loss:.6f}")

    # 拼接图像块
    print("正在拼接图像块...")
    whole_denoised = stitch_patches(denoise_patches, args.original_shape, args.stride, args.patch_size)
    print(f"拼接后的数据形状: {whole_denoised.shape}")

    # 保存拼接后的图像
    plt.figure(figsize=(12, 8))
    plt.imshow(whole_denoised, cmap='seismic', aspect='auto')
    plt.title(f'{args.model} 去噪后的完整地震数据')
    plt.colorbar(label='振幅')
    plt.tight_layout()
    plt.savefig(os.path.join(args.save_dir, 'whole_denoised.png'))
    plt.close()

    # 保存为SEGY文件
    sgy_path = os.path.join(args.save_dir, 'denoised_result.sgy')
    create_segy(whole_denoised, sgy_path, dx=args.dx, dt=args.dt, sample_count=args.original_shape[0])

    # 保存部分结果用于对比
    visualize_samples(denoise_patches[:5], test_dataset, args.save_dir, args.model)

    # 保存测试配置信息
    save_test_info(args, checkpoint, avg_loss)


def visualize_samples(denoise_patches, dataset, save_dir, model_type):
    """可视化部分去噪结果样本"""
    for i in range(len(denoise_patches)):
        # 获取对应的带噪声输入和干净目标
        noisy, clean = dataset[i]
        denoised = denoise_patches[i]

        plt.figure(figsize=(15, 5))

        # 带噪声输入
        plt.subplot(131)
        plt.imshow(noisy[0], cmap='seismic', aspect='auto')
        plt.title('带噪声数据')
        plt.colorbar()

        # 去噪输出
        plt.subplot(132)
        plt.imshow(denoised[0], cmap='seismic', aspect='auto')
        plt.title(f'{model_type} 去噪结果')
        plt.colorbar()

        # 干净目标
        plt.subplot(133)
        plt.imshow(clean[0], cmap='seismic', aspect='auto')
        plt.title('干净数据')
        plt.colorbar()

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'sample_{i}.png'))
        plt.close()

    print(f"样本对比图已保存至 {save_dir} 文件夹")


def save_test_info(args, checkpoint, test_loss):
    """保存测试配置信息"""
    info_file = os.path.join(args.save_dir, 'test_info.txt')
    with open(info_file, 'w', encoding='utf-8') as f:
        f.write("=" * 50 + "\n")
        f.write("测试配置信息\n")
        f.write("=" * 50 + "\n")
        f.write(f"模型类型: {args.model}\n")
        f.write(f"模型路径: {args.model_path}\n")
        f.write(f"测试损失: {test_loss:.6f}\n")
        f.write(f"训练轮数: {checkpoint['epoch']}\n")
        f.write(f"训练损失: {checkpoint['train_loss']:.6f}\n")
        f.write(f"空间权重: {checkpoint.get('spatial_weight', 'N/A')}\n")
        f.write(f"随机数种子: {checkpoint.get('seed', 'N/A')}\n")


        f.write(f"原始形状: {args.original_shape}\n")
        f.write(f"块大小: {args.patch_size}\n")
        f.write(f"步长: {args.stride}\n")
        f.write(f"批次大小: {args.batch_size}\n")

    print(f"测试配置信息已保存至: {info_file}")


if __name__ == "__main__":
    args = get_args()
    print(f"使用设备: {Config.device}")
    print(f"测试模型: {args.model}")
    print(f"模型路径: {args.model_path}")
    print(f"保存目录: {args.save_dir}")
    print("=" * 60)

    denoise_and_save(args)
