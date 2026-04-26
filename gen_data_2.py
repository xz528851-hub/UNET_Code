import os
import os.path as osp
import numpy as np
import tqdm
import segyio
import scipy.io

# 数据集的根目录（请确保路径正确）
dataset_name = r'D:\NETdata\UNET\UNET\dataset4.0\dataset4.0'

# 训练数据子目录（根据您的文件夹名称设置）
pure_path = osp.join(dataset_name, 'input')   # 存放带噪声数据（如 label*.mat）
have_path = osp.join(dataset_name, 'target')  # 存放干净数据（如 feature*.mat）

# 裁剪参数
train_size = 256       # 训练时裁剪大小（未使用，可忽略）
test_stride = 512      # 测试滑动步长
patch_size = 512       # 裁剪块大小

def read_mat_file(file_path):
    """统一读取.mat格式文件，自动检测变量名"""
    try:
        data = scipy.io.loadmat(file_path)
        # 过滤掉MATLAB系统变量（以__开头）
        filtered_data = {key: value for key, value in data.items()
                         if not key.startswith('__')}
        if len(filtered_data) == 0:
            print(f"文件 {file_path} 中没有找到有效变量")
            return None
        elif len(filtered_data) == 1:
            return list(filtered_data.values())[0]
        else:
            print(f"警告：文件 {file_path} 包含多个变量：{list(filtered_data.keys())}")
            print(f"将使用第一个变量：{list(filtered_data.keys())[0]}")
            return list(filtered_data.values())[0]
    except FileNotFoundError:
        print(f"文件 {file_path} 未找到")
        return None
    except Exception as e:
        print(f"读取文件 {file_path} 时出错：{e}")
        return None

def crop(ds, stride):
    """裁剪数据为patch（用于测试数据）"""
    if ds is None:
        return []
    patches = []
    # 计算需要填充的尺寸
    height_pad = ((patch_size - ds.shape[0] % patch_size) % patch_size)
    width_pad = ((patch_size - ds.shape[1] % patch_size) % patch_size)
    if height_pad > 0 or width_pad > 0:
        ds = np.pad(ds, ((0, height_pad), (0, width_pad)), mode='constant', constant_values=0)
    print(f"裁剪数据形状: {ds.shape}")
    if ds.shape[0] < patch_size or ds.shape[1] < patch_size:
        print(f"数据尺寸 {ds.shape} 小于 patch_size {patch_size}")
        return []
    for left in range(0, ds.shape[0] - patch_size + 1, stride):
        for top in range(0, ds.shape[1] - patch_size + 1, stride):
            patch = ds[left: left + patch_size, top: top + patch_size]
            patches.append(patch)
    return patches

def extract_number_from_filename(filename):
    """从文件名中提取数字编号"""
    base_name = osp.splitext(filename)[0]  # 去掉扩展名
    digits = ''.join(filter(str.isdigit, base_name))
    return int(digits) if digits else -1

def match_label_feature_files(pure_files, have_files):
    """匹配label/feature模式的文件对"""
    print("\n检测label/feature配对模式...")
    pure_label = [f for f in pure_files if f.lower().startswith('label')]
    have_feature = [f for f in have_files if f.lower().startswith('feature')]
    if not pure_label or not have_feature:
        print("未找到label/feature模式的文件")
        return [], []
    pure_label.sort(key=extract_number_from_filename)
    have_feature.sort(key=extract_number_from_filename)
    pure_dict = {extract_number_from_filename(f): f for f in pure_label}
    have_dict = {extract_number_from_filename(f): f for f in have_feature}
    common_nums = set(pure_dict.keys()) & set(have_dict.keys())
    pure_matched = [pure_dict[num] for num in sorted(common_nums)]
    have_matched = [have_dict[num] for num in sorted(common_nums)]
    print(f"label/feature模式找到 {len(pure_matched)} 对匹配文件")
    return pure_matched, have_matched

def match_same_name_files(pure_files, have_files):
    """匹配相同文件名模式的文件对"""
    print("\n检测相同文件名配对模式...")
    common_names = set(pure_files) & set(have_files)
    pure_matched = sorted([f for f in pure_files if f in common_names])
    have_matched = sorted([f for f in have_files if f in common_names])
    print(f"相同文件名模式找到 {len(pure_matched)} 对匹配文件")
    return pure_matched, have_matched

def process_file_pairs(pure_files, have_files, pure_path, have_path,
                       all_have_data, all_pure_data, pattern_name):
    """处理文件对并将数据添加到总列表中"""
    if not pure_files or not have_files:
        return 0
    count = 0
    for i in tqdm.trange(len(pure_files), desc=f"处理{pattern_name}模式"):
        pure_file = pure_files[i]
        have_file = have_files[i]
        pure_mat = read_mat_file(osp.join(pure_path, pure_file))
        have_mat = read_mat_file(osp.join(have_path, have_file))
        if pure_mat is None or have_mat is None:
            print(f"读取文件失败: {pure_file} 或 {have_file}")
            continue
        if pure_mat.shape != have_mat.shape:
            print(f"数据形状不匹配: {pure_file} {pure_mat.shape} vs {have_file} {have_mat.shape}")
            continue
        all_have_data.append(have_mat)
        all_pure_data.append(pure_mat)
        count += 1
        if count <= 3:
            print(f"{pattern_name}模式 - {have_file}: {have_mat.shape}, {pure_file}: {pure_mat.shape}")
    return count

def process_train_data():
    """处理训练数据，支持label/feature和相同文件名两种配对模式"""
    print('=' * 50)
    print("开始处理训练数据...")
    print(f"input目录: {pure_path}")
    print(f"target目录: {have_path}")

    # 检查目录是否存在
    if not osp.exists(pure_path):
        print(f"错误：input目录不存在 -> {pure_path}")
        print("请确认数据集已解压，且目录结构为：dataset4.0/input/ 和 dataset4.0/target/")
        return
    if not osp.exists(have_path):
        print(f"错误：target目录不存在 -> {have_path}")
        return

    # 获取所有.mat文件
    pure_files = [f for f in os.listdir(pure_path) if f.endswith('.mat')]
    have_files = [f for f in os.listdir(have_path) if f.endswith('.mat')]

    print(f"\ninput文件夹中找到 {len(pure_files)} 个 .mat 文件")
    print(f"target文件夹中找到 {len(have_files)} 个 .mat 文件")

    if not pure_files or not have_files:
        print("错误：至少一个目录中没有.mat文件")
        return

    all_have_data = []
    all_pure_data = []

    # 尝试label/feature配对
    label_pure, label_have = match_label_feature_files(pure_files, have_files)
    label_count = process_file_pairs(label_pure, label_have, pure_path, have_path,
                                     all_have_data, all_pure_data, "label/feature")

    # 剩余文件尝试相同文件名配对
    remaining_pure = list(set(pure_files) - set(label_pure))
    remaining_have = list(set(have_files) - set(label_have))
    same_pure, same_have = match_same_name_files(remaining_pure, remaining_have)
    same_count = process_file_pairs(same_pure, same_have, pure_path, have_path,
                                    all_have_data, all_pure_data, "相同文件名")

    total_pairs = label_count + same_count
    if total_pairs == 0:
        print("\n错误：未找到任何匹配的文件对！")
        print("请检查文件名是否符合以下任一规则：")
        print("  - input目录文件以'label'开头，target目录文件以'feature'开头，且编号相同")
        print("  - 两个目录中有相同文件名的文件")
        return

    print(f"\n总共找到 {total_pairs} 对训练数据：")
    print(f"  - label/feature模式: {label_count} 对")
    print(f"  - 相同文件名模式: {same_count} 对")

    # 转换为numpy数组
    have_array = np.array(all_have_data)  # shape: (N, H, W)
    pure_array = np.array(all_pure_data)  # shape: (N, H, W)
    print(f"\n合并后数据形状 - have: {have_array.shape}, pure: {pure_array.shape}")

    # 调整为模型需要的维度 (2, N, 1, H, W)
    data_pairs = np.stack([have_array, pure_array], axis=0)   # (2, N, H, W)
    data_pairs = np.expand_dims(data_pairs, axis=2)           # (2, N, 1, H, W)
    print(f"最终训练数据形状: {data_pairs.shape}")

    # 保存
    output_path = osp.join(dataset_name, 'train.npy')
    np.save(output_path, data_pairs)
    print(f"\n训练数据已保存至: {output_path}")

def read_segy(data_dir):
    """读取segy文件（简化版）"""
    try:
        with segyio.open(data_dir, 'r', ignore_geometry=True) as f:
            # 简单取第一个道集作为二维数据
            trace = f.trace[0]
            return trace  # 返回一维数组，实际应根据需要调整
    except Exception as e:
        print(f"读取segy文件失败 {data_dir}: {e}")
        return None

def process_test_data():
    """处理测试数据（如果test目录存在）"""
    print('=' * 50)
    print("开始处理测试数据...")
    test_path = osp.join(dataset_name, 'test')
    if not osp.exists(test_path):
        print(f"测试目录不存在: {test_path}，跳过测试数据处理。")
        return

    print(f"测试目录: {test_path}")
    test_list = sorted(os.listdir(test_path))
    print(f"找到 {len(test_list)} 个测试文件")

    all_patches = []
    for filename in tqdm.tqdm(test_list, desc="处理测试文件"):
        file_path = osp.join(test_path, filename)
        if filename.endswith(('.segy', '.sgy')):
            data = read_segy(file_path)
        elif filename.endswith('.mat'):
            data = read_mat_file(file_path)
        else:
            continue  # 忽略其他格式

        if data is not None:
            patches = crop(data, test_stride)
            all_patches.extend(patches)

    if not all_patches:
        print("未提取到任何测试数据块")
        return

    patches_array = np.array(all_patches)  # (N, patch_size, patch_size)
    print(f"测试数据块总数: {patches_array.shape[0]}, 每块大小: {patches_array.shape[1:]}")

    # 调整为模型需要的维度 (1, N, 1, patch_size, patch_size)
    patches_array = np.expand_dims(patches_array, axis=0)  # 添加批次维度
    patches_array = np.expand_dims(patches_array, axis=2)  # 添加通道维度
    print(f"最终测试数据形状: {patches_array.shape}")

    output_path = osp.join(dataset_name, 'test.npy')
    np.save(output_path, patches_array)
    print(f"测试数据已保存至: {output_path}")

if __name__ == "__main__":
    # 处理训练数据
    process_train_data()
    # 处理测试数据（如果test目录存在则处理）
    process_test_data()
    print("\n" + "="*50)
    print("所有处理完成！")