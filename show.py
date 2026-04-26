import numpy as np
import matplotlib.pyplot as plt
# 禁用图形界面，服务器专用
plt.switch_backend('Agg')

# 固定路径
noisy_path  = "/root/autodl-tmp/demo/dataset4.0/dataset4.0/train_batches/train_batch_0.npy"
denoised_path = "/root/autodl-tmp/demo/test_results/train_batch_0.npy"

# 加载数据
data = np.load(noisy_path)

noisy = data[0, 0, :, :]    # 纯二维 (256,256)
clean = data[1, 0, :, :]    # 纯二维 (256,256)
denoised = np.load(denoised_path)
denoised = denoised.reshape(256, 256) # 强制重塑

# 画图
plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.imshow(noisy, cmap='seismic')
plt.title("Noisy Data")

plt.subplot(1,3,2)
plt.imshow(denoised, cmap='seismic')
plt.title("Denoised Result")

plt.subplot(1,3,3)
plt.imshow(clean, cmap='seismic')
plt.title("Clean Data")

plt.tight_layout()
plt.savefig("comparison.png", dpi=300)
print("对比图已生成：comparison.png")