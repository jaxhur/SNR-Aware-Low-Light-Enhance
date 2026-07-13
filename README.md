<img src="img/README_img/image-20260713213611479.png" alt="image-20260713213611479" style="zoom:67%;" />

1、创建环境

原始（仅作记录，不能搭配当前 `requirements.txt` 执行）：

```
conda create -n snr_llie python=3.6 -y
conda activate snr_llie

git clone https://github.com/jaxhur/SNR-Aware-Low-Light-Enhance.git
cd ./SNR-Aware-Low-Light-Enhance
pip install -r requirements.txt

pip install gdown tensorboardX
apt install -y unzip

# 
apt-get update
apt-get install -y libsm6 libxext6 libxrender1 libgl1 libglib2.0-0
python -c "import cv2; print(cv2.__version__)"
```

> PyTorch `1.2.0` 使用的是很旧的 CUDA 10 系列；若服务器是 RTX 40/50 系、A100/H100 等新 GPU，兼容性风险很高。RTX 4080 SUPER 的算力 `sm_89` 与 PyTorch 1.2.0 自带 CUDA 10.0 不兼容。只能使用20系列显卡，不能使用30\40\50系列😅；让ai升级一下
>
>

新的

```bash
# 新环境必须使用 Python 3.10；不要在原 Python 3.6 环境内直接升级。
conda create -n snr_llie_4080 python=3.10 -y
conda activate snr_llie_4080

git clone https://github.com/jaxhur/SNR-Aware-Low-Light-Enhance.git
cd ./SNR-Aware-Low-Light-Enhance
python -m pip install --upgrade pip
pip install -r requirements.txt

# 仅用于下载数据；OpenCV 已使用 headless 版本，不再需要 libSM/libGL 系统库。
pip install gdown
apt-get update && apt-get install -y unzip

# 必须先通过此检查，再启动训练；预期显示 RTX 4080 SUPER 和 cuda:0。
python -c "import torch; x=torch.zeros(1, device='cuda'); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), x.device)"
```

> 新版 `requirements.txt` 使用 PyTorch `2.2.2+cu121` 与 torchvision `0.17.2+cu121`，可在 RTX 4080 SUPER 上运行；只需要宿主机 NVIDIA 驱动支持 CUDA 12.1，不需要另装系统 CUDA Toolkit。

2、下载数据：

- 根据当前的数据集目录，修改一下对应的yml

```
cd ./data
# LOL-v1
gdown "https://drive.google.com/uc?id=1mAN3ll5wWwt1Xz0C7uio31-NJu-50S8Z"
# LOL-v2重命名
gdown "https://drive.google.com/uc?id=1L0UnJg6gZ4Eb7It2EuNxP0L3lQNmKMaP"

# 
unzip LOL-v1.zip -d LOL-v1
unzip LOL-v2-renamed.zip -d LOL-v2

rm LOL-v1.zip LOL-v2-renamed.zip

data/LOL-v1/our485/low
data/LOL-v1/our485/high
data/LOL-v1/eval15/low
data/LOL-v1/eval15/high

data/LOL-v2/Synthetic/Train/Low
data/LOL-v2/Synthetic/Train/Normal
data/LOL-v2/Synthetic/Test/Low
data/LOL-v2/Synthetic/Test/Normal

data/LOL-v2/Real_captured/Train/Low
data/LOL-v2/Real_captured/Train/Normal
data/LOL-v2/Real_captured/Test/Low
data/LOL-v2/Real_captured/Test/Normal
```

3、训练：

- 默认均为 600,000 iter、128×128 patch、Adam、初始学习率 `4e-4`，并每 5,000 iter 保存模型

```
cd ../
# 单卡训练：指定容器内可见的第 0 张 GPU。
CUDA_VISIBLE_DEVICES=0 python train.py -opt options/train/LOLv1.yml --launcher none
CUDA_VISIBLE_DEVICES=0 python train.py -opt options/train/LOLv2_synthetic.yml --launcher none
CUDA_VISIBLE_DEVICES=0 python train.py -opt options/train/LOLv2_real.yml --launcher none
```

权重在

```
experiments/<实验名>/training_state/<iter>.state
experiments/<实验名>/models/<iter>_G.pth

models/<iter>_G.pth              # 每 5000 iter 权重
models/latest_G.pth              # 训练结束权重
training_state/<iter>.state      # 断点续训状态
train_<实验名>.log               # 训练日志，含 loss、PSNR、SSIM、ETA
val_images/                      # 框架预留验证图片目录
```

4、测试

```
CUDA_VISIBLE_DEVICES=0 python test_LOLv1_v2_real.py -opt options/test/LOLv1.yml --checkpoint ./experiments/LOLv1_model/models/latest_G.pth

CUDA_VISIBLE_DEVICES=0 python test_LOLv1_v2_real.py -opt options/test/LOLv2_real.yml --checkpoint ./experiments/LOLv2_real_model/models/latest_G.pth

CUDA_VISIBLE_DEVICES=0 python test_LOLv2_synthetic.py -opt options/test/LOLv2_synthetic.yml --checkpoint ./experiments/LOLv2_synthetic_model/models/latest_G.pth
```



```
test_result/LOLv1/
test_result/LOLv2_synthetic/
test_result/LOLv2_real/

images/input/     # 低照度输入图
images/output/    # 模型增强结果图
images/GT/        # 正常曝光 GT 图
metric.csv        # PSNR、SSIM、LPIPS、Params(M)、TFLOPs(G)
test.log          # 测试日志与指标输出
```



# LOLv1



# LOLv2-real



# LOLv2-syn



