<img src="img/README_img/image-20260713213611479.png" alt="image-20260713213611479" style="zoom:67%;" />

1、创建环境

```
conda create -n snr_llie python=3.6 -y
conda activate snr_llie
pip install -r requirements.txt
```

2、下载数据：

- 根据当前的数据集目录，修改一下对应的yml

```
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
python train.py -opt options/train/LOLv1.yml --launcher none
python train.py -opt options/train/LOLv2_synthetic.yml --launcher none
python train.py -opt options/train/LOLv2_real.yml --launcher none
```

权重在

```
experiments/<实验名>/training_state/<iter>.state
experiments/<实验名>/models/<iter>_G.pth
```

4、测试

```
python test_LOLv1_v2_real.py -opt options/test/LOLv1.yml --checkpoint ./experiments/LOLv1_model/models/latest_G.pth

python test_LOLv1_v2_real.py -opt options/test/LOLv2_real.yml --checkpoint ./experiments/LOLv2_real_model/models/latest_G.pth

python test_LOLv2_synthetic.py -opt options/test/LOLv2_synthetic.yml --checkpoint ./experiments/LOLv2_synthetic_model/models/latest_G.pth
```



# LOLv1



# LOLv2-real



# LOLv2-syn



