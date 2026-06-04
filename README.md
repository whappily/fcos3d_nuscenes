# FCOS3D nuScenes Mini

FCOS3D 在 nuScenes mini 上的 clean evaluation 和 input bit-flip attack 实验。

## 文件下载

这些目录需要本地存在，需要自行下载。

```text
datasets/nuscenes_mini/      # nuScenes mini 数据
checkpoints/                 # FCOS3D .pth 权重
mmdetection3d-main/          # MMDetection3D 源码
```

### 1. 下载 nuScenes mini 数据集

去 nuScenes 官网注册/登录并下载 `v1.0-mini.tgz`：

```text
https://www.nuscenes.org/download
```

下载后放到：

```text
datasets/nuscenes_mini/v1.0-mini.tgz
```

脚本第一次运行时会自动解压并生成 `nuscenes_infos_*.pkl`。

### 2. 下载 FCOS3D 权重

```bash
mkdir -p checkpoints
wget -O checkpoints/fcos3d_r101_caffe_fpn_gn-head_dcn_2x8_1x_nus-mono3d_finetune_20210717_095645-8d806dc2.pth \
  https://download.openmmlab.com/mmdetection3d/v0.1.0_models/fcos3d/fcos3d_r101_caffe_fpn_gn-head_dcn_2x8_1x_nus-mono3d_finetune/fcos3d_r101_caffe_fpn_gn-head_dcn_2x8_1x_nus-mono3d_finetune_20210717_095645-8d806dc2.pth
```

### 3. 下载 MMDetection3D 源码

```bash
git clone https://github.com/open-mmlab/mmdetection3d.git -b dev-1.x mmdetection3d-main
```

如果环境里还没装 OpenMMLab 依赖，按官方文档安装 `mmengine`、`mmcv`、`mmdet`、`mmdet3d` 后再运行。

最终至少应该有：

```text
datasets/nuscenes_mini/v1.0-mini.tgz
checkpoints/fcos3d_r101_caffe_fpn_gn-head_dcn_2x8_1x_nus-mono3d_finetune_20210717_095645-8d806dc2.pth
mmdetection3d-main/configs/fcos3d/fcos3d_r101-caffe-dcn_fpn_head-gn_8xb2-1x_nus-mono3d_finetune.py
```

## 运行

先进入目录：

```bash
cd fcos3d_nuscenes
```

干净样本评估：

```bash
python eval_fcos3d_nuscenes_mini.py
```

输入 bit-flip 攻击评估：

```bash
python attack_input_bitflip_py313.py
```

结果会写到：

```text
fcos3d_nuscenes_mini_metrics.txt
attack_input_bitflip/input_bitflip_metrics.txt
work_dirs/
```

