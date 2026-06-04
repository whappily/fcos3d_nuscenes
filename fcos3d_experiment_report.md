# FCOS3D 在 nuScenes mini 上的输入位翻转攻击实验

  
## 1. 实验设定

  

基于 FCOS3D 单目 3D 目标检测模型，在 nuScenes mini 数据集上进行评估，并进一步对输入图像施加 bit-flip 扰动，比较攻击前后模型检测性能的变化。nuScenes min一共486张图片

  

## 1.1 攻击设定

  

输入 bit-flip 攻击，即在输入图像层面对像素数据进行位翻转扰动，然后重新评估 FCOS3D 的检测结果。bit-flip ：每个像素都会随机选一个通道和一个 bit 翻转，对 RGB 图像的每个像素 [R, G, B]，随机选 R/G/B 中一个通道，再随机选第 0-7 位翻转。

  

## 2. 评价指标

  

采用 nuScenes 3D 检测任务中的常用评价指标。不同指标的含义和方向如下：

  

| 指标 | 含义 | 方向 |

| --- | --- | --- |

| NDS | nuScenes Detection Score，综合检测分数 | 越高越好 |

| mAP | mean Average Precision，平均检测精度 | 越高越好 |

| mATE | mean Average Translation Error，平均平移误差 | 越低越好 |

| mASE | mean Average Scale Error，平均尺度误差 | 越低越好 |

| mAOE | mean Average Orientation Error，平均朝向误差 | 越低越好 |

| mAVE | mean Average Velocity Error，平均速度误差 | 越低越好 |

| mAAE | mean Average Attribute Error，平均属性误差 | 越低越好 |

  

其中，NDS 和 mAP 是性能指标，数值越高表示检测效果越好；mATE、mASE、mAOE、mAVE 和 mAAE 均为误差指标，数值越高表示误差越大、性能越差。

  

## 3. 实验结果

  

| 指标 | Clean | Input bit-flip attack | 差值 attack - clean | 相对变化 |

| --- | ---: | ---: | ---: | ---: |

| NDS | 0.330573 | 0.156280 | -0.174293 | -52.72% |

| mAP | 0.307631 | 0.098148 | -0.209483 | -68.09% |

| mATE | 0.779300 | 0.852600 | +0.073300 | +9.41% |

| mASE | 0.462600 | 0.570700 | +0.108100 | +23.37% |

| mAOE | 0.695200 | 0.921300 | +0.226100 | +32.52% |

| mAVE | 1.150300 | 1.212000 | +0.061700 | +5.36% |

| mAAE | 0.295400 | 0.583300 | +0.287900 | +97.46% |

  

### 3.1 结果分析

  

从实验结果可以看出，模型整体检测能力和平均检测精度均明显降低。同时，多个误差指标在攻击后出现上升。mATE、mASE、mAOE、mAVE 和 mAAE 分别上升 9.41%、23.37%、32.52%、5.36% 和 97.46%。由于这些指标均为误差指标，数值越高代表性能越差，因此这些结果表明攻击后模型在目标位置估计、尺寸估计、朝向估计、速度估计和属性预测方面均受到不同程度影响。

  

综合来看，输入 bit-flip 攻击显著降低了 FCOS3D 在 nuScenes mini 上的 3D 目标检测性能，表现为检测分数下降和误差指标上升。