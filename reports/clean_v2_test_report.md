# Clean V2 模型独立测试报告

## 1. 模型基本信息

- 模型：YOLO11n Detect
- 模型版本：Clean V2
- 类别数量：8
- 输入权重：
  `runs/apple_orange_yolo11n_clean_v2/weights/best.pt`
- 数据集：
  `datasets/apple_orange_8`
- 测试图片数量：183
- 测试目标数量：190
- 测试集：test

## 2. 独立测试总体指标

| 指标 | 结果 |
|---|---:|
| Precision | 0.8431 |
| Recall | 0.7657 |
| mAP50 | 0.8421 |
| mAP50-95 | 0.7069 |

## 3. 各类别测试结果

| 类别 | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Apple_Overripe | 0.792 | 0.955 | 0.950 | 0.874 |
| Apple_Ripe | 0.775 | 0.750 | 0.863 | 0.721 |
| Apple_Rotten | 0.987 | 0.800 | 0.904 | 0.790 |
| Apple_Unripe | 0.941 | 0.839 | 0.934 | 0.893 |
| Orange_Overripe | 0.686 | 0.444 | 0.621 | 0.405 |
| Orange_Ripe | 0.975 | 1.000 | 0.995 | 0.777 |
| Orange_Rotten | 0.823 | 0.921 | 0.934 | 0.779 |
| Orange_Unripe | 0.766 | 0.417 | 0.536 | 0.416 |

## 4. 阶段性问题分析

1. 苹果四个类别整体表现较好。
2. 橘子过熟和未熟类别识别仍需优化。
3. 部分类别测试样本数量偏少，评估结果存在一定不确定性。
4. 已观察到非目标水果香蕉被误识别为橙子的现象。
5. 后续需要通过自采实物数据检验模型在真实传送带环境中的表现。

## 5. 当前阶段结论

Clean V2 暂时作为当前视觉项目的基线模型保留。

本次独立测试集不用于后续训练和调参。

后续工作：
- MaixCAM Pro 模型转换
- 设备端推理测试
- 视觉结果输出与接口封装
- 自采数据集训练与新模型对照

## 6. 相关模型文件

PyTorch：
`runs/apple_orange_yolo11n_clean_v2/weights/best.pt`

ONNX：
`deployment/onnx/apple_orange_yolo11n.onnx`

测试脚本：
`scripts/test_model.py`
