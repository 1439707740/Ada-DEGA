================================================================================
  Ada-DEGA 论文材料清单
  整理日期: 2026-06-02
================================================================================

本文件夹包含撰写《Ada-DEGA: 基于自适应设计先验嵌入与特征正交解耦的
可解释图像美学评价框架》论文所需的全部材料。

================================================================================
  文件夹结构
================================================================================

Ada-DEGA论文材料/
├── 论文初稿_Ada_DEGA.md              ← 最终论文（362行，约1.2万字）
├── checkpoint/
│   └── best_model_p0_fix.pth          ← P0 fix 最佳模型权重 (347MB, epoch 34)
├── 代码/
│   ├── ada_dega_model.py              ← 模型完整代码（P0 fix 版本）
│   ├── run_p0_fix.py                  ← P0 fix 训练脚本
│   └── test_p0_fix.py                 ← 测试评估脚本
├── 实验数据/
│   ├── test_results_p0_fix.json       ← P0 fix 测试结果（成功版，SRCC 0.693）
│   ├── test_results_old_mlp_fusion.json ← MLP融合版测试结果（消融对比，SRCC 0.044）
│   ├── test_output_old_models.txt     ← 旧版 ViT/R50 完整测试输出
│   ├── training_log_p0_fix.txt        ← P0 fix 完整训练日志（53 epochs）
│   ├── training_log_vit_old.txt       ← 旧版 ViT MLP融合训练日志（消融参考）
│   ├── 数据校验报告.md                ← 23项指标逐项比对论文 vs 实测
│   └── training_plots/                ← P0 fix 全部53张训练曲线图
│       ├── dashboard_epoch_0001.png
│       ├── ...（中间省略）
│       └── dashboard_epoch_0053.png
├── 参考资料/
│   └── 00_ResNet50_AADB_Models_Summary.md ← SOTA基准 + AADB数据集说明
└── README.txt                         ← 本文件

================================================================================
  核心实验数据速查
================================================================================

P0 Fix (直接加权求和) — 成功版:
  Test SRCC:  0.6926  [95% CI: 0.6583, 0.7252]  (论文写 0.693 [0.658, 0.725])
  Test PLCC:  0.6946  [95% CI: 0.6630, 0.7250]  (论文写 0.695 [0.663, 0.725])
  Val SRCC:   0.6204 (best, epoch 34)
  Attr Avg:   0.4115
  cos_sim:    0.1160 (从 epoch1 的 0.271 降至此处，降幅 58.7%)

  Top-5 属性 SRCC [95% CI]:
    vivid_color:           0.7076 [0.6739, 0.7393]
    object_emphasis:       0.6289 [0.5893, 0.6660]
    interesting_content:   0.5552 [0.5093, 0.5988]
    color_harmony:         0.4778 [0.4275, 0.5259]
    good_lighting:         0.4640 [0.4109, 0.5131]

  Top-3 融合权重:
    good_lighting:         0.2090
    shallow_depth_of_field: 0.1378
    interesting_content:   0.1182

MLP 融合版 (消融对比) — 失败版（论文 4.5 节取 ResNet-50 以对齐 backbone）:
  ResNet-50 + MLP: Test SRCC 0.0417 (论文写 0.042)
  ViT-B/16 + MLP:  Test SRCC 0.0441 (论文写 0.044)
  过拟合 gap: val SRCC 0.391 → test SRCC ~0.042 (gap = +0.349)

================================================================================
  论文与文件的对应关系
================================================================================

  论文章节           →  数据来源
  ──────────────────────────────────────────
  摘要               →  test_results_p0_fix.json
  3.5 融合机制        →  ada_dega_model.py (forward 方法)
  3.6 损失函数        →  ada_dega_model.py (AdaDEGALoss 类)
  4.2 对比表          →  test_results_p0_fix.json + 参考资料
  4.3 逐属性分析      →  test_results_p0_fix.json (per-attr SRCC + weights)
  4.4 训练动态        →  training_log_p0_fix.txt + training_plots/
  4.5 消融分析        →  test_results_p0_fix.json vs test_results_old_mlp_fusion.json
  4.6 错误分析        →  test_results_p0_fix.json (per-attr SRCC 强弱分布)
  5 讨论              →  综合以上所有数据

================================================================================
  复现步骤
================================================================================

1. 确保环境: Python 3.10+, PyTorch 2.x, CUDA 12.x, scipy, matplotlib
2. 下载 AADB 数据集至: C:\Users\14397\Downloads\Compressed\AADB\AADB\
3. 运行测试:
   cd "C:\Users\14397\Desktop\模型包 - 副本\最新-代"
   python -u test_p0_fix.py
4. 重新训练（可选，约 2-3 小时）:
   python -u run_p0_fix.py

================================================================================
