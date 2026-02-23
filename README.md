# SimpleFusion (Jittor复现版)
Official Jittor Implementation of [SimpleFusion: A Simple Fusion Framework for Infrared and Visible Images](https://arxiv.org/abs/2406.19055) (PRCV 2024).  
本仓库完成了原论文PyTorch版本到**Jittor 1.3.8.1**的全流程迁移复现，保留原算法核心逻辑，解决了跨框架适配、工程化等关键问题，支持Windows/WSL跨平台运行。

## 📋 复现说明
### 复现目标
- 将原PyTorch版SimpleFusion迁移至Jittor框架，对齐核心算法逻辑与融合效果；
- 解决框架适配、维度错误、跨平台兼容等工程化问题；
- 基于LLVIP数据集完成端到端训练与测试，验证复现效果。

### 核心亮点
 严格对齐原论文损失函数与网络架构，无算法逻辑修改  
 解决Vgg16维度不匹配、Gram矩阵计算错误等6类核心问题  
 支持Windows/WSL跨平台路径兼容，适配RTX 4070 GPU环境  
 提供完整的训练/测试自动化流程，一键运行  
 训练数据集采用LLVIP

## 环境配置
### 1. 硬件环境（
- GPU：NVIDIA RTX 4070 (12GB)
- 系统：Ubuntu 22.04.5 LTS (WSL2) / Windows 10/11
- CUDA版本：11.7+（Jittor自动适配）

### 2. 软件依赖安装
```bash

conda create -n simplefusion_jittor python=3.8
conda activate simplefusion_jittor

pip install jittor==1.3.8.1

pip install opencv-python==4.8.1.78 numpy==1.24.4 scipy==1.10.1 tqdm==4.66.1 torch==1.12.1