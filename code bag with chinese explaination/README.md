# Federated-Learning-Pytorch

This repo contains code accompaning the following papers (and more to come), 

1. Federated Functional Gradient Boosting (Shen et al., AISTATS 2022).
2. An Agnostic Approach to Federated Learning with Class Imbalance (Shen et al., ICLR 2022).

It includes code for running the multiclass image classification experiments in the Federated Learning paradigm.
A few different settings are considered, including standard Federated Learning, Functional Federated Learning, and Constrained Federated Learning.
The implementation is based on pytorch. To support acceleration with multiple GPUs, we use ray.

To replicate the experiments presented in (Shen et al., AISTATS 2022), please check ``scripts/AISTATS2022-EMNIST.sh``.

## Usage

To run experiments in the standard setting of Federated Learning, please use run_FL.py. For example,

```
python run_FL.py --dataset emnist-digit --homo_ratio 0.1 --n_workers_per_round 100\
  --reduce_to_ratio .1 --use_ray\
  --learner fed-pd --local_lr 5e-2\
  --n_global_rounds 100 --loss_fn cross-entropy-loss --model convnet\
  --n_workers 100 --eval_freq 1 --eta 10\
  --client_step_per_epoch 10 --use_gradient_clip --local_epoch 20\
  --dense_hid_dims 120-84 --conv_hid_dims 64-64
```

To run experiments in the setting of Functional Federated Learning, please use run_FFL.py. For example,

```
python run_FFL.py --device cuda --use_ray --n_global_rounds 20\
  --test_batch_size 1000 --learner ffgb-d --dataset emnist-letter\
  --dataset_distill emnist-digit --homo_ratio .1 --n_workers 100 --n_workers_per_round 100\
  --functional_lr 10 --f_l2_reg 5e-3 --local_steps 1\
  --weak_learner_epoch 120 --weak_learner_lr 1e-3 --weak_learner_weight_decay 0\
  --distill_oracle l2 --distill_oracle_epoch 10 --distill_oracle_lr 1e-3\
   --distill_oracle_weight_decay 0 --dense_hid_dims 120-84 --conv_hid_dims 64-64\
```

To run experiments in the setting of Constrained Federated Learning, please use run_PD_FL.py

```
python run_PD_FL.py
```

## Structure of the Code

Another goal of this repo is to provide a template of the optimization methods for Federated Learning.

Structure of the code:

1. load configuration
2. prepare the local datasets
3. prepare logger, local objective function
4. run FL
5. save model

To adapt the current template to your algorithm, simply implement the following five functions:

1. server_init
2. client_init
3. clients_step
4. server_step
5. clients_update

# 联邦学习-Pytorch

该仓库包含以下论文的代码（以及更多后续内容）：

1. 联邦功能梯度提升（Shen 等，AISTATS 2022）。
2. 一种处理类别不平衡的不可知联邦学习方法（Shen 等，ICLR 2022）。

本仓库包含了在联邦学习范式下运行多类图像分类实验的代码。考虑了几种不同的设置，包括标准联邦学习、功能联邦学习和约束联邦学习。实现基于PyTorch。为了支持多GPU加速，我们使用了Ray。

要复现 (Shen 等，AISTATS 2022) 中的实验，请查看 `scripts/AISTATS2022-EMNIST.sh`。

## 使用方法

要在标准联邦学习设置中运行实验，请使用 `run_FL.py`。例如：

```
python run_FL.py --dataset emnist-digit --homo_ratio 0.1 --n_workers_per_round 100\
  --reduce_to_ratio .1 --use_ray\
  --learner fed-pd --local_lr 5e-2\
  --n_global_rounds 100 --loss_fn cross-entropy-loss --model convnet\
  --n_workers 100 --eval_freq 1 --eta 10\
  --client_step_per_epoch 10 --use_gradient_clip --local_epoch 20\
  --dense_hid_dims 120-84 --conv_hid_dims 64-64
```

要在功能联邦学习设置中运行实验，请使用 `run_FFL.py`。例如：bash

```
python run_FFL.py --device cuda --use_ray --n_global_rounds 20\
  --test_batch_size 1000 --learner ffgb-d --dataset emnist-letter\
  --dataset_distill emnist-digit --homo_ratio .1 --n_workers 100 --n_workers_per_round 100\
  --functional_lr 10 --f_l2_reg 5e-3 --local_steps 1\
  --weak_learner_epoch 120 --weak_learner_lr 1e-3 --weak_learner_weight_decay 0\
  --distill_oracle l2 --distill_oracle_epoch 10 --distill_oracle_lr 1e-3\
   --distill_oracle_weight_decay 0 --dense_hid_dims 120-84 --conv_hid_dims 64-64\
```

要在约束联邦学习设置中运行实验，请使用 `run_PD_FL.py`

```

```

## 代码结构

本仓库的另一个目标是提供一个联邦学习优化方法的模板。

代码结构：

1. 加载配置
2. 准备本地数据集
3. 准备日志记录器和本地目标函数
4. 运行联邦学习（FL）
5. 保存模型

要将当前模板适应你的算法，只需实现以下五个函数：

1. server_init（服务器初始化）
2. client_init（客户端初始化）
3. clients_step（客户端步骤）
4. server_step（服务器步骤）
5. clients_update（客户端更新）
