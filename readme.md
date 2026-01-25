## MOC代码运行及环境配置

## 1 环境配置

直接按照https://github.com/MCG-NJU/MOC-Detector进行配置即可
由于更新了模型backbone，所以不需要编译DCNv2算子

## 2 代码介绍

### 2.1 主要包含三个主要文件夹：

- data文件夹存放数据集
- experiment文件夹存放预训练参数和模型训练的结果
- src文件夹包括数据处理和模型训练的脚本，其中还包含一些指标计算和可视化脚本

### 2.2 src文件夹下

- datasets文件夹存放数据预处理及读取相关的代码；
- detector和inference文件夹存放推理相关代码；
- experiment文件夹存放实验结果；
- network、trainer文件夹存放网络相关代码；
- MOC_utils存放一些工具类；
- vis文件夹存放可视化代码以及可视化结果；

- ACT.py是计算精度的代码；
- det.py是验证代码；
- opts.py是参数代码；
- train.py是训练代码；

## 3.指令运行

运行代码是注意修改第二节的代码修改部分。

### 3.1 训练指令示例

可参考https://github.com/MCG-NJU/MOC-Detector/blob/master/readme/Train.md

注意修改对应的参数

```
python3 train.py --K 7 --exp_id Train_K7_rgb_coco --rgb_model ./experiment/test --batch_size 8 --master_batch -1 --lr 0.625e-4 --gpus 0 --num_workers 16 --num_epochs 20 --lr_step 6,8 --save_all --dataset newbasketball --pretrain_model multisports --resize_height 288 --resize_width 512 --val_epoch
```

### 3.2 验证指令示例

可参考https://github.com/MCG-NJU/MOC-Detector/blob/master/readme/Evaluation.md

注意修改对应的参数

```
##推理
python3 det.py --task normal --K 7 --gpus 0 --batch_size 8 --master_batch 8 --num_workers 4 --rgb_model ./experiment/smallnb_dla_v3/model_last.pth --inference_dir ./experiment/vis_smallnb_dla_v3 --flip_test  --dataset newbasketball --resize_width 512 --resize_height 512

python3 det.py --task normal --K 7 --N 10 --gpus 0 --batch_size 8 --master_batch 8 --num_workers 4 --rgb_model /root/MOC-Detector/src/experiment/smallnb_dla_v6/model_[13]_2024-04-24-06-14_best.pth --inference_dir ./experiment/new_metrics_vis_smallnb_dla_v6 --dataset newbasketball --flip_test --resize_width 512 --resize_height 288
##计算frameAP
python3 ACT.py --task frameAP --K 7 --th 0.5 --inference_dir ./experiment/vis_smallnb_dla_v3 --dataset newbasketball --resize_width 512 --resize_height 512

## 计算新指标
python3 ACT.py --task my --K 7 --th 0.5 --inference_dir ./experiment/new_metrics_vis_smallnb_dla_v6 --dataset newbasketball --resize_width 512 --resize_height 288
##建立管道
PYTHON3 ACT.py --task BuildTubes --K 7 --th 0.5 --inference_dir ./experiment/vis_smallnb_dla_v1 --dataset newbasketball --resize_width 512 --resize_height 512
##计算videoAP
ACT.py --task videoAP --K 7 --th 0.2 --inference_dir ./experiment/vis_smallnb_dla_v1 --dataset newbasketball --resize_width 512 --resize_height 512
```

### 3.3 可视化指令示例

可参考https://github.com/MCG-NJU/MOC-Detector/blob/master/readme/Visualization.md

注意修改对应的参数

```
python3 vis_det.py --DATA_ROOT ../../data/newbasketball_test_videos --inference_dir ./result_video/smallnb_dla_v1/test --dataset newbasketball --vname hlg1-2-2min.mp4 --rgb_model ../experiment/smallnb_dla_v1/model_last.pth --num_classes 1 --resize_height 512 --resize_width 512 
```

# 需要关注代码
## src/train.py 59-64行
通过opt.pretrain_model来控制使用的backbone
opt.pretrain_model = coco时用到yolo-v8-m作为哦backbone
opt.pretrain_model == 'multisports'时用到之前的投球检测的模型文件

```
    if opt.pretrain_model == 'coco':
        model = load_coco_pretrained_model(opt, model)
    elif opt.pretrain_model == 'multisports':
        model = load_multisports_pretrained_model(opt, model)
    else:
        model = load_imagenet_pretrained_model(opt, model)
```

## src/network/branch.py
原始moc有一个hm分支、一个mov分支、一个wh分支
在34-41行增加了一个hm分支（hm_2）

在forward方法中进行相应的调用

## src/trainer/moc_trainer.py
增加新的损失

## src/MOC_utils/model.py
145-155行 opt.arch用来控制导入的模型文件

## src/datasets/dataset/newbasketball.py
修改对应的标注文件路径和数据集路径（关键）

## src/datasets/init_dataset.py
第6行是修改后的dataloader
switch_dataset 表示可选的数据集，默认使用newbasketball即可