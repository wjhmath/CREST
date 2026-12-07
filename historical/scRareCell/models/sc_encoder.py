"""
sc_encoder.py — scRareCell 编码器

代码来源：
  1. PruneLinear        ← ConMix: models/resnet_prune.py → class prune_conv2d
  2. batch_norm_multiple ← ConMix: models/resnet_prune_multibn.py → class batch_norm_multiple（零修改复制）
  3. ScEncoder          ← 架构: scDeepCluster scDeepCluster.py → buildNetwork + _enc_mu
                          接口: ConMix models/resnet_s_cifar_prune_multibn.py → ResNet_s（forward/set_prune_flag）
                          层模式: ConMix models/resnet_prune_multibn.py → proj_head（fc+bn+relu）

接口兼容性：
  - prune/mask.py: 通过 hasattr(module, "prune_mask") 检测 → PruneLinear 有此属性 ✓
  - prune/prune_simCLR.py: 调用 model.set_prune_flag(True/False) → ScEncoder 有此方法 ✓
  - ConMix.py: 调用 model(x) 返回 [batch, z_dim] → ScEncoder.forward 满足 ✓
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init


# =============================================================================
# PruneLinear
# =============================================================================
#
# >>>>>>>>>> ConMix 原版（models/resnet_prune.py 第27-41行）<<<<<<<<
#
# class prune_conv2d(nn.Conv2d):
#     def __init__(self, *args, **kwargs):
#         super(prune_conv2d, self).__init__(*args, **kwargs)
#         self.prune_mask = torch.ones(list(self.weight.shape))
#         self.prune_flag = False
#
#     def forward(self, input):
#         if not self.prune_flag:
#             weight = self.weight
#         else:
#             weight = self.weight * self.prune_mask
#         return self._conv_forward(input, weight, bias=None)
#
#     def set_prune_flag(self, flag):
#         self.prune_flag = flag
#
# >>>>>>>>>> 改动清单 <<<<<<<<
# 1. nn.Conv2d → nn.Linear
# 2. self._conv_forward(input, weight, bias=None) → F.linear(input, weight, self.bias)
#    原因：_conv_forward 是 Conv2d 的内部方法，Linear 没有；
#    原版所有 prune_conv2d 都用 bias=False，所以写死 bias=None；
#    我们有些层需要 bias，所以用 self.bias（nn.Linear 自己管理 bias）
# 3. 其他全部保留不动
#

class PruneLinear(nn.Linear):
    def __init__(self, *args, **kwargs):
        super(PruneLinear, self).__init__(*args, **kwargs)
        self.register_buffer("prune_mask", torch.ones(list(self.weight.shape)))  # register_buffer确保保存到state_dict
        self.prune_flag = False                                 # 与 prune_conv2d 一致

    def forward(self, input):
        if not self.prune_flag:                                 # 与 prune_conv2d 一致
            weight = self.weight
        else:
            weight = self.weight * self.prune_mask              # 与 prune_conv2d 一致
        return F.linear(input, weight, self.bias)               # 改动：_conv_forward → F.linear

    def set_prune_flag(self, flag):
        self.prune_flag = flag                                  # 与 prune_conv2d 一致


# =============================================================================
# batch_norm_multiple（零修改复制）
# =============================================================================
#
# >>>>>>>>>> ConMix 原版（models/resnet_prune_multibn.py）<<<<<<<<
# 以下代码与原版完全一致，一个字都没改。
# ConMix 的 proj_head 已经用 batch_norm_multiple(nn.BatchNorm1d, ...) 调用过，
# 所以传入 nn.BatchNorm1d 是原版已支持的用法。
#

class batch_norm_multiple(nn.Module):
    def __init__(self, norm, inplanes, bn_names=None):
        super(batch_norm_multiple, self).__init__()

        # if no bn name input, by default use single bn
        self.bn_names = bn_names
        if self.bn_names is None:
            self.bn_list = norm(inplanes)
            return

        len_bn_names = len(bn_names)
        self.bn_list = nn.ModuleList([norm(inplanes) for _ in range(len_bn_names)])
        self.bn_names_dict = {bn_name: i for i, bn_name in enumerate(bn_names)}
        return

    def forward(self, x):
        out = x[0]
        name_bn = x[1]

        if name_bn is None:
            out = self.bn_list(out)
        else:
            bn_index = self.bn_names_dict[name_bn]
            out = self.bn_list[bn_index](out)

        return out


# =============================================================================
# _weights_init（零修改复制）
# =============================================================================
#
# >>>>>>>>>> ConMix 原版（models/resnet_s_cifar_prune_multibn.py 第30-32行）<<<<<<<<
# PruneLinear 是 nn.Linear 的子类，isinstance(m, nn.Linear) 为 True，
# 所以原版函数自动适配，零修改。
#

def _weights_init(m):
    classname = m.__class__.__name__
    if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
        init.kaiming_normal_(m.weight)


# =============================================================================
# ScEncoder
# =============================================================================
#
# >>>>>>>>>> 架构来源：scDeepCluster（github.com/ttgump/scDeepCluster_pytorch）<<<<<<<<
#
# scDeepCluster 的编码器构建方式：
#   self.encoder = buildNetwork([input_dim] + encodeLayer, activation="relu")
#   self._enc_mu = nn.Linear(encodeLayer[-1], z_dim)
#
#   def buildNetwork(layers, network_type, activation="relu"):
#       net = []
#       for i in range(1, len(layers)):
#           net.append(nn.Linear(layers[i - 1], layers[i]))
#           if activation == "relu":
#               net.append(nn.ReLU())
#       return nn.Sequential(*net)
#
# 默认 encodeLayer=[256, 64], z_dim=32，展开后为：
#   Linear(input_dim, 256) → ReLU → Linear(256, 64) → ReLU → Linear(64, 32)
#
# >>>>>>>>>> 接口来源：ConMix ResNet_s（models/resnet_s_cifar_prune_multibn.py）<<<<<<<<
#
# ResNet_s.__init__ 中：
#   self.prune_flag = False                      ← 我们保留
#   self.bn_names = bn_names                     ← 我们保留
#   self.conv1 = prune_conv2d(...)               ← 我们用 PruneLinear 替代
#   self.bn1 = batch_norm_multiple(nn.BatchNorm2d, ..., bn_names=bn_names)
#                                                ← 我们用 nn.BatchNorm1d 替代 2d
#   self.apply(_weights_init)                    ← 我们保留
#
# ResNet_s.forward 中：
#   if self.prune_flag: bn_name = "prune"
#   else:               bn_name = "nonprune"     ← 我们保留此路由逻辑
#   x = self.conv1(x)
#   x = self.bn1([x, bn_name])
#   x = F.relu(x)                               ← 我们保留此 fc→bn→relu 模式
#
# ResNet_s.set_prune_flag 中：
#   self.prune_flag = flag
#   for module in [self.conv1,]:
#       module.set_prune_flag(flag)
#   for stage in [self.layer1, ...]:             ← 我们简化为直接遍历 fc1/fc2/fc3
#
# >>>>>>>>>> 层结构来源：ConMix proj_head（models/resnet_prune_multibn.py）<<<<<<<<
#
# proj_head.__init__（twoLayerProj=False 时）：
#   self.fc1 = nn.Linear(ch, ch)                         ← 有 bias
#   self.bn1 = batch_norm_multiple(nn.BatchNorm1d, ch, bn_names)
#   self.fc2 = nn.Linear(ch, ch, bias=False)              ← 无 bias
#   self.bn2 = batch_norm_multiple(nn.BatchNorm1d, ch, bn_names)
#   self.fc3 = nn.Linear(ch, output_ch, bias=False)       ← 无 bias
#   self.bn3 = batch_norm_multiple(nn.BatchNorm1d, output_ch, bn_names)
#   self.relu = nn.ReLU(inplace=True)
#
# proj_head.forward（twoLayerProj=False 时）：
#   x = self.fc1(x) → self.bn1([x, bn_name]) → self.relu(x)
#   x = self.fc2(x) → self.bn2([x, bn_name]) → self.relu(x)
#   x = self.fc3(x) → self.bn3([x, bn_name])             ← 最后一层：有BN无ReLU
#   return x
#
# >>>>>>>>>> 改动清单（相对原版 ConMix + scDeepCluster）<<<<<<<<
# 1. prune_conv2d → PruneLinear：基因数据无空间结构，不需要卷积
# 2. ResNet的4个stage → 3层PruneLinear：采用scDeepCluster的[256,64,32]
# 3. nn.BatchNorm2d → nn.BatchNorm1d：全连接层输出是1D
# 4. self.normalize(x)（ImageNet标准化）→ 删除：预处理在Dataset中完成
# 5. avgpool + flatten → 删除：全连接输出已是1D
# 6. proj_head 的 nn.Linear → PruneLinear：原版proj_head不参与剪枝，
#    但我们的编码器需要全部层可剪枝（SDCLR核心要求）
# 7. scDeepCluster 原版编码器没有 BN → 加入 batch_norm_multiple：
#    SDCLR 双BN 是核心设计必须有
#
# 保留不动的部分：
# - prune_flag → bn_name 路由逻辑（来自ResNet_s.forward）
# - fc + bn([x, bn_name]) + relu 组合模式（来自proj_head.forward）
# - 最后一层有BN无ReLU（来自proj_head.forward）
# - set_prune_flag 递归调用模式（来自ResNet_s.set_prune_flag）
# - self.apply(_weights_init) 初始化方式（来自ResNet_s.__init__）
# - bias策略：第一层有bias，后续层无bias（来自proj_head.__init__）
#

class ScEncoder(nn.Module):
    """
    scRareCell 编码器。
    架构维度来自 scDeepCluster: input_dim → 256 → 64 → 32
    剪枝接口来自 ConMix: PruneLinear + batch_norm_multiple + set_prune_flag
    """
    def __init__(self, input_dim, encode_layers=[256, 64], z_dim=32,
                 bn_names=["nonprune", "prune"]):
        super(ScEncoder, self).__init__()

        # ---- 来自 ConMix ResNet_s.__init__: self.prune_flag 和 self.bn_names ----
        self.prune_flag = False
        self.bn_names = bn_names

        # ---- Layer 1: input_dim → 256 ----
        # 架构: scDeepCluster buildNetwork 的第一层 nn.Linear(input_dim, 256)
        # 改动: nn.Linear → PruneLinear（支持剪枝）
        # bias: 有 bias，与 ConMix proj_head.fc1 一致
        self.fc1 = PruneLinear(input_dim, encode_layers[0])
        # BN: 来自 ConMix proj_head: batch_norm_multiple(nn.BatchNorm1d, ch, bn_names)
        self.bn1 = batch_norm_multiple(nn.BatchNorm1d, encode_layers[0], bn_names=bn_names)

        # ---- Layer 2: 256 → 64 ----
        # 架构: scDeepCluster buildNetwork 的第二层 nn.Linear(256, 64)
        # 改动: nn.Linear → PruneLinear
        # bias: 无 bias，与 ConMix proj_head.fc2 一致
        self.fc2 = PruneLinear(encode_layers[0], encode_layers[1], bias=False)
        self.bn2 = batch_norm_multiple(nn.BatchNorm1d, encode_layers[1], bn_names=bn_names)

        # ---- Layer 3 (输出层): 64 → 32 ----
        # 架构: scDeepCluster 的 self._enc_mu = nn.Linear(64, 32)
        # 改动: nn.Linear → PruneLinear
        # bias: 无 bias，与 ConMix proj_head.fc3 一致
        # 注意: 最后一层有BN无ReLU，与 proj_head.forward 一致
        self.fc3 = PruneLinear(encode_layers[1], z_dim, bias=False)
        self.bn3 = batch_norm_multiple(nn.BatchNorm1d, z_dim, bn_names=bn_names)

        # ---- 来自 ConMix proj_head.__init__: self.relu = nn.ReLU(inplace=True) ----
        self.relu = nn.ReLU(inplace=True)

        # ---- 来自 ConMix ResNet_s.__init__: self.apply(_weights_init) ----
        self.apply(_weights_init)

    def forward(self, x):
        """
        来自 ConMix ResNet_s.forward: bn_name 路由逻辑
        来自 ConMix proj_head.forward: fc→bn→relu 组合，最后一层无relu
        不在此处做 L2 归一化（ConMix 原版在 train_prune/train_ConMix 中外部执行）

        参数: x — [batch_size, input_dim]
        返回: z — [batch_size, z_dim]
        """
        # ---- 来自 ResNet_s.forward: prune_flag → bn_name ----
        if self.prune_flag:
            bn_name = "prune"
        else:
            bn_name = "nonprune"

        # ---- 以下组合模式来自 proj_head.forward ----
        # Layer 1
        x = self.fc1(x)
        x = self.bn1([x, bn_name])
        x = self.relu(x)

        # Layer 2
        x = self.fc2(x)
        x = self.bn2([x, bn_name])
        x = self.relu(x)

        # Layer 3（最后一层有BN无ReLU，与proj_head一致）
        x = self.fc3(x)
        x = self.bn3([x, bn_name])

        return x

    def set_prune_flag(self, flag):
        """
        来自 ConMix ResNet_s.set_prune_flag:
          原版遍历 conv1 + layer1/2/3 中的所有 prune_conv2d
          我们简化为遍历 fc1/fc2/fc3（平铺结构，无嵌套 stage）
        """
        self.prune_flag = flag
        for module in [self.fc1, self.fc2, self.fc3]:
            module.set_prune_flag(flag)


# =============================================================================
# 工厂函数
# =============================================================================
# 对应 ConMix: prune_resnet18_dual() 或 resnet32_prune_dual_s()

def sc_encoder(input_dim, encode_layers=[256, 64], z_dim=32):
    """创建 ScEncoder 实例。"""
    return ScEncoder(input_dim, encode_layers, z_dim)
