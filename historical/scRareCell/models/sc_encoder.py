"""
The scRareCell encoder.

Implementation sources
  1. PruneLinear        ← ConMix: models/resnet_prune.py → class prune_conv2d
  2. batch_norm_multiple is copied from ConMix models/resnet_prune_multibn.py.
  3. ScEncoder dimensions follow scDeepCluster buildNetwork and _enc_mu.
     Its forward and pruning interfaces follow ConMix ResNet_s.
     The linear, batch normalization, and ReLU order follows ConMix proj_head.

Interface compatibility
  - PruneLinear exposes prune_mask for prune/mask.py.
  - ScEncoder provides set_prune_flag for prune/prune_simCLR.py.
  - ScEncoder.forward returns [batch, z_dim] for ConMix.py.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init


# =============================================================================
# PruneLinear
# =============================================================================
#
# Original ConMix implementation from models/resnet_prune.py, lines 27–41.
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
# Adaptation for dense layers
# 1. nn.Conv2d → nn.Linear
# 2. self._conv_forward(input, weight, bias=None) → F.linear(input, weight, self.bias)
#    _conv_forward is an internal Conv2d method.
#    The original pruning convolutions use bias=False and pass bias=None.
#    This encoder uses bias in some layers, so F.linear receives self.bias.
# 3. The pruning logic is carried over unchanged.
#

class PruneLinear(nn.Linear):
    def __init__(self, *args, **kwargs):
        super(PruneLinear, self).__init__(*args, **kwargs)
        self.register_buffer("prune_mask", torch.ones(list(self.weight.shape)))  # Persist the mask in state_dict.
        self.prune_flag = False  # As in prune_conv2d.

    def forward(self, input):
        if not self.prune_flag:  # As in prune_conv2d.
            weight = self.weight
        else:
            weight = self.weight * self.prune_mask  # As in prune_conv2d.
        return F.linear(input, weight, self.bias)  # Replace the convolution operation.

    def set_prune_flag(self, flag):
        self.prune_flag = flag  # As in prune_conv2d.


# =============================================================================
# batch_norm_multiple, as implemented in ConMix
# =============================================================================
#
# Original ConMix implementation from models/resnet_prune_multibn.py.
# The implementation below is carried over from ConMix.
# ConMix proj_head calls batch_norm_multiple(nn.BatchNorm1d, ...).
# Passing nn.BatchNorm1d uses its existing interface.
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
# _weights_init, as implemented in ConMix
# =============================================================================
#
# Original ConMix initialization from models/resnet_s_cifar_prune_multibn.py, lines 30–32.
# PruneLinear is a subclass of nn.Linear.
# The original initializer therefore handles PruneLinear directly.
#

def _weights_init(m):
    classname = m.__class__.__name__
    if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
        init.kaiming_normal_(m.weight)


# =============================================================================
# ScEncoder
# =============================================================================
#
# Architecture source — scDeepCluster (github.com/ttgump/scDeepCluster_pytorch)
#
# How scDeepCluster constructs its encoder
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
# The default encodeLayer=[256, 64] and z_dim=32 give the following sequence.
#   Linear(input_dim, 256) → ReLU → Linear(256, 64) → ReLU → Linear(64, 32)
#
# Interface source — ConMix ResNet_s (models/resnet_s_cifar_prune_multibn.py)
#
# ResNet_s.__init__
#   self.prune_flag = False                     # Retained.
#   self.bn_names = bn_names                    # Retained.
#   self.conv1 = prune_conv2d(...)               # Replaced with PruneLinear.
#   self.bn1 = batch_norm_multiple(nn.BatchNorm2d, ..., bn_names=bn_names)
#                                               # Replaced with nn.BatchNorm1d.
#   self.apply(_weights_init)                   # Retained.
#
# ResNet_s.forward
#   if self.prune_flag: bn_name = "prune"
#   else:               bn_name = "nonprune"    # This routing is retained.
#   x = self.conv1(x)
#   x = self.bn1([x, bn_name])
#   x = F.relu(x)                               # This layer order is retained.
#
# ResNet_s.set_prune_flag
#   self.prune_flag = flag
#   for module in [self.conv1,]:
#       module.set_prune_flag(flag)
#   for stage in [self.layer1, ...]:             # Replaced by iteration over fc1/fc2/fc3.
#
# Layer structure source — ConMix proj_head (models/resnet_prune_multibn.py)
#
# proj_head.__init__ with twoLayerProj=False
#   self.fc1 = nn.Linear(ch, ch)                        # Uses bias.
#   self.bn1 = batch_norm_multiple(nn.BatchNorm1d, ch, bn_names)
#   self.fc2 = nn.Linear(ch, ch, bias=False)             # No bias.
#   self.bn2 = batch_norm_multiple(nn.BatchNorm1d, ch, bn_names)
#   self.fc3 = nn.Linear(ch, output_ch, bias=False)      # No bias.
#   self.bn3 = batch_norm_multiple(nn.BatchNorm1d, output_ch, bn_names)
#   self.relu = nn.ReLU(inplace=True)
#
# proj_head.forward with twoLayerProj=False
#   x = self.fc1(x) → self.bn1([x, bn_name]) → self.relu(x)
#   x = self.fc2(x) → self.bn2([x, bn_name]) → self.relu(x)
#   x = self.fc3(x) → self.bn3([x, bn_name])             # Batch normalization only.
#   return x
#
# Changes relative to ConMix and scDeepCluster
# 1. PruneLinear replaces convolution for expression vectors.
# 2. Three PruneLinear layers replace the four ResNet stages, with scDeepCluster's [256, 64, 32] dimensions.
# 3. nn.BatchNorm1d replaces nn.BatchNorm2d for dense layer outputs.
# 4. The dataset handles preprocessing in place of ImageNet input normalization.
# 5. Dense outputs are already vectors, so pooling and flattening are omitted.
# 6. PruneLinear replaces the unpruned proj_head linear layers.
#    SDCLR requires pruning support in every encoder layer.
# 7. batch_norm_multiple extends the scDeepCluster encoder with batch normalization.
#    Separate batch normalization tracks are part of SDCLR.
#
# Behavior retained from ConMix
# - Selection of bn_name from prune_flag, as in ResNet_s.forward.
# - The linear, batch normalization, and ReLU sequence from proj_head.forward.
# - Final batch normalization without ReLU, as in proj_head.forward.
# - Propagation of set_prune_flag, as in ResNet_s.set_prune_flag.
# - Initialization through self.apply(_weights_init), as in ResNet_s.__init__.
# - Bias in the first layer only, as in proj_head.__init__.
#

class ScEncoder(nn.Module):
    """
    Encode single-cell expression for scRareCell.
    The default dimensions follow scDeepCluster from input_dim through 256 and 64 to 32.
    PruneLinear, batch_norm_multiple, and set_prune_flag follow ConMix.
    """
    def __init__(self, input_dim, encode_layers=[256, 64], z_dim=32,
                 bn_names=["nonprune", "prune"]):
        super(ScEncoder, self).__init__()

        # Initialize the pruning flag and batch normalization names as in ConMix.
        self.prune_flag = False
        self.bn_names = bn_names

        # ---- Layer 1: input_dim → 256 ----
        # Follow the first linear layer of scDeepCluster buildNetwork.
        # Use PruneLinear to support pruning.
        # Keep the bias used in ConMix proj_head.fc1.
        self.fc1 = PruneLinear(input_dim, encode_layers[0])
        # Follow the batch normalization setup in ConMix proj_head.
        self.bn1 = batch_norm_multiple(nn.BatchNorm1d, encode_layers[0], bn_names=bn_names)

        # ---- Layer 2: 256 → 64 ----
        # Follow the second linear layer of scDeepCluster buildNetwork.
        # Use PruneLinear to support pruning.
        # Omit bias as in ConMix proj_head.fc2.
        self.fc2 = PruneLinear(encode_layers[0], encode_layers[1], bias=False)
        self.bn2 = batch_norm_multiple(nn.BatchNorm1d, encode_layers[1], bn_names=bn_names)

        # Layer 3 projects the 64-dimensional layer to the 32-dimensional output.
        # Follow the scDeepCluster _enc_mu projection.
        # Use PruneLinear to support pruning.
        # Omit bias as in ConMix proj_head.fc3.
        # Apply batch normalization without ReLU as in ConMix proj_head.forward.
        self.fc3 = PruneLinear(encode_layers[1], z_dim, bias=False)
        self.bn3 = batch_norm_multiple(nn.BatchNorm1d, z_dim, bn_names=bn_names)

        # Use the in-place ReLU from ConMix proj_head.__init__.
        self.relu = nn.ReLU(inplace=True)

        # Initialize weights as in ConMix ResNet_s.__init__.
        self.apply(_weights_init)

    def forward(self, x):
        """
        Select batch normalization as in ConMix ResNet_s.forward.
        Follow the ConMix projection head's layer order, with no final ReLU.
        The original train_prune and train_ConMix callers perform L2 normalization.

        Input x has shape [batch_size, input_dim].
        Output z has shape [batch_size, z_dim].
        """
        # Select the batch normalization track from prune_flag.
        if self.prune_flag:
            bn_name = "prune"
        else:
            bn_name = "nonprune"

        # The layer order follows ConMix proj_head.forward.
        # Layer 1
        x = self.fc1(x)
        x = self.bn1([x, bn_name])
        x = self.relu(x)

        # Layer 2
        x = self.fc2(x)
        x = self.bn2([x, bn_name])
        x = self.relu(x)

        # Layer 3 uses batch normalization without ReLU.
        x = self.fc3(x)
        x = self.bn3([x, bn_name])

        return x

    def set_prune_flag(self, flag):
        """
        Propagate the pruning flag as in ConMix ResNet_s.set_prune_flag.
        ConMix traverses prunable convolutions in conv1 and ResNet stages.
        The dense encoder traverses fc1/fc2/fc3 directly.
        """
        self.prune_flag = flag
        for module in [self.fc1, self.fc2, self.fc3]:
            module.set_prune_flag(flag)


# =============================================================================
# Factory function
# =============================================================================
# Corresponds to prune_resnet18_dual() or resnet32_prune_dual_s() in ConMix.

def sc_encoder(input_dim, encode_layers=[256, 64], z_dim=32):
    """Create a ScEncoder instance."""
    return ScEncoder(input_dim, encode_layers, z_dim)
