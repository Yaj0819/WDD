from .vmamba import VSSM
import torch
from torch import nn


class VMUNet(nn.Module):
    def __init__(self,
                 input_channels=3,
                 num_classes=1,
                 depths=[2, 2, 9, 2],
                 depths_decoder=[2, 9, 9, 2],
                 drop_path_rate=0.8,
                 load_ckpt_path=None,
                 use_new_decoder=True,
                 decoder_config=True,
                 use_dual_branch=True,
                 dual_branch_strategy='deep_only',
                 **kwargs
                 ):
        super().__init__()

        self.load_ckpt_path = load_ckpt_path
        self.num_classes = num_classes
        self.use_new_decoder = use_new_decoder

        self.vmunet = VSSM(in_chans=input_channels,
                           num_classes=num_classes,
                           depths=depths,
                           depths_decoder=depths_decoder,
                           drop_path_rate=drop_path_rate,
                           use_new_decoder=use_new_decoder,
                           decoder_config=decoder_config or {},
                           use_freq_fusion_in_encoder=False,
                           freq_fusion_strategy='deep_only',
                           freq_fusion_high_freq=True,
                           **kwargs
                           )



    def forward(self, x):
        if x.size()[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        # 获取模型输出
        output = self.vmunet(x)

        # 处理不同格式的输出
        if isinstance(output, tuple):  # 1. 修复：添加冒号，删除多余空格
            # 新解码器：output是 (main_output, deep_supervision_outputs)
            logits = output[0]  # 2. 修复：使用output[0]，不是outputs
            self.deep_supervision_outputs = output[1]  # 保存深度监督输出
        else:
            # 旧解码器：output直接就是logits
            logits = output
            self.deep_supervision_outputs = None
        if logits.dim() == 4 and logits.shape[-1]<=logits.shape[1]:
            if logits.shape[-1]==self.num_classes:
                logits = logits.permute(0,3,1,2)

        # 根据类别数处理输出
        if self.num_classes == 1:
            return torch.sigmoid(logits)
        else:
            return logits

    def load_from(self):
        if self.load_ckpt_path is not None:
            model_dict = self.vmunet.state_dict()
            modelCheckpoint = torch.load(self.load_ckpt_path)
            pretrained_dict = modelCheckpoint['model']

            # 根据解码器类型加载权重
            if self.use_new_decoder:
                print("New decoder mode: loading encoder weights only")
                # 只加载编码器权重
                new_dict = {}
                for k, v in pretrained_dict.items():
                    if not k.startswith('layers_up') and not k.startswith('final_'):
                        if k in model_dict and v.shape == model_dict[k].shape:
                            new_dict[k] = v
            else:
                print("Old decoder mode: loading all weights")
                # 加载所有匹配的权重
                new_dict = {k: v for k, v in pretrained_dict.items()
                            if k in model_dict and v.shape == model_dict[k].shape}

            # 更新模型权重
            update_count = len(new_dict)
            model_dict.update(new_dict)

            print(f'Total model_dict: {len(model_dict)}, '
                  f'Total pretrained_dict: {len(pretrained_dict)}, '
                  f'update: {update_count}')

            # 加载权重
            self.vmunet.load_state_dict(model_dict, strict=False)

            # 打印未加载的key
            not_loaded_keys = [k for k in pretrained_dict.keys()
                               if k not in new_dict.keys()]
            if not_loaded_keys:
                print(f'Not loaded keys ({len(not_loaded_keys)}): {not_loaded_keys[:10]}...'
                      if len(not_loaded_keys) > 10 else f'Not loaded keys: {not_loaded_keys}')

            print("Weights loaded finished!")