import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


from modeling_mamba import MambaBlock, MambaRMSNorm
from sbattention import MultiheadAttentionNewC
from configuration_mamba import MambaConfig

def format_c_array(arr, indent=1):
    # Recursively format nested arrays
    indent_str = '  ' * indent
    indent_str_1 = '  ' * (indent-1)
    if arr.ndim == 1:
        return '{ ' + ', '.join(map(str, arr)) + ' }'
    else:
        return '{\n' + ',\n'.join(
            indent_str + format_c_array(sub_arr, indent + 1) for sub_arr in arr) + '\n' + indent_str_1 + '}'


def get_sparsity_from_tensor(input_tensor):
    with torch.no_grad():
        num_nonzero = torch.count_nonzero(input_tensor)
        percent_zero = 100.0 * (1.0 - (num_nonzero / input_tensor.numel()))
    return percent_zero.item()



def main_gen_sparse():
    encoderblock = TransformerMambaAttMambaEncoderLayer()
    input = torch.randn(10, 512)
    input = F.relu(input)
    percentiles_tensor = torch.tensor(0.60, dtype=torch.float32)
    value = torch.quantile(input, percentiles_tensor, dim=1).unsqueeze(1)
    input = input*(input-value).gt(0).type_as(input)
    print("input sparsity",get_sparsity_from_tensor(input))
    output = encoderblock(input,torch.tensor(0.0),torch.tensor(0.0),torch.tensor(0.0),torch.tensor(0.00),torch.tensor(0.00),torch.tensor(0.00),torch.tensor(0.0),torch.tensor(0.00),torch.tensor(0.00),torch.tensor(0.00),torch.tensor(0.00),torch.tensor(0.00),torch.tensor(0.00),torch.tensor(0.00),True)

    torch.save(input, 'input.pt')
    torch.save(encoderblock, 'model.ckpt')
    torch.save(output, 'output.pt')
    print(output.shape)

def main_test():
    encoderblock = torch.load('model.ckpt', weights_only=False)
    encoderblock.eval()
    input = torch.load('input.pt')  #B,T,D
    print("input sparsity",get_sparsity_from_tensor(input))
    output = encoderblock(input,torch.tensor(1.21619),torch.tensor(0.04091),torch.tensor(0.068),torch.tensor(0.41448),torch.tensor(0.89591),torch.tensor(0.86703),  torch.tensor(0.30048),torch.tensor(0.07527),torch.tensor(0.16097),torch.tensor(0.26204),torch.tensor(0.10686), torch.tensor(0.30782),torch.tensor(0.05318), torch.tensor(0.14144),False)
    print("Output",output)
    output1 = torch.load('output.pt')

    #print(output[:,0])#,output1[0])
    print(torch.allclose(output,output1,atol=0.2))

def main_write_file():
    #torch.set_printoptions(precision=10)
    #torch.set_printoptions(threshold=100000000_000,precision=4,sci_mode=False)
    output_file = "model_param.txt"
    encoderblock = torch.load('model.ckpt', weights_only=False)
    encoderblock.eval()
    input = torch.load('input.pt') #B,T,D
    output = encoderblock(input,torch.tensor(1.21619),torch.tensor(0.04091),torch.tensor(0.068),torch.tensor(0.41448),torch.tensor(0.89591),torch.tensor(0.86703),  torch.tensor(0.30048),torch.tensor(0.07527),torch.tensor(0.16097),torch.tensor(0.26204),torch.tensor(0.10686), torch.tensor(0.30782),torch.tensor(0.05318), torch.tensor(0.14144),False)
    output1 = torch.load('output.pt')

    with open(output_file, 'w') as f:
        for name,param in encoderblock.named_parameters():
            if "A_log" in name:
                newA = -torch.exp(param.float())
                shape = list(param.shape)
                shape = str(shape).replace(', ','][')
                name = name.replace('.','_')
                data = np.around(newA.data.cpu().detach().numpy(), decimals=5)
                f.write(f"float {name}{shape}={format_c_array(data)};\n\n")
            else:
                shape = list(param.shape)
                shape = str(shape).replace(', ','][')
                name = name.replace('.','_')
                data = np.around(param.data.cpu().detach().numpy(), decimals=5)
                f.write(f"float {name}{shape}={format_c_array(data)};\n\n")
        shape = list(input.shape)
        shape = str(shape).replace(', ','][')
        data = np.around(input.data.cpu().detach().numpy(), decimals=5)
        f.write(f"float input{shape}={format_c_array(data)};\n\n")
        shape = list(output.shape)
        shape = str(shape).replace(', ','][')
        data = np.around(output.data.cpu().detach().numpy(), decimals=5)
        f.write(f"float output{shape}={format_c_array(data)};\n\n")

def main_write_file_events_based_nw():
    #torch.set_printoptions(precision=10)
    #torch.set_printoptions(threshold=100000000_000,precision=4,sci_mode=False)
    output_file = "weights_events.h"
    encoderblock = torch.load('model.ckpt', weights_only=False)
    encoderblock.eval()
    input = torch.load('input.pt') #B,T,D
    output = encoderblock(input,torch.tensor(1.25451),torch.tensor(0.04334),torch.tensor(0.07079),torch.tensor(0.36484),torch.tensor(0.91576),torch.tensor(0.91107),  torch.tensor(0.30035),torch.tensor(0.13441),torch.tensor(0.14605),torch.tensor(0.28455),False)
    output1 = torch.load('output.pt')

    with open(output_file, 'w') as f:
        for name,param in encoderblock.named_parameters():
            if "A_log" in name:
                newA = -torch.exp(param.float())
                shape = list(param.shape)
                shape = str(shape).replace(', ','][')
                name = name.replace('.','_')
                data = np.around(newA.data.cpu().detach().numpy(), decimals=5)
                f.write(f"float {name}{shape}={format_c_array(data)};\n\n")
            elif "conv1d.weight" in name:
                shape = list(param.shape)
                shape = str(shape).replace(', ','][')
                name = name.replace('.','_')
                data = np.around(np.flip(param.data.cpu().detach().numpy(),2), decimals=5)
                f.write(f"float {name}{shape}={format_c_array(data)};\n\n")
            else:
                shape = list(param.shape)
                shape = str(shape).replace(', ','][')
                name = name.replace('.','_')
                data = np.around(param.data.cpu().detach().numpy(), decimals=5)
                f.write(f"float {name}{shape}={format_c_array(data)};\n\n")
        shape = list(input.shape)
        shape = str(shape).replace(', ','][')
        data = np.around(input.data.cpu().detach().numpy(), decimals=5)
        f.write(f"float input{shape}={format_c_array(data)};\n\n")
        shape = list(output.shape)
        shape = str(shape).replace(', ','][')
        data = np.around(output.data.cpu().detach().numpy(), decimals=5)
        f.write(f"float output{shape}={format_c_array(data)};\n\n")

if __name__ == "__main__":
    torch.set_printoptions(threshold=100000000_000,precision=4,sci_mode=False)
    main_test()
