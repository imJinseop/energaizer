import os
import sys
import argparse

import pandas as pd
import numpy as np

import yaml

def main():
    parser = argparse.ArgumentParser()

    # NVML
    parser.add_argument('--profile_nvml', default=False, action='store_true')
    parser.add_argument('--nvml_save_path', type=str)

    # Workload CSV / Bash path
    parser.add_argument('--workload_csv_path', type=str, required=True)
    parser.add_argument('--bash_save_path', type=str, required=True)

    # NCU 
    parser.add_argument('--profile_ncu', default=False, action='store_true')
    parser.add_argument('--ncu_save_path', type=str)
    parser.add_argument('--ncu_bin_path', default='/usr/local/cuda/bin/ncu', type=str)
    parser.add_argument('--ncu_metrics', default=None)

    parser.add_argument('--python_bin_path', default='python3', type=str)

    # GPU Setting
    parser.add_argument('--cuda_device', required=True, type=int, help='Single GPU only')
    parser.add_argument('--lock_gpu_clock', default=False, action='store_true')
    parser.add_argument('--gpu_clock_freq', default=1410, type=int, help='gpu clock frequency to be locked in MHz')
    parser.add_argument('--set_power_limit', default=False, action='store_true')
    parser.add_argument('--gpu_power_limit', default=250, type=int)
    parser.add_argument('--sudo_password', type=str)

    args = parser.parse_args()
    if args.cuda_device < 0:
        parser.error("--cuda_device must be a non-negative GPU index")

    workload = pd.read_csv(args.workload_csv_path)

    if os.path.exists(args.bash_save_path):
        os.remove(args.bash_save_path)

    if args.ncu_metrics is not None:
        with open(args.ncu_metrics) as f:
            metrics = yaml.safe_load(f)

    with open(args.bash_save_path, 'w') as f:
        device = args.cuda_device

        # Check if nvml folder exists
        if args.profile_nvml and (not os.path.exists(args.nvml_save_path)):
            # os.mkdir(args.nvml_save_path)
            # print('mkdir {}'.format(args.nvml_save_path))
            f.write('''\
mkdir {}\n
'''.format(args.nvml_save_path))

        # Check if ncu folder exists
        if args.profile_ncu and (not os.path.exists(args.ncu_save_path)):
            # os.mkdir(args.ncu_save_path)
            # print('mkdir {}'.format(args.ncu_save_path))
            f.write('''\
mkdir {}\n
'''.format(args.ncu_save_path))

        # Lock clock / power limit if the option is given
        if args.lock_gpu_clock:
            f.write('''\
nvidia-smi -i {} -lgc {},{}\n
'''.format(device, args.gpu_clock_freq, args.gpu_clock_freq))

        if args.set_power_limit:
            f.write('''\
nvidia-smi -i {} -pl {}\n
'''.format(device, args.gpu_power_limit))

        # Iterate through workloads
        for _, config in workload.iterrows():

            # Compose python instruction
            cmd = '{} pytorch_nn_benchmark.py'.format(args.python_bin_path)
            # cmd += ' --iterations {}'.format(args.iterations)
            cmd += ' --cuda_device {}'.format(device)
            cmd += ' --precision {}'.format(config['precision'])

            # Workload dimension 
            # Conv2d (N, M, C, H, W, R, S, Stride, Padding)
            # Pointwise, Nonlinear: just pass
            cmd += ' --workload_type {}'.format(config['workload_type'])
            cmd += ' --workload_function {}'.format(config['workload_function'])

            dims = eval(config['dims']) if type(config['dims'])==str else config['dims']

            if config['workload_type'] == 'conv':
                cmd += ' --workload_dim {} {} {} {}'.format(dims[0], dims[2], dims[3], dims[4])
                cmd += ' --conv_output_channel_dim {}'.format(dims[1])
                cmd += ' --conv_kernel_size {}'.format(dims[5])
                cmd += ' --conv_stride {}'.format(dims[7])
                cmd += ' --conv_padding {}'.format(dims[8])

                if config['workload_function'] != 'conv2d':
                    raise NotImplementedError()

            else:
                cmd += ' --workload_dim'
                if type(dims) == int:
                    cmd += ' {}'.format(dims)
                else:
                    for i in dims:
                        cmd += ' {}'.format(i)

            # log_save_prefix = 'sdpa_{}_{}_{}_{}_{}_{}'.format(args.precision, args.sdpa_backend, args.sdpa_batch_size, args.sdpa_num_heads, args.sdpa_sequence_len, args.sdpa_embed_dimension)
            log_save_prefix = 'nn_{}_{}_{}'.format(config['workload_type'], config['workload_function'], config['precision'])
            if config['workload_type'] == 'conv':
                log_save_prefix += '_b{}_m{}_c{}_hw{}_rs{}_stride{}_padding{}'.format(dims[0], dims[1], dims[2], dims[3], dims[5], dims[7], dims[8])
            elif config['workload_type'] == 'nonlinear':
                if config['workload_function'].lower() == 'softmax':
                    b = int(np.prod(dims[:-1]))
                    d = dims[-1]
                else:
                    b = dims[0]
                    d = int(np.prod(dims[1:]))
                log_save_prefix += '_b{}_d{}'.format(b, d)
            else:
                d = int(np.prod(dims)) if type(dims) != int else dims
                log_save_prefix += '_d{}'.format(d)
                
            commands = []
            # If NVML, run the code with nvml
            if args.profile_nvml:
                nvml_cmd = cmd + ' --nvml_save_to {}'.format(os.path.join(args.nvml_save_path, log_save_prefix)) + ' --nvml_poll_clock' + ' --iterations -1'
                # print(nvml_cmd)
                # os.system(nvml_cmd)
                commands.append(nvml_cmd)

            # If NCU, run the code with ncu
            if args.profile_ncu:
                ncu_log = os.path.join(args.ncu_save_path, 'ncu_' + log_save_prefix + '.csv')
                ncu_cmd = '{} --log-file {} --csv'.format(args.ncu_bin_path, ncu_log)
                ncu_cmd += ' ' + cmd + ' --iterations 1'
                # print(ncu_cmd)
                # os.system(ncu_cmd)
                commands.append(ncu_cmd)

                # If NCU + metrics, run the code
                if args.ncu_metrics is not None:
                    metrics_list = ''
                    for idx, entry in enumerate(metrics['metrics']):
                        metrics_list += entry
                        if idx < len(metrics['metrics']) - 1:
                            metrics_list += ','
                    ncu_metrics_log = os.path.join(args.ncu_save_path, 'metrics_' + log_save_prefix + '.csv')
                    metrics_cmd = '/usr/local/cuda/bin/ncu --log-file {} --csv --metrics {}'.format(ncu_metrics_log, metrics_list)
                    metrics_cmd += ' ' + cmd + ' --iterations 1'
                    # print(metrics_cmd)
                    # os.system(metrics_cmd)
                    commands.append(metrics_cmd)

            if args.profile_nvml:
                prefix = os.path.join(args.nvml_save_path, log_save_prefix)
                f.write(f'python3 ../../collection_time.py "{prefix}" ' + ' --then '.join(commands) + '\n')
            else:
                f.writelines(command + '\n' for command in commands)

        # Exit
        if args.lock_gpu_clock:
            f.write('''\
nvidia-smi -i {} -rgc\n
'''.format(device))

        if args.set_power_limit:
            f.write('''\
nvidia-smi -i {} -pl 250\n
'''.format(device))

if __name__ == '__main__':
    main()
