import argparse
import os
import torch
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast ##################
from utils.print_args import print_args
import random
import numpy as np
import re


import os
os.environ["TOKENIZERS_PARALLELISM"] = "true"
if __name__ == '__main__':
    
    parser = argparse.ArgumentParser(description='TimesNet')

    # basic config
    parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                        help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='Autoformer',
                        help='model name, options: [Autoformer, Transformer, TimesNet]')
    parser.add_argument('--nce_weight', type=float, default=0.1)
    parser.add_argument('--kl_weight', type=float, default=1.0)
    parser.add_argument('--nce_tau', type=float, default=0.07)
    parser.add_argument('--save_align_fig', action='store_true', help='save_align_fig')
    parser.add_argument('--save_align_every', type=int, default=0)

    # data loader
    parser.add_argument('--data', type=str, required=True, default='ETTm1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/ETT/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)
    parser.add_argument('--text_emb', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--patch_len', type=int, default=4, help='patch length for TimeXer')
    # TimeMixer 전용
    parser.add_argument('--use_future_temporal_feature', type=int, default=0, help='whether to use future_temporal_feature; True 1 False 0')

    # inputation task
    parser.add_argument('--mask_rate', type=float, default=0.25, help='mask ratio')

    # anomaly detection task
    parser.add_argument('--anomaly_ratio', type=float, default=0.25, help='prior anomaly ratio (%)')

    # model define
    parser.add_argument('--expand', type=int, default=2, help='expansion factor for Mamba')
    parser.add_argument('--d_conv', type=int, default=4, help='conv kernel size for Mamba')
    parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
    parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='0: channel dependence 1: channel independence for FreTS model')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='method of series decompsition, only support moving_avg or dft_decomp')
    parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize; True 1 False 0')
    parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
    parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
    parser.add_argument('--down_sampling_method', type=str, default=None,
                        help='down sampling method, only support avg, max, conv')
    parser.add_argument('--seg_len', type=int, default=48,
                        help='the length of segmen-wise iteration of SegRNN')

    # optimization
    parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=5, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # de-stationary projector params
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

    #  new pars
    parser.add_argument('--llm_model', type=str, default='BERT', help='LLM model') # LLAMA2, LLAMA3, GPT2, BERT, GPT2M, GPT2L, GPT2XL, Doc2Vec, ClosedLLM
    parser.add_argument('--llm_dim', type=int, default='768', help='LLM model dimension')# LLama7b:4096; GPT2-small:768; BERT-base:768
    parser.add_argument('--llm_layers', type=int, default=6)
    parser.add_argument('--text_path', type=str, default="None")
    parser.add_argument('--type_tag', type=str, default="#F#")
    parser.add_argument('--text_len', type=int, default=3)
    parser.add_argument('--learning_rate2', type=float, default=1e-2, help='mlp learning rate')
    parser.add_argument('--learning_rate3', type=float, default=1e-3, help='proj learning rate')
    parser.add_argument('--prompt_weight', type=float, default=0.01, help='prompt weight')#please tune this hyperparameter for combining
    parser.add_argument('--prior_weight', type=float, default=0.01, help='prompt weight')#please tune this hyperparameter for combining
    parser.add_argument('--pool_type', type=str, default='avg', help='pooling type') #avg min max attention
    parser.add_argument('--date_name', type=str, default='end_date', help='matching date name in csv') #mlp linear
    parser.add_argument('--addHisRate', type=float, default=0.5, help='add historical rate')
    parser.add_argument('--init_method', type=str, default='normal', help='init method of combined weight')
    parser.add_argument('--learning_rate_weight', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--seed', type=int, default=2024, help='random seed')
    parser.add_argument('--save_name', type=str, default='result_longterm_forecast', help='save name')
    parser.add_argument('--use_fullmodel', type=int, default=0, help='use full model or just encoder')
    parser.add_argument('--use_closedllm', type=int, default=0, help='use closedllm or not')    
    parser.add_argument('--huggingface_token', type=str, help='your token of huggingface;need for llama3')
    parser.add_argument('--note', type=str, help='put notes')
    parser.add_argument('--pti_mode', type=str, default='both', choices=['both', 'ca1', 'ca2'],
                    help='PTI ablation: both=use ca1+ca2, ca1=use only ca1, ca2=use only ca2')
    parser.add_argument('--fusion_mode',type=str, default='add_pred', choices=['add_pred', 'decoder_only', 'decoder_add', 'output_ts', 'fus_pred'])
    parser.add_argument('--decoder_mode',type=str, default='fused_enc', choices=['fused_enc', 'delta'])
    parser.add_argument('--mi_weight', type=float, default=0.2)
    parser.add_argument('--loss_log_interval', type=int, default=10,
                        help='print loss every N iterations')
    parser.add_argument('--loss_plot_every_epoch', type=int, default=10,
                        help='save loss plots every N epochs')
    parser.add_argument('--loss_out_root', type=str, default='./test_results_IJCAI',
                        help='root dir for saving loss logs/plots')

    # gate analysis dump
    parser.add_argument('--dump_text_usefulness', action='store_true',
                        help='dump per-sample gate/cos_ts_txt/attn-entropy/error csv after test() for gate analysis')
    parser.add_argument('--dump_text_usefulness_split', type=str, default='test', choices=['train', 'val', 'test'],
                        help='which split to run the gate-analysis dump on')
    parser.add_argument('--dump_text_usefulness_max_batches', type=int, default=None,
                        help='limit number of batches for the dump (debug); None = all batches')

    # text corruption stress test (for gate analysis: does gate suppress uncertain/misleading text?)
    parser.add_argument('--corrupt_text_mode', type=str, default='none', choices=['none', 'shuffle', 'noise'],
                        help='none=no corruption, shuffle=swap text embeddings with another sample in the batch, '
                             'noise=add gaussian noise to text embeddings, for a fraction of samples during the dump')
    parser.add_argument('--corrupt_text_frac', type=float, default=0.3,
                        help='fraction of samples in each dump batch to corrupt when corrupt_text_mode != none')
    parser.add_argument('--corrupt_noise_std', type=float, default=1.0,
                        help='std of gaussian noise added to text embeddings when corrupt_text_mode=noise')

    # gate auxiliary supervision (training-time): teach the gate to actually distrust
    # uncertain/mismatched text, instead of hoping it emerges from the forecasting loss alone
    parser.add_argument('--gate_aux_weight', type=float, default=0.0,
                        help='weight of gate auxiliary margin-ranking loss (0 = disabled, same as before)')
    parser.add_argument('--gate_aux_margin', type=float, default=0.05,
                        help='margin: corrupted-sample gate should be at least this much below the '
                             'clean-sample gate mean within the same batch')
    parser.add_argument('--train_corrupt_mode', type=str, default='none', choices=['none', 'shuffle', 'noise'],
                        help='text corruption augmentation applied during TRAINING (needed for gate_aux_weight>0)')
    parser.add_argument('--train_corrupt_frac', type=float, default=0.3,
                        help='fraction of samples in each training batch to corrupt')
    parser.add_argument('--train_corrupt_noise_std', type=float, default=1.0,
                        help='std of gaussian noise for train_corrupt_mode=noise')
    parser.add_argument('--gate_amplitude', type=float, default=0.8,
                        help='gate multiplier = 1 + amplitude*(2*gate-1), range [1-amplitude, 1+amplitude]. '
                             'amplitude=1.0 allows full suppression (multiplier can reach 0); '
                             'amplitude=0.8 (default) keeps a floor of 0.2 so text is never fully zeroed out.')
    parser.add_argument('--exclude_corrupted_from_main_loss', action='store_true', default=True,
                        help='exclude corrupted training samples from the main forecasting MSE loss '
                             '(they still supervise gate_aux_loss); prevents corrupted inputs from '
                             'polluting the shared encoder/mlp gradients')

    # LATS
    parser.add_argument('--text_dim', type=int, default=12, help='text embedding dimension after low rank projection')
    args = parser.parse_args()

    # TimeMixer
    if args.model == 'TimeMixer':
        if args.down_sampling_method is None:
            args.down_sampling_method = 'avg'
        if args.down_sampling_layers == 0:
            args.down_sampling_layers = 3
        if args.down_sampling_window == 1:
            args.down_sampling_window = 2


    domain= re.search(r'/([^/]+)$', args.root_path).group(1)
    print("now running on domain {} model {} ".format(domain,args.model))
    if args.model=="LightTS":   
        if args.pred_len<args.seq_len:
            args.seq_len=args.pred_len
    if args.llm_model=="BERT":
        args.llm_dim=768
    elif args.llm_model=="GPT2":
        args.llm_dim=768
    elif args.llm_model=="LLAMA2":
        args.llm_dim=4096
    elif args.llm_model=="LLAMA3":
        args.llm_dim=4096
    elif args.llm_model=="GPT2M":
        args.llm_dim=1024
    elif args.llm_model=="GPT2L":
        args.llm_dim=1280
    elif args.llm_model=="GPT2XL":
        args.llm_dim=1600
    elif args.llm_model=="Doc2Vec":
        args.llm_dim=64
    elif args.llm_model=="ClosedLLM":
        args.llm_model="BERT" #just for encoding
        args.llm_dim=768
        args.use_closedllm=1


    args.features = 'S'
    # if args.prompt_weight == 0:
    #     args.enc_in = 1
    #     args.dec_in = 1
    # else:
    #     args.enc_in = 1 + args.text_emb
    #     args.dec_in = 1 + args.text_emb
    args.enc_in = 1
    args.dec_in = 1
    args.c_out = 1
    print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!overwrite features to 'S' for univariate time series data and dim=1")
    fix_seed = args.seed
    # args.prompt_weight=args.prior_weight
    print("Now using seed {}".format(fix_seed))
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)
    args.use_gpu = True if torch.cuda.is_available() else False

    print(torch.cuda.is_available())

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print_args(args)

    if args.task_name == 'long_term_forecast':
        Exp = Exp_Long_Term_Forecast
    else:
        raise ValueError('Task name not supported')

    if args.is_training:
        for ii in range(args.itr):
            # setting record of experiments
            exp = Exp(args)  # set experiments
            setting = 'Gatev2_{}_{}_{}_pl{}_dm{}_pw{}_nw{}_mi{}_{}_{}'.format(
                #args.task_name,
                args.model_id,
                args.model,
                args.data_path[:-4],
                #args.features,
                #args.seq_len,
                #args.label_len,
                args.pred_len,
                args.d_model,
                #args.n_heads,
                #args.e_layers,
                #args.d_layers,
                #args.d_ff,
                #args.expand,
               # args.d_conv,
                #args.factor,
                #args.embed,
                #args.distil,
                args.prior_weight,
                args.nce_weight,
                args.mi_weight, 
                args.des, ii)

            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            now_mse=exp.test(setting, test=1)
            torch.cuda.empty_cache()
    else:
        ii = 0
        setting = 'Gatev2_{}_{}_{}_pl{}_dm{}_pw{}_nw{}_mi{}_{}_{}'.format(
            #args.task_name,
            args.model_id,
            args.model,
            args.data_path[:-4],
            #args.features,
            #args.seq_len,
            #args.label_len,
            args.pred_len,
            args.d_model,
            # args.n_heads,
            # args.e_layers,
            # args.d_layers,
            #args.d_ff,
            # args.expand,
            # args.d_conv,
            # args.factor,
            # args.embed,
            #args.distil,
            args.prior_weight,
            args.nce_weight,
            args.mi_weight, 
            args.des, ii)

        exp = Exp(args)  # set experiments
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        now_mse=exp.test(setting, test=1)

        torch.cuda.empty_cache()
    