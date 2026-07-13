import os
import os.path as osp
import glob
import logging
import numpy as np
import cv2
import torch
from PIL import Image

import utils.util as util
import data.util as data_util
from models import create_model

import os.path as osp
import logging
import time
import argparse
from collections import OrderedDict

import options.options as option
import utils.util as util
from data.util import bgr2ycbcr
from data import create_dataset, create_dataloader
from models import create_model
from utils.metrics import LPIPSMetric, calculate_model_complexity, write_metric_csv

import time

#### options
parser = argparse.ArgumentParser()
parser.add_argument('-opt', type=str, required=True, help='Path to options YMAL file.')
parser.add_argument('--checkpoint', type=str, required=True,
                    help='Generator checkpoint path used for evaluation.')
args = parser.parse_args()
opt = option.parse(args.opt, is_train=False)
opt['path']['pretrain_model_G'] = osp.expanduser(args.checkpoint)
opt = option.dict_to_nonedict(opt)


def main():
    save_imgs = True
    model = create_model(opt)
    result_name = opt['test_result_name'] or opt['name']
    save_folder = osp.join(opt['path']['root'], 'test_result', result_name)
    GT_folder = osp.join(save_folder, 'images/GT')
    output_folder = osp.join(save_folder, 'images/output')
    input_folder = osp.join(save_folder, 'images/input')
    util.mkdirs(save_folder)
    util.mkdirs(GT_folder)
    util.mkdirs(output_folder)
    util.mkdirs(input_folder)

    print('mkdir finish')

    util.setup_logger('base', save_folder, 'test', level=logging.INFO, screen=True, tofile=True)
    logger = logging.getLogger('base')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lpips_metric = LPIPSMetric(device)


    for phase, dataset_opt in opt['datasets'].items():
        val_set = create_dataset(dataset_opt)
        val_loader = create_dataloader(val_set, dataset_opt, opt, None)
        complexity_input_size = opt['complexity_input_size'] or dataset_opt['train_size']
        params_m, tflops_g, complexity_note = calculate_model_complexity(
            model.netG, complexity_input_size)

        pbar = util.ProgressBar(len(val_loader))
        psnr_rlt = {}  # with border and center frames
        psnr_rlt_avg = {}
        psnr_total_avg = 0.

        ssim_rlt = {}  # with border and center frames
        ssim_rlt_avg = {}
        ssim_total_avg = 0.
        lpips_scores = []

        for val_data in val_loader:
            folder = val_data['folder'][0]
            idx_d = val_data['idx']
            if psnr_rlt.get(folder, None) is None:
                psnr_rlt[folder] = []

            if ssim_rlt.get(folder, None) is None:
                ssim_rlt[folder] = []
            model.feed_data(val_data)

            model.test()
            visuals = model.get_current_visuals()
            rlt_img = util.tensor2img(visuals['rlt'])  # uint8
            gt_img = util.tensor2img(visuals['GT'])  # uint8

            input_img = util.tensor2img(visuals['LQ'])
            if save_imgs:
                # Keep the original filename so low, output, and GT images are easy to compare.
                tag = osp.splitext(folder)[0]
                cv2.imwrite(osp.join(output_folder, '{}.png'.format(tag)), rlt_img)
                cv2.imwrite(osp.join(GT_folder, '{}.png'.format(tag)), gt_img)
                cv2.imwrite(osp.join(input_folder, '{}.png'.format(tag)), input_img)

            # calculate PSNR
            psnr = util.calculate_psnr(rlt_img, gt_img)
            psnr_rlt[folder].append(psnr)

            ssim = util.calculate_ssim(rlt_img, gt_img)
            ssim_rlt[folder].append(ssim)
            lpips_scores.append(lpips_metric(visuals['rlt'], visuals['GT']))

            pbar.update('Test {} - {}'.format(folder, idx_d))
        for k, v in psnr_rlt.items():
            psnr_rlt_avg[k] = sum(v) / len(v)
            psnr_total_avg += psnr_rlt_avg[k]

        for k, v in ssim_rlt.items():
            ssim_rlt_avg[k] = sum(v) / len(v)
            ssim_total_avg += ssim_rlt_avg[k]

        psnr_total_avg /= len(psnr_rlt)
        ssim_total_avg /= len(ssim_rlt)
        log_s = '# Validation # PSNR: {:.4e}:'.format(psnr_total_avg)
        for k, v in psnr_rlt_avg.items():
            log_s += ' {}: {:.4e}'.format(k, v)
        logger.info(log_s)

        log_s = '# Validation # SSIM: {:.4e}:'.format(ssim_total_avg)
        for k, v in ssim_rlt_avg.items():
            log_s += ' {}: {:.4e}'.format(k, v)
        logger.info(log_s)

        psnr_all = 0
        psnr_count = 0
        for k, v in psnr_rlt.items():
            psnr_all += sum(v)
            psnr_count += len(v)
        psnr_all = psnr_all * 1.0 / psnr_count
        print(psnr_all)

        ssim_all = 0
        ssim_count = 0
        for k, v in ssim_rlt.items():
            ssim_all += sum(v)
            ssim_count += len(v)
        ssim_all = ssim_all * 1.0 / ssim_count
        print(ssim_all)

        lpips_all = sum(lpips_scores) / len(lpips_scores)
        metric_path = osp.join(save_folder, 'metric.csv')
        write_metric_csv(metric_path, {
            'dataset': result_name,
            'train_split': opt['train_split'] or '',
            'test_split': opt['test_split'] or '',
            'psnr': '{:.6f}'.format(psnr_all),
            'ssim': '{:.6f}'.format(ssim_all),
            'lpips': '{:.6f}'.format(lpips_all),
            'params_m': '{:.6f}'.format(params_m),
            'tflops_g': '{:.6f}'.format(tflops_g),
            'input_size': '1x3x{}x{}'.format(*complexity_input_size),
            'checkpoint': opt['path']['pretrain_model_G'] or '',
            'enhanced_images': output_folder,
            'metric_source': 'project_eval',
            'complexity_tool': 'thop',
            'complexity_note': complexity_note
        })
        logger.info('# Evaluation # PSNR: {:.6f}, SSIM: {:.6f}, LPIPS: {:.6f}'.format(
            psnr_all, ssim_all, lpips_all))
        logger.info('# Complexity # Params(M): {:.6f}, TFLOPs(G): {:.6f}'.format(
            params_m, tflops_g))
        logger.info('Saved metrics to {}'.format(metric_path))


if __name__ == '__main__':
    main()
