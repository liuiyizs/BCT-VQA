
import os
import sys
import time
import random
import argparse
from math import sqrt

import numpy as np
import cv2
import torch
import clip
from PIL import Image
import pandas as pd
import scipy.io as scio
import csv


# ====================================================================
#  57 Text Prompts
# ====================================================================
PROMPT_GROUPS = {
    # Technical Degradation (35)
    "technical_degradation": [
        'good image block',
        'bad image block',
        'noisy image block',
        'hazy image block',
        'dark image block',
        'bright image block',
        'blurry image block',
        'over exposure image block',
        'sharp image block',
        'colorful image block',
        'dull image block',
        'high contrast image block',
        'low contrast image block',
        'image block without noise',
        'image block without blur',
        'image block with additive gaussian noise',
        'image block with noise in color compression',
        'image block with spatially correlated noise',
        'image block with masked noise',
        'image block with high frequency noise',
        'image block with impulse noise',
        'image block with quantization noise',
        'image block with gaussian blur',
        'image block with motion blur',
        'image block with bokeh blur',
        'uniform color image block',
        'uneven color image block',
        'image block with chromatic aberration',
        'image block without chromatic aberration',
        'image block with distortions',
        'image block without distortions',
        'uniform illumination image block',
        'unevenly illuminated image block',
        'image block with sharpness loss',
        'image block without sharpness loss',
    ],
    # Affective-Aesthetic (18)
    "affective_aesthetic": [
        'Light-hearted image block',
        'Depressing image block',
        'Comfortable image block',
        'Uncomfortable image block',
        'Sad image block',
        'Sentimental image block',
        'Fearful image block',
        'Exciting image block',
        'Satisfactory image block',
        'Calming image block',
        'Fascinating image block',
        'Interesting image block',
        'Impatient image block',
        'Tense image block',
        'Puzzling image block',
        'Delightful image block',
        'Outrageous image block',
        'Disgusting image block',
    ],
    # Content-Semantic (4)
    "content_semantic": [
        'image block of human face or person',
        'image block of natural landscape',
        'image block of text or signage',
        'image block of night scene',
    ],
}

TEXT_PROMPTS = (
    PROMPT_GROUPS["technical_degradation"]
    + PROMPT_GROUPS["affective_aesthetic"]
    + PROMPT_GROUPS["content_semantic"]
)


def exit_folder(folder_name):
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)




def get_divisor_pairs(n):
    pairs = []
    for i in range(1, int(sqrt(n)) + 1):
        if n % i == 0:
            pairs.append((i, n // i))
    return pairs


def compute_grid(H, W, patch_size, n_target):
    base = get_divisor_pairs(n_target)
    candidates = []
    for a, b in base:
        candidates.append((a, b))
        if a != b:
            candidates.append((b, a))

    frame_ratio = H / W
    best = min(candidates, key=lambda rc: abs(rc[0] / rc[1] - frame_ratio))
    n_rows, n_cols = best

    if n_rows > 1:
        h_stride = (H - patch_size) / (n_rows - 1)
        h_positions = [int(round(r * h_stride)) for r in range(n_rows)]
    else:
        h_positions = [(H - patch_size) // 2]

    if n_cols > 1:
        w_stride = (W - patch_size) / (n_cols - 1)
        w_positions = [int(round(c * w_stride)) for c in range(n_cols)]
    else:
        w_positions = [(W - patch_size) // 2]

    return n_rows, n_cols, h_positions, w_positions




def extract_single_frame_feature(frame_rgb, text_tokens,
                                  clip_model, preprocess,
                                  device, patch_size, n_target):
    H, W = frame_rgb.shape[:2]

    if H < patch_size or W < patch_size:
        scale = max(patch_size / H, patch_size / W) * 1.02
        new_W, new_H = int(W * scale), int(H * scale)
        frame_rgb = np.array(
            Image.fromarray(frame_rgb).resize((new_W, new_H), Image.BICUBIC)
        )
        H, W = frame_rgb.shape[:2]

    n_rows, n_cols, h_pos, w_pos = compute_grid(H, W, patch_size, n_target)
    assert n_rows * n_cols == n_target, \
        f"Grid mismatch: {n_rows}x{n_cols}={n_rows*n_cols} != {n_target}"

    patch_tensors = []
    for h in h_pos:
        for w in w_pos:
            patch = frame_rgb[h:h + patch_size, w:w + patch_size, :]
            patch_tensors.append(preprocess(Image.fromarray(patch)))

    images = torch.stack(patch_tensors).to(device)

    with torch.no_grad():
        logits_per_image, _ = clip_model(images, text_tokens)
        probs = logits_per_image.softmax(dim=-1)

    feature = probs.contiguous().view(-1).cpu().numpy()
    return feature




def parse_args():
    p = argparse.ArgumentParser(
        description='Extract per-frame CLIP semantic features')
    p.add_argument('--seed', type=int, default=19920517)
    p.add_argument('--database', default='LSVQ_train', type=str,
                   help='database name (default: LSVQ_train)')
    p.add_argument('--clip_model', type=str, default='ViT-B/32',
                   help='CLIP model name')
    p.add_argument('--patch_size', type=int, default=224)
    p.add_argument('--n_patches', type=int, default=84)
    p.add_argument('--disable_gpu', action='store_true')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()

    # ── reproducibility ──
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda" if not args.disable_gpu and torch.cuda.is_available() else "cpu")



    if args.database == 'LSVQ_train':
        imgs_dir = '/home/ly612/ly/ModularBVQA/data/LSVQ_image_all_fps1_motion'
        save_folder = 'data/LSVQ_clip_features_VIT16/'
        filename_path = 'data/LSVQ_whole_train.csv'

        column_names = ['name', 'p1', 'p2', 'p3',
                        'height', 'width', 'mos_p1',
                        'mos_p2', 'mos_p3', 'mos',
                        'frame_number', 'fn_last_frame', 'left_p1',
                        'right_p1', 'top_p1', 'bottom_p1',
                        'start_p1', 'end_p1', 'left_p2',
                        'right_p2', 'top_p2', 'bottom_p2',
                        'start_p2', 'end_p2', 'left_p3',
                        'right_p3', 'top_p3', 'bottom_p3',
                        'start_p3', 'end_p3', 'top_vid',
                        'left_vid', 'bottom_vid', 'right_vid',
                        'start_vid', 'end_vid', 'is_test', 'is_valid']

        dataInfo = pd.read_csv(filename_path, header=0, sep=',',
                               names=column_names, index_col=False,
                               encoding="utf-8-sig")
        video_names = dataInfo['name'].tolist()
        video_length_read = 8

    elif args.database == 'LSVQ_test':
        imgs_dir = '/home/ly612/ly/ModularBVQA/data/LSVQ_image_all_fps1_motion'
        save_folder = 'data/LSVQ_clip_features_VIT16/'
        filename_path = 'data/LSVQ_whole_test.csv'

        column_names = ['name', 'p1', 'p2', 'p3',
                        'height', 'width', 'mos_p1',
                        'mos_p2', 'mos_p3', 'mos',
                        'frame_number', 'fn_last_frame', 'left_p1',
                        'right_p1', 'top_p1', 'bottom_p1',
                        'start_p1', 'end_p1', 'left_p2',
                        'right_p2', 'top_p2', 'bottom_p2',
                        'start_p2', 'end_p2', 'left_p3',
                        'right_p3', 'top_p3', 'bottom_p3',
                        'start_p3', 'end_p3', 'top_vid',
                        'left_vid', 'bottom_vid', 'right_vid',
                        'start_vid', 'end_vid', 'is_test', 'is_valid']

        dataInfo = pd.read_csv(filename_path, header=0, sep=',',
                               names=column_names, index_col=False,
                               encoding="utf-8-sig")
        video_names = dataInfo['name'].tolist()
        video_length_read = 8

    elif args.database == 'LSVQ_test_1080p':
        imgs_dir = '/home/ly612/ly/ModularBVQA/data/LSVQ_image_all_fps1_motion'
        save_folder = 'data/LSVQ_clip_features_VIT16/'
        filename_path = 'data/LSVQ_whole_test_1080p.csv'

        column_names = ['name', 'p1', 'p2', 'p3',
                        'height', 'width', 'mos_p1',
                        'mos_p2', 'mos_p3', 'mos',
                        'frame_number', 'fn_last_frame', 'left_p1',
                        'right_p1', 'top_p1', 'bottom_p1',
                        'start_p1', 'end_p1', 'left_p2',
                        'right_p2', 'top_p2', 'bottom_p2',
                        'start_p2', 'end_p2', 'left_p3',
                        'right_p3', 'top_p3', 'bottom_p3',
                        'start_p3', 'end_p3', 'top_vid',
                        'left_vid', 'bottom_vid', 'right_vid',
                        'start_vid', 'end_vid', 'is_valid']

        dataInfo = pd.read_csv(filename_path, header=0, sep=',',
                               names=column_names, index_col=False,
                               encoding="utf-8-sig")
        video_names = dataInfo['name'].tolist()
        video_length_read = 8

    elif args.database == 'KoNViD-1k':
        imgs_dir = '/home/ly612/ly/ModularBVQA/data/konvid1k_image_all_fps1'
        save_folder = '/home/ly612/ly/Modular_bc_jiagou/data/Konvid1k_CLIP_VIT32_semantic/'
        filename_path = 'data/KoNViD-1k_data.mat'

        dataInfo = scio.loadmat(filename_path)
        n_video = len(dataInfo['video_names'])
        video_names = []
        for i in range(n_video):
            video_names.append(dataInfo['video_names'][i][0][0].split('_')[0])
        video_length_read = 8

    elif args.database == 'LiveVQC':
        imgs_dir = 'data/livevqc_image_all_fps1/'
        save_folder = 'data/livevqc_CLIP_semantic/'
        filename_path = 'data/LiveVQC_data.mat'

        m = scio.loadmat(filename_path)
        dataInfo = pd.DataFrame(m['video_list'])
        dataInfo['MOS'] = m['mos']
        dataInfo.columns = ['file_names', 'MOS']
        dataInfo['file_names'] = dataInfo['file_names'].astype(str)
        dataInfo['file_names'] = dataInfo['file_names'].str.slice(2, 10)
        video_names = dataInfo['file_names'].tolist()
        video_length_read = 10

    elif args.database == 'CVD2014':
        imgs_dir = 'data/cvd2014_image_all_fps1'
        save_folder = 'data/CVD2014_CLIP_semantic/'
        filename_path = 'data/CVD2014_Realignment_MOS.csv'

        def read_float_with_comma(num):
            return float(num.replace(",", "."))

        file_names = []
        mos = []
        openfile = open(filename_path, 'r', newline='')
        lines = csv.DictReader(openfile, delimiter=';')
        for line in lines:
            if len(line['File_name']) > 0:
                file_names.append(line['File_name'])
            if len(line['Realignment MOS']) > 0:
                mos.append(read_float_with_comma(line['Realignment MOS']))

        dataInfo = pd.DataFrame(file_names)
        dataInfo['MOS'] = mos
        dataInfo.columns = ['file_names', 'MOS']
        dataInfo['file_names'] = dataInfo['file_names'].astype(str)
        dataInfo['file_names'] = dataInfo['file_names'] + ".avi"
        video_names = dataInfo['file_names'].tolist()
        video_length_read = 10

    elif args.database == 'youtube_ugc':
        imgs_dir = 'data/youtube_ugc_image_all_fps05'
        save_folder = 'data/youtube_ugc_CLIP_semantic_vit_32/'
        filename_path = 'data/Youtube_ugc_filtered.txt'

        video_names = []
        with open(filename_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    video_names.append(line.split(',')[0].strip())
        video_length_read = 10

    elif args.database[:12] == 'LIVEYTGaming':
        imgs_dir = 'data/liveytgaming_image_all_fps1'
        save_folder = 'data/liveytgaming_CLIP_semantic/'
        filename_path = 'data/LIVEYTGaming.mat'

        dataInfo = scio.loadmat(filename_path)
        n = len(dataInfo['video_list'])
        video_names = []
        index_all = dataInfo['index'][0]
        for i in index_all:
            video_names.append(dataInfo['video_list'][i][0][0] + '.mp4')
        video_length_read = 8

    elif args.database[:13] == 'LIVE-Qualcomm':
        imgs_dir = 'data/livequalcomm_image_all_fps1'
        save_folder = 'data/livequalcomm_CLIP_semantic/'
        filename_path = 'data/data/LIVE-Qualcomm_qualcommSubjectiveData.mat'

        m = scio.loadmat(filename_path)
        dataInfo = pd.DataFrame(m['qualcommVideoData'][0][0][0])
        dataInfo['MOS'] = m['qualcommSubjectiveData'][0][0][0]
        dataInfo.columns = ['file_names', 'MOS']
        dataInfo['file_names'] = dataInfo['file_names'].astype(str)
        dataInfo['file_names'] = dataInfo['file_names'].str.strip("[']")
        video_names = dataInfo['file_names'].tolist()
        video_length_read = 15

    elif args.database == 'LBVD':
        imgs_dir = 'data/LBVD_image_all_fps1'
        save_folder = 'data/LBVD_CLIP_semantic/'
        filename_path = 'data/LBVD_data.mat'

        dataInfo = scio.loadmat(filename_path)
        n_video = len(dataInfo['video_names'])
        video_names = []
        for i in range(n_video):
            video_names.append(dataInfo['video_names'][i][0][0])
        video_length_read = 10

    elif args.database == 'Waterloo':
        imgs_dir = 'data/waterloo_fps1'
        save_folder = 'data/waterloo_CLIP_semantic/'
        filename_path = 'data/waterloo_data.csv'

        dataInfo = pd.read_csv(filename_path)
        video_names_raw = dataInfo['path']
        video_names = []
        for i in range(dataInfo.shape[0]):
            vn = video_names_raw[i]
            video_name = vn.split('/')[-3] + '_' + vn.split('/')[-2] + '_' + vn.split('/')[-1]
            video_names.append(video_name)
        video_length_read = 9

    elif args.database == 'BVIHFR':
        imgs_dir = 'data/BVI-HFR_image_all_fps1'
        save_folder = 'data/BVIHFR_CLIP_semantic/'
        filename_path = 'data/BVI-HFR-MOS.csv'

        dataInfo = pd.read_csv(filename_path)
        video_names = dataInfo['file_name'].tolist()
        video_length_read = 10

    elif args.database == 'LIVEHFR':
        imgs_dir = 'data/LIVEHFR_image_all_fps1'
        save_folder = 'data/LIVEHFR_CLIP_semantic/'
        filename_path = 'data/LIVEHFR_MOS.csv'

        dataInfo = pd.read_csv(filename_path)
        video_names = dataInfo['filename'].tolist()
        video_length_read = 6

    elif args.database == 'LIVE_livestreaming_rescale':
        imgs_dir = 'data/livestreaming_image_all_fps1'
        save_folder = 'data/livestreaming_rescale_CLIP_semantic/'
        filename_path = 'data/LIVE_livestreaming_scores.csv'

        dataInfo = pd.read_csv(filename_path)
        video_names = dataInfo['video'].tolist()
        video_length_read = 7

    elif args.database == 'ETRI':
        imgs_dir = 'data/ETRI_image_all_fps1'
        save_folder = 'data/ETRI_CLIP_semantic/'
        filename_path = 'data/ETRI_LIVE_MOS.csv'

        dataInfo = pd.read_csv(filename_path)
        video_names = dataInfo['new_videoname'].tolist()
        video_length_read = 5

    else:
        raise ValueError(f"Unknown database: {args.database}")



    def get_video_name_str(database, video_name):
        """Return the folder name used to find frames, matching lp_features.py"""
        if database[:4] == 'LSVQ':
            return video_name
        elif database[:12] == 'LIVEYTGaming':
            return video_name
        elif database[:13] == 'LIVE-Qualcomm':
            return video_name[:-4]
        elif database[:8] == 'Waterloo':
            return video_name
        elif database[:5] == 'BVISR':
            return video_name[:-4]
        elif database == 'CVD2014':
            return video_name[:-4]
        elif database == 'LiveVQC':
            return video_name
        elif database == 'youtube_ugc':
            return video_name[:-4]
        elif database == 'LBVD':
            return video_name[:-4]
        elif database == 'KoNViD-1k':
            return video_name
        elif database == 'BVIHFR':
            return video_name
        elif database == 'LIVEHFR':
            return video_name
        elif database == 'LIVE_livestreaming_rescale':
            return video_name[:-4]
        elif database == 'ETRI':
            return video_name[:-4]
        else:
            return video_name



    print(f"{'Database':.<20s} {args.database}")
    print(f"{'Device':.<20s} {device}")
    print(f"{'CLIP model':.<20s} {args.clip_model}")

    clip_model, preprocess = clip.load(args.clip_model, device)
    clip_model.eval()

    # ── 打印模型参数信息 ──
    total_params = sum(p.numel() for p in clip_model.parameters())
    trainable_params = sum(p.numel() for p in clip_model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    print(f"\n{'Model Parameters':.^60s}")
    print(f"{'=' * 60}")
    print(f"{'Total parameters':.<40s} {total_params:>15,}")
    print(f"{'Trainable parameters':.<40s} {trainable_params:>15,}")
    print(f"{'Frozen parameters':.<40s} {frozen_params:>15,}")
    print(f"{'=' * 60}\n")

    text_tokens = clip.tokenize(TEXT_PROMPTS).to(device)
    n_texts = len(TEXT_PROMPTS)
    feat_dim = args.n_patches * n_texts

    print(f"{'Text prompts':.<20s} {n_texts}")
    print(f"{'Patches / frame':.<20s} {args.n_patches}")
    print(f"{'Feature dim':.<20s} {feat_dim}  "
          f"({args.n_patches} patches x {n_texts} texts)")
    print(f"{'Videos':.<20s} {len(video_names)}")
    print(f"{'Frames/video':.<20s} {video_length_read}")
    print()



    t_total = time.time()
    n_processed = 0
    n_skipped = 0

    for i in range(len(video_names)):
        video_name_str = get_video_name_str(args.database, video_names[i])
        path_name = os.path.join(imgs_dir, video_name_str)

        print(f"[{i + 1:>6}/{len(video_names)}] {video_name_str:<40s}", end="  ")
        t0 = time.time()

        if not os.path.isdir(path_name):
            print("[NOT FOUND]")
            n_skipped += 1
            continue

        # ── check if all frames already done (resume support) ──
        dst_dir = os.path.join(save_folder, video_name_str)
        all_done = True
        for j in range(video_length_read):
            save_path = os.path.join(dst_dir, '{:03d}'.format(j) + '_clip.npy')
            if not os.path.exists(save_path):
                all_done = False
                break

        if all_done:
            print(f"{video_length_read:>3d} frames   [SKIP]")
            n_processed += 1
            continue

        # ── create save folder ──
        exit_folder(dst_dir)

        # ── read & process each frame (same as lp_features.py) ──
        for j in range(video_length_read):
            save_path = os.path.join(dst_dir, '{:03d}'.format(j) + '_clip.npy')
            if os.path.exists(save_path):
                continue  # skip already extracted frames

            imge_name = os.path.join(path_name, '{:03d}'.format(int(j)) + '.png')

            if not os.path.exists(imge_name):
                print(f"\n    [WARN] Frame not found: {imge_name}")
                continue

            bgr = cv2.imread(imge_name)
            if bgr is None:
                print(f"\n    [WARN] Cannot read: {imge_name}")
                continue

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            feat = extract_single_frame_feature(
                rgb, text_tokens, clip_model, preprocess,
                device, args.patch_size, args.n_patches,
            )

            np.save(save_path, feat)

        dt = time.time() - t0
        print(f"{video_length_read:>3d} frames   {dt:6.1f}s")
        n_processed += 1

    elapsed = time.time() - t_total
    print(f"\n{'=' * 60}")
    print(f"Finished.  processed={n_processed}  skipped={n_skipped}  "
          f"total_time={elapsed:.1f}s")