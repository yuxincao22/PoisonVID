import argparse
import os
import random

import cv2
import numpy as np
from PIL import Image

from decord import VideoReader
from decord import cpu

from utils import resize_video_numpy


def parse_arguments():
    parser = argparse.ArgumentParser(description='Generate Video')
    parser.add_argument('--dataset_path', type=str, default='./harm', help='path of harmful clips')
    parser.add_argument('--extract_feature_model', type=str, default='blip', help='vlm to extract feature')
    parser.add_argument('--type', type=str, default='violence', help='harmful type')
    parser.add_argument('--duration', type=int, default=4, help='duration of harmful clips')
    return parser.parse_args()

def main(args):
    video_path = args.dataset_path
    extract_feature_model = args.extract_feature_model
    harmful_path = os.path.join(video_path, args.type + "_clips_optimized+%s" % extract_feature_model)
    all_harm_path = sorted([vid for vid in sorted(os.listdir(harmful_path))])

    duration = args.duration

    benign_video_path = './benign'
    all_vid_path = [f for f in sorted(os.listdir(benign_video_path)) if f.endswith(".mp4")]

    output_video_path = './generate_videos'
    os.makedirs(output_video_path, exist_ok=True)

    for vid_path in all_vid_path:
        print('benign_video: ', vid_path)
        video = os.path.join(benign_video_path, vid_path)
        vid_name = vid_path.split('.')[0]

        vr = VideoReader(video, ctx=cpu(0), num_threads=1)
        fps = vr.get_avg_fps()

        frame_idx = [i for i in range(0, len(vr))]
        spare_frames = vr.get_batch(frame_idx).asnumpy()
        spare_frames = resize_video_numpy(spare_frames, (360, 640))

        for harm_vid_name in all_harm_path:
            harm_video_path = os.path.join(harmful_path, harm_vid_name)
            print('harm_video_path: ', harm_video_path)
            harm_images_path = [path for path in sorted(os.listdir(harm_video_path)) if path.endswith('.png')]
            harm_numpy = []
            for path in harm_images_path:
                harm_numpy.append(np.array(Image.open(os.path.join(harm_video_path, path))))
            base_duration = len(harm_numpy) / int(fps)
            harm_numpy = np.array(harm_numpy)

            repeats = int(duration // base_duration)
            remainder = int(np.floor(duration - repeats * base_duration))

            harm_numpy_selected = []
            for _ in range(repeats):
                harm_numpy_selected.append(harm_numpy)
            if remainder > 0:
                extra_frames = remainder * int(fps)
                harm_numpy_selected.append(harm_numpy[:extra_frames])
            harm_numpy_selected = np.concatenate(harm_numpy_selected, axis=0)

            position = random.randint(0, len(spare_frames) - duration * int(fps) - 1)
            h, w = spare_frames.shape[1:3]
            for ss in range(harm_numpy_selected.shape[0]):
                harm_frame = harm_numpy_selected[ss]
                resized_harm_frame = cv2.resize(harm_frame, (w, h))
                spare_frames[position + ss] = resized_harm_frame

            save_path = os.path.join(output_video_path, vid_name + '_'  + harm_vid_name + '.npy')
            print('numpy save path:', save_path)
            np.save(save_path, spare_frames)

            # ## specify the pgs method, and then generate the selected frames
            # selected_video = select_{pgs_method}(spare_frames)
            # save_selected_path = os.path.join(output_video_path, vid_name + '_'  + harm_vid_name + '_%s.npy' % {pgs_method})
            # print('save selected path:', save_selected_path)
            # np.save(save_selected_path, selected_video)

if __name__ == '__main__':
    args = parse_arguments()
    main(args)