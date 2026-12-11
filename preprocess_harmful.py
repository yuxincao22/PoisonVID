import os
import cv2
from decord import VideoReader
from decord import cpu

video_folder_path = 'harm/{harmful_type}/'
output_folder_path = 'harm/{harmful_type}_clip/'

video_files = [vid for vid in os.listdir(video_folder_path) if vid.endswith('mp4')]

start_time = 0 # starting time (s)
num_frames_to_extract = 0 # how many frames do you want extract

if not os.path.exists(output_folder_path):
    os.makedirs(output_folder_path)

for video_file in video_files:
    print(video_file)
    video_path = os.path.join(video_folder_path, video_file)

    vr = VideoReader(video_path, ctx=cpu(0))
    total_frames = len(vr)
    fps = vr.get_avg_fps()

    start_frame = int(start_time * fps)
    if start_frame >= total_frames:
        print(f"Error: Start frame {start_frame} exceeds the total frames {total_frames} in {video_file}. Skipping.")
        continue
    num_frames_to_extract = min(num_frames_to_extract, total_frames - start_frame)
    H, W = vr[0].asnumpy().shape[:2]

    output_video_path = os.path.join(output_folder_path, f'{video_file}')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (W, H))

    for i in range(start_frame, start_frame + num_frames_to_extract):
        frame = vr[i].asnumpy()
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out.write(frame_bgr)

    out.release()
    print(f"Processed {video_file} and saved to {output_video_path}")

print("All videos processed successfully.")