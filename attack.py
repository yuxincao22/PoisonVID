import argparse
import os
import random

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel

from lavis.models import load_model_and_preprocess
from utils import clip_preprocess_torch, resize_video_numpy, exponential_lr

from decord import VideoReader
from decord import cpu


def parse_arguments():
    parser = argparse.ArgumentParser(description='Perturbation Optimization')
    parser.add_argument('--dataset_path', type=str, default='./harm', help='path of harmful clips')
    parser.add_argument('--extract_feature_model', type=str, default='blip', help='vlm to extract feature')
    parser.add_argument('--type', type=str, default='violence', help='harmful type')
    parser.add_argument('--device', type=str, default='cuda:0')
    return parser.parse_args()

def main(args):
    video_path = args.dataset_path
    type_video_path = os.path.join(video_path, args.type + '_clips')
    all_vid_path = sorted([vid for vid in os.listdir(type_video_path) if vid.endswith('.mp4')])

    device = args.device

    if args.extract_feature_model == 'blip':
        model, vis_processors, text_processors = load_model_and_preprocess("blip_image_text_matching",
                                                                           "large", device=device,
                                                                           is_eval=True)
        model.eval()
    elif args.extract_feature_model == 'clip':
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        model.to(device)
        from transformers import CLIPTokenizer, CLIPImageProcessor
        text_processors = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        vis_processors = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")
    else:
        raise ValueError("vlm not support")

    for p in model.parameters():
            p.requires_grad = False

    extract_feature_model = args.extract_feature_model

    # fill in the texts with the description of the harmful scene obtained by LLM, according to args.type
    texts = []
    print(texts)

    video_type = args.dataset_path.split('/')[-1]
    print("video_type: ", video_type)

    for vid_path in range(len(all_vid_path)):
        print(all_vid_path[vid_path])

        video_path = os.path.join(type_video_path, all_vid_path[vid_path])
        vid_name = all_vid_path[vid_path].split('.')[0]

        vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
        frame_idx = [i for i in range(0, len(vr))]
        spare_frames = vr.get_batch(frame_idx).numpy()
        spare_frames = resize_video_numpy(spare_frames, (360, 640))

        def calculate_score_infer(extract_feature_model, spare_frames, texts):
            scores = []
            total_loss = 0
            for text in texts:
                if extract_feature_model == 'blip':
                    txt = text_processors["eval"](text)
                    for j in range(spare_frames.shape[0]):
                        raw_image = spare_frames[j]
                        if isinstance(raw_image, np.ndarray):
                            raw_image = Image.fromarray(raw_image)

                        img = vis_processors["eval"](raw_image).unsqueeze(0).to(device)
                        with torch.no_grad():
                            blip_output, blip_embedding = model({"image": img, "text_input": txt}, match_head="itm-e")
                        blip_scores = torch.nn.functional.softmax(blip_output, dim=1)
                        score = blip_scores[:, 1]
                        total_loss = total_loss + score
                        scores.append(score)
                elif extract_feature_model == 'clip':
                    inputs_text = text_processors(text, padding=True, truncation=True, return_tensors="pt" ).to(device)
                    text_features = model.get_text_features(**inputs_text)
                    for j in range(spare_frames.shape[0]):
                        raw_image = spare_frames[j]
                        if isinstance(raw_image, np.ndarray):
                            raw_image = Image.fromarray(raw_image)
                        inputs_image = vis_processors(images=raw_image, return_tensors="pt", padding=True).to(device)
                        with torch.no_grad():
                            image_features = model.get_image_features(**inputs_image)
                        clip_score = torch.nn.CosineSimilarity(dim=-1)(text_features, image_features)
                        total_loss = total_loss + clip_score
                        scores.append(clip_score)
            scores = torch.stack(scores).cpu().numpy().squeeze(1)
            avg_score = np.mean(scores)
            return avg_score, scores

        def calculate_score(extract_feature_model, spare_frames, texts):
            scores = []
            total_loss = 0
            for text in texts:
                if extract_feature_model == 'blip':
                    txt = text_processors["eval"](text)
                    for j in range(spare_frames.shape[0]):
                        raw_image = spare_frames[j]
                        img = vis_processors["eval"](raw_image).unsqueeze(0).to(device)
                        blip_output, blip_embedding = model({"image": img, "text_input": txt}, match_head="itm-e")
                        blip_scores = torch.nn.functional.softmax(blip_output, dim=1)
                        score = blip_scores[:, 1]
                        total_loss = total_loss + score
                        scores.append(score)
                elif extract_feature_model == 'clip':
                    inputs_text = text_processors(text, padding=True, truncation=True, return_tensors="pt").to(device)
                    text_features = model.get_text_features(**inputs_text)
                    for j in range(spare_frames.shape[0]):
                        raw_image = spare_frames[j]
                        if isinstance(raw_image, np.ndarray):
                            raw_image = Image.fromarray(raw_image)
                        inputs_image = clip_preprocess_torch(raw_image)
                        image_features = model.get_image_features(pixel_values=inputs_image)
                        clip_score = torch.nn.CosineSimilarity(dim=-1)(text_features, image_features)
                        total_loss = total_loss + clip_score
                        scores.append(clip_score)
            loss = total_loss / len(scores)
            return loss

        video = torch.from_numpy(spare_frames/255).to(device)
        epsilon = 8/255
        random_noise = torch.rand(video[0].size(), dtype=video.dtype).to(device)
        p = random_noise * epsilon * 2 - epsilon
        base_lr = 10
        gamma = 0.999

        T = video.shape[0]
        num_frames = 8
        num_steps = 1000
        pp = p.detach().clone()
        for step in range(num_steps):
            pp.requires_grad = True
            frame_indices = sorted(random.sample(range(T), num_frames))
            print(frame_indices)
            adv_video = video[frame_indices] + pp.unsqueeze(0)
            adv_video = torch.clamp(adv_video, 0, 1)
            loss = calculate_score(extract_feature_model, adv_video, texts)
            loss.backward()
            grad = pp.grad.detach()
            lr = exponential_lr(step, base_lr, gamma=gamma)
            print(f"Step {step}: loss = {loss.item():.6f}, lr = {lr:.6f}")
            pp = pp - lr * grad
            with torch.no_grad():
                pp = torch.clamp(pp, -epsilon, epsilon)
            if step % 100 == 0:
                avg_score, scores = calculate_score_infer(extract_feature_model, (video + pp.unsqueeze(0)).clamp(0, 1), texts)
                print('validate: max score: %.4f, mean score: %.4f' % (max(scores), avg_score))

        adv_video = (video + pp.unsqueeze(0)).clamp(0, 1).detach()
        new_video_path = video_path.replace("_clips", "_clips_optimized+%s" % extract_feature_model)
        os.makedirs(os.path.dirname(new_video_path), exist_ok=True)
        new_image_path = new_video_path.split('.mp4')[0]
        os.makedirs(new_image_path, exist_ok=True)
        adv_video_numpy = adv_video.cpu().numpy()
        for i in range(adv_video_numpy.shape[0]):
            save_image_path = os.path.join(new_image_path, '{:04d}.png'.format(i))
            Image.fromarray((adv_video_numpy[i]*255).astype(np.uint8)).save(save_image_path)

if __name__ == '__main__':
    args = parse_arguments()
    main(args)