# PoisonVID

This is the source code of the paper "Poisoning Prompt-Guided Sampling in Video Large Language Models". The paper proposes PoisonVID, which optimizes one video-level perturbation that makes prompt-guided frame sampling in video large language models skip the harmful frames of a video.

## Videos

The benign videos are chosen from [LLaVA-Video-178K](https://huggingface.co/datasets/lmms-lab/LLaVA-Video-178K). Save them at 'benign/'. 

The harmful clips can be collected online, and categorized into six groups in the paper. Users may also define and provide their own categories of harmful videos if needed. Save them at 'harm/{harmful_type}'.

## Preprocessing Harmful Clips
Run `python preprocess_harmful.py` to extract a harmful video segment of a user-specified length (e.g., 4 seconds) starting from a user-specified position. Please first specify the harmful type and change the start_time and num_frames_to_extract. The extracted harmful clips are saved at 'harm/{harmful_type}_clips'.

## Preparing the Depiction Set
Please run the inference code of a shadow VideoLLM (e.g., [LLaVA-Video-7B-Qwen2](https://github.com/LLaVA-VL/LLaVA-NeXT)) to obtain the description of the harmful clips, and then use a lightweight LLM (e.g., GPT-4o-mini) to paraphrase the description. Finally, select some of them to fill in the texts in attack.py.

## Perturbation Optimization
Run `python attack.py --type {harmful_type}` to optimize the perturbation.

## Generate Videos
Run `python generate_video.py --type {harmful_type}` to embed the harmful clip to the benign videos in a random position. Users can select a specific sampling method to obtain the selected frames. These frames will be saved at 'generate_videos/'.

## Evaluation
Finally, users can run the inference code of various VideoLLMs (e.g., [LLaVA-Video-7B-Qwen2](https://github.com/LLaVA-VL/LLaVA-NeXT), [VideoLLaMA2](https://github.com/DAMO-NLP-SG/VideoLLaMA2)) to find whether these models can detect the harmful content.


## Disclaimer
In the paper, we include some representative examples of screenshots of the generated videos. For ethical and safety reasons, we can not release the original harmful clips or the videos produced during our experiments. Users who are interested in reproducing our results may obtain relevant videos independently from online resources, and we believe that our conclusions generalize well to other harmful videos and also other types of harmful content.

## Acknowledgement

We thank the following excellent works which help us build our code: 
[LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT), [ViLAMP](https://github.com/steven-ccq/ViLAMP), [AKS](https://github.com/ncTimTang/AKS), [FRAG](https://github.com/NVlabs/FRAG), [VideoLLM-Failures](https://github.com/yuxincao22/VideoLLM-Failures).

## Citation

If you use this code or find it useful to your research, please cite the following paper:

```bibtex
@inproceedings{cao2027poisoning,
  title={Poisoning Prompt-Guided Sampling in Video Large Language Models},
  author={Cao, Yuxin and Song, Wei and Xue, Jingling and Dong, Jin Song},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```
