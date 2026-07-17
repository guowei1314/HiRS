# Reproduction Instructions for HiRS

**Code Availability Status:** The full source code will be publicly released upon the acceptance of this manuscript. Currently, the core modules (`model` and `train`) have been encrypted to maintain confidentiality during the review process. 

## Hardware Requirements
The experiments were executed on a workstation with the following specifications:
* **Operating System**: Ubuntu
* **CPU**: AMD EPYC 7513
* **RAM**: 256 GB
* **GPU**: Four RTX 4090 GPUs

## Software & Environment
* **Language**: Python 3.9
* **Framework**: PyTorch
* **Compute Platform**: CUDA 11.8

## Execution Instructions
To reproduce the experimental results, you can execute the main script via the terminal. For example, to run the model on the Handwritten dataset with an unaligned rate of 0.5, use the following command:

```bash
python run_main.py --dataset Handwritten --unpaired_ratio 0.5
