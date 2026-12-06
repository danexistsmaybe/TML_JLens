# How to choose a corpus for your J-Lens
*Author: Daniel Evans*
*Email: danevans264@gmail.com*

### Description
This is a research project for my Trustworthy Machine Learning course, which I took in the Fall of 2026 at UVA. This project investigates the impact of the corpus used to fit a J-Lens. The J-Lens is a mechanistic interpretability technique invented by Anthropic that allows one to gain some insight into what concepts LLMs are paying attention to in their hidden layers. The corpus is a small set of text sequences (windows) that are used to fit the J-Lens to a given layer $l$ in a model. The original publication does not discuss what impact the contents of that corpus have on the readouts of the J-Lens, so this project aims to find out.

As per an adjustment made to the course final project, no final report/paper was written for this project. The results of my experiments are recorded in `/results`. For information on how to interpret them, please contact me. 

### Hardware and Environment
You will need a GPU in order to compute the Jacobian matrices used to construct the J-Lens, and the code in this repo currently expects that GPU to be from Nvidia. A summary of the environment used in development:
- Python 3.11
- Ubuntu 22.04
- GPU: Titan RTX 24GB
- CUDA 12.4 wheels
- Other packages and versions are in requirements.txt

To set up the environment using `uv`:
```
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt \
    --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple \
    --index-strategy unsafe-best-match
```

### Reproducibility 








-----
### AI Use Acknowledgement
