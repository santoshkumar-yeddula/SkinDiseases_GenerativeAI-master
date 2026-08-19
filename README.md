# Improvement of Skin Disease Identification System using Generative AI

This is the official code release for the paper titled -
### "Improvement of skin disease identification system using Generative AI"

## Abstract of the Paper 
Identification of skin diseases, such as leprosy, Tinea
Versicolor, and Vitiligo from the normal skin is one of the
challenging tasks due to having all but similar kind of nature
and variation of skin types and its color. Therefore, success rate
for identification of the disease is comparatively poor compared
to the other computer vision tasks. Traditional deep learning
models are not successful in this domain due to the lack of a huge
number of data. To address the problem, in the present work,
we introduced a customized Generative Adversarial Network
(GAN) to generate synthetic data. With data augmentation, we
found maximum 94.25% recognition accuracy using DensenNet-
121, which is 10.95% better than the accuracy achieved without
augmentation.

### Packages Required
This repository containes the implementation of described methodology in `Python` language with the help of `PyTorch` Deep Learning framework.

The details requirement is [here](requirements.txt)

#IMPORTS
import torch
import os
import numpy as np
import matplotlib.pyplot as plt
import torchvision.utils as utils

plot_path='plots' # plots the LOSS
device = 'cuda' if torch.cuda.is_available() else 'cpu' # check For GPU

def compute_gradient_penalty(real, fake, discriminator, lambda_pen):
    # Compute the sample as a linear combination
    alpha = torch.rand(real.shape[0], 1, 1, 1).to(device)
    alpha = alpha.expand_as(real)
    x_hat = alpha * real + (1 - alpha) * fake
    # Compute the output
    x_hat = torch.autograd.Variable(x_hat, requires_grad=True)
    out = discriminator(x_hat)
    # compute the gradient relative to the new sample
    gradients = torch.autograd.grad(
        outputs=out,
        inputs=x_hat,
        grad_outputs=torch.ones(out.size()).to(device),
        create_graph=True,
        retain_graph=True,
        only_inputs=True)[0]
    # Reshape the gradients to take the norm
    gradients = gradients.view(gradients.shape[0], -1)
    # Compute the gradient penalty
    penalty = (gradients.norm(2, dim=1) - 1) ** 2
    penalty = penalty * lambda_pen
    return penalty


def plot(val_loss,train_loss):
    plt.title("Loss after epoch: {}".format(len(train_loss)))
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.plot(list(range(len(train_loss))),train_loss,color="r",label="Generator_loss",alpha=0.7)
    plt.plot(list(range(len(val_loss))),val_loss,color="b",label="Discriminator_loss",alpha=0.7)
    plt.legend()
    plt.savefig(os.path.join(plot_path,"loss_model.png"))
    plt.close()

def penalty(loss):
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.plot(list(range(len(loss))),loss,color="r",label="Gradient_penalty",alpha=0.7)
    plt.legend()
    plt.savefig(os.path.join(plot_path,"penalty.png"))
    plt.close()

def w_distance(loss):
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.plot(list(range(len(loss))),loss,color="r",label="w_distance",alpha=0.7)
    plt.legend()
    plt.savefig(os.path.join(plot_path,"w_distance.png"))
    plt.close()
We recommend creating a virtual `conda` environment first, then proceed further.
```bash
conda create -n <env_name> python=3.7.3
conda activate <env_name>
pip install -r requirements.txt # It will install required dependencies.
```
## Repository Structure

**"GCN"** : It contains the implementation of preprocessing steps, for e.g. `global contrast normalization`.

**"WGAN_GP"** : It contains the implemenation of Wasserstien GAN (Generative Adversarial Network) with Gradient penalty. And a code to generate synthetic samples from random noise vector.

**"assets"** : Contains a subset of original dataset, & related images for markdown files.

