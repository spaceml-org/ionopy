# ionopy
Data-Driven Ionosphere Forecasting from sparse GNSS-derived data with Temporal-Fusion Transformers.

## Pre-requisites

Install the dependencies mentioned in the environment.yml file, or directly build the environment from that file using conda:
```bash
conda env create -f environment.yml
conda activate ionopy
```

## Training 

To train a temporal-fusion-transformer model, run the following command:

```bash
cd scripts
python train.py
```

Use `--` to pass additional arguments to the training script. For example, to specify a different batch size:

```bash
python train.py --batch_size 32
```


## Acknowledgements

This work is the research product of FDL-X Heliolab a public/private partnership between NASA, Trillium Technologies Inc (trillium.tech) and commercial AI partners Google Cloud, NVIDIA and Pasteur Labs & ISI, developing open science for all Humankind.


Ionosphere Team 2025:

__Researchers:__ Linnea Wolniewicz, Halil Kelebek, Simone Mestici, Michael Vergalla

__Faculty:__ Giacomo Acciarini, Atilim Gunes Baydin, Tom Berger, Frank Soboczencki 

__Advisors:__ Bala Poduval, Umaa Rebbapragada, Olga Verkhoglyadova
