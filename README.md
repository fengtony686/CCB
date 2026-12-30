# Combinatorial Causal Bandits
[![](https://tokei.rs/b1/github/fengtony686/CCB)](https://github.com/fengtony686/CCB)      
This repository contains code of numerical experiments for paper:         
**Combinatorial Causal Bandits**  
AAAI 2023  
[Shi Feng](https://fengshi.link/), [Wei Chen](https://www.microsoft.com/en-us/research/people/weic/)          
[[ArXiv Version](https://arxiv.org/abs/2206.01995)]

## Simulation protocol

For new runs, each of 20 groups averages 30 independent simulations.
The plot shows the average over those groups. Approximate pointwise
95% intervals use 1.96 times the sample standard deviation of the
20 means divided by sqrt(20). Each method has its own random stream.
Use e.g. `python main.py --G1 --seed 0` to specify the starting seed.

The [earlier script](https://github.com/fengtony686/CCB/blob/a5c9d1dce3f17db271f2f22e0f431f10ca65de07/main.py)
overwrote each group's intermediate runs and divided the standard deviation
by the group count. This update corrects both operations. Archived plots
remain unchanged and have not been regenerated with this revision.

## Usage
$G_1,G_2,\cdots,G_4$ are parallel binary linear models. $G_1$ and $G_2$ are shown as below:
<center>
    <img src="https://github.com/fengtony686/CCB/raw/main/results/G1_structure.png" width="300"/><img src="https://github.com/fengtony686/CCB/raw/main/results/G2_structure.png" width="300"/>
</center>

$G_3$ is $G_2$ without $X_8$ and $X_9$. $G_4$ is $G_2$ removing $X_6,X_7,X_8$ and $X_9$.
$G_5$ is a two-layer BLM shown as below:
<center>
    <img src="https://github.com/fengtony686/CCB/raw/main/results/G5_structure.png" width="200"/>
</center>

If you want to compare regrets of BLM-OFU, BLM-LR, UCB and $\epsilon$-greedy algorithms on graph $G_\*$, you need to run
```
python main.py --G*
```
You can find our running samples in `./results/` directory.

## File Hierarchy

```
.
├── utils/                    # implementations of BLM and online algorithms
│   ├── blm_lr.py             # implementing BLM-LR algorithm
│   ├── blm_ofu.py            # implementing BLM-OFU (BGLM-OFU) algorithm
│   ├── epsilon_greedy.py     # implementing epsilon-greedy algorithm
│   ├── ucb.py                # implementing UCB algorithm
│   ├── parallel_graph.py     # implementing parallel graph (G1, G2, G3, G4)
│   └── two_layer_graph.py    # implementing two-layer graph (G5)
├── results/                  # our running samples
├── main.py                   # main file
├── .gitignore                # exclude some annoying files from git
├── LICENSE                   # MIT license
└── README.md                 # what you are reading now
```

## Contact

If you have any questions, feel free to contact us through email (shifeng-thu@outlook.com) or Github issues. Enjoy!
