import numpy as np
import pandas as pd
import sklearn

import os
import sys

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
import umap

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("-f", "--file", help="File location: assumes preprocessed FCS file")
parser.add_argument("-n", "--n_neighbors", help="Number of neighbors in UMAP",
                    type=int)
parser.add_argument("-m", "--min_dist", help="Minimum distance value for UMAP points",
                    type=float)
print("DEBUG argparse setup:", parser._actions)

parser.add_argument("-c", "--comps", help="Number of UMAP components",
                    type=int, default=2)
args = parser.parse_args()

data = pd.read_csv(os.path.join(os.getcwd(), args.file), sep='\t')
print(f"{args.file} read successfully")

fit = umap.UMAP(
    n_neighbors=args.n_neighbors,
    min_dist=args.min_dist,
    n_components=args.comps
)
u = fit.fit_transform(data)
print(f"{args.file} transformed successfully")

sns.set(style='white', context='poster', rc={'figure.figsize':(14,10)})
plt.scatter(u[:,0], u[:,1], s = 0.1)
plt.title('UMAP embedding of Dataset');

plt.savefig(args.file + ".png")
print(f"{args.file}.png generated successfully")
