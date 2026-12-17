"""Plot paired classifications on the Holden evaluation pixels."""
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


HERE = Path(__file__).resolve().parent
colors = ['#f3f5f6', '#0075ac', '#df7b00', '#3c274b']


def render(epoch):
    with np.load(HERE / f'epochs{epoch}.npz', allow_pickle=False) as data:
        gt, mask = data['gt_labels'], data['gt_evaluation_mask']
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.7))
        fig.subplots_adjust(left=.093, right=.982, bottom=.097, top=.844, wspace=.065, hspace=.23)
        fig.suptitle(f'Holden Crater   /   {epoch} + {epoch} epochs', fontsize=20, y=.969)
        for i, model in enumerate(('SAM', 'LWNet')):
            for j, (policy, title) in enumerate([('original', 'Original cube'),
                                                ('unmodified', 'N2N4M'),
                                                ('preserve_41', 'N2N4M + 41 original channels')]):
                ax = axes[i, j]
                p = data[model.lower() + '_' + policy + '_class_map']
                image = np.where(mask, np.where(p < 0, 3, np.where(p == gt, 1, 2)), 0)
                ax.imshow(image, interpolation='nearest', cmap=ListedColormap(colors), vmin=0, vmax=3)
                ax.axis('off')
                if not i:
                    ax.set_title(title, fontsize=12, pad=10)
                if not j:
                    ax.text(-.04, .5, model, ha='right', va='center', fontsize=13, fontweight='bold',
                            transform=ax.transAxes)
                n = int((image == 1).sum())
                ax.text(.5, -.045, f'{n:,} / {mask.sum():,}   ({n / mask.sum():.2%})',
                        ha='center', va='top', fontsize=11.5, transform=ax.transAxes)
        names = ['Outside evaluation mask', 'Correct', 'Incorrect', 'Rejected']
        fig.legend([Patch(facecolor=c) for c in colors], names, loc='lower center', ncol=4,
                   frameon=False, fontsize=10)
        fig.savefig(HERE / f'epochs{epoch}.png', dpi=160)
        plt.close(fig)


if __name__ == '__main__':
    for epoch in (25, 50):
        render(epoch)
