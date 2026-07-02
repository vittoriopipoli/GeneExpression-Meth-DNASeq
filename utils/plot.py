import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from scipy import stats
import copy

def plot_r2(prediction=None, label=None, xlabel="Predicted expression level", title=None, path="",
            ylabel="Median expression level", font={'family' : 'serif', 'weight' : 'normal', 'size': 24}, 
            rcparams={'mathtext.default': 'regular', 'axes.spines.top': False, 'axes.spines.right': False},save=True):
    prediction = np.array(prediction)
    label = np.array(label)
    result_dict = {
        'prediction': prediction,
        'y_true':     label,
    }
    result_df = pd.DataFrame(result_dict)
    are_all_equal = all(x == prediction[0] for x in prediction)
    if are_all_equal:
        r_value = 0
        pearson = 0
        spearman = 0
        
    else:
        slope, intercept, r_value, p_value, std_err = stats.linregress(prediction, label) 
        pearson, _ = stats.mstats.pearsonr(prediction, label)
        spearman = stats.spearmanr(prediction, label)[0]
        r_value = r_value**2

    params = {'mathtext.default': 'regular' }          
    plt.rcParams.update(params)
    font = {'family' : 'serif',
            'weight' : 'normal',
            'size'   : 16}
    matplotlib.rc('font', **font)
    if are_all_equal:
        kernel = ["black" for _ in range(len(prediction))]
    else:
        values = np.vstack([prediction, label])
        kernel = stats.gaussian_kde(values)(values)

    fig, ax = plt.subplots(figsize=(11, 8.5))
    sns.scatterplot(
        data=result_df,
        x="prediction",
        y="y_true",
        c=kernel,
        cmap="viridis",
        ax=ax,
    )
    ax.set_ylabel("y_true")
    ax.set_xlabel("prediction")
    plt.title(f"{title}")
    plt.legend(loc="upper left", 
            title=f"Spearman:{round(spearman,3)}\nR$^{2}$: {round(r_value,3)}\nn={format(len(result_df),',d')}",
            frameon=False)
    value_range = [np.max([np.min(prediction), np.min(label)]), np.min([np.max(prediction), np.max(label)]) ]
    sns.lineplot(x=value_range, y=value_range, ax=ax, c="red"
                , zorder=-100
                )
    if save:
        print(f"{path}/scatter.png")
        plt.savefig(f"{path}/scatter.png")
        result_df.to_csv(f"{path}/scatter.csv", index=False)
    return plt

def single_attentionplot_REG(ax, ax_histx, ax_histy, catt, j, i):
    ax.matshow(catt, cmap="viridis")
    ax.set_yticks([int((catt.shape[0]-1)*i/6) for i in range(7)])

    ax_histx.matshow(catt[0:1, :], cmap="viridis")
    ax_histx.set(aspect=(catt.shape[0])/13)
    ax_histy.matshow(catt[:, 0:1], cmap="viridis")
    ax_histy.set(aspect=(13/catt.shape[0]))

    ax_histx.set_xticks([int((catt.shape[0]-1)*i/6) for i in range(7)])
    ax_histx.set_yticks([0])
    ax_histx.set_yticklabels(['[REG]'])

    ax_histy.set_xticks([])
    ax_histy.set_xticklabels([])
    ax_histy.set_yticks([])

    if i == 0 and j==0:
        ax_histx.set_title(f"Layer{j+1}\nHead{i+1}\n",pad=20)
    elif i==0:
        ax_histx.set_title(f"Layer{j+1}\n",pad=20)
    elif j==0:
        ax_histx.set_title(f"Head{i+1}\n",pad=20)
    ax.set_xticks([])

    ########################################################
def attention_plot_REG(atts, epoch, show=True, fontsize=16.0):
    if len(atts)==0:
        return 0
    plt.rcParams.update({'font.size': fontsize})
    collapsed_atts = []
    for catts in atts:
        collapsed_atts.append(np.mean(catts, axis=0, keepdims=True))

    n_heads = atts[0].shape[1]
    matdim = atts[0].shape[2]-1
    gene=13
    left, width = 0.1, 0.65
    bottom, height = 0.1, 0.65
    spacing = 0.000
    fig = plt.figure(figsize=(10,  10))
    for j, catts in enumerate(collapsed_atts):
        for i in range(n_heads):
            leftslack = 0.8*i
            bottomslack = 0.8*j
            rect_scatter = [left + leftslack,                   bottom - bottomslack,                    width, height]
            rect_histx   = [left + leftslack,                   bottom + height + spacing - bottomslack, width, 0.05]
            rect_histy   = [left + width + spacing + leftslack, bottom - bottomslack,                    0.05,  height]
            ax       = fig.add_axes(rect_scatter)
            ax_histx = fig.add_axes(rect_histx)
            ax_histy = fig.add_axes(rect_histy)
            single_attentionplot_REG(ax, ax_histx, ax_histy, catts[0, i, :, :], j, i)

    fig.suptitle(f'Mean Attention Plot - Epoch: {epoch}')
    # if show:
    #     plt.show()
    # else:
    #     plt.savefig(f"/tmp/att_plots/attention_plot_REG_{epoch}")
    return plt

# atts = np.random.rand(4, 8, 4, 667, 667)
# attention_plot_REG(atts, 1)


if __name__=="__main__":
    predictions = np.array([0.0, 0.0, 0.0 , 0.0, 0.0, 0.0, 0.0])
    # predictions = np.array([0.9, 1.5,3.3, 4, 5, 5, 4])
    # predictions = np.array([0.7, 1.9,3.1, 2, 4, 4, 3])
    labels      = np.array([0.9, 1.5,3.3, 4, 5, 5, 4])
    plot_r2(predictions, labels, title="Test", path="/work/H2020DeciderFicarra/vpipoli/geneexpression/utils")
    print("done")
