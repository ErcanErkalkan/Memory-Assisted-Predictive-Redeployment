"""Render the seed-level recovery diagnostic and complementary LaTeX table."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from noise_forks import ROOT


def main():
    stats = ROOT/"results/statistics"
    dest_fig = ROOT/"results/figures"
    dest_tab = ROOT/"results/tables"
    dest_fig.mkdir(parents=True, exist_ok=True)
    dest_tab.mkdir(parents=True, exist_ok=True)
    
    r = pd.read_csv(stats/"noise_recovery_curves.csv")
    r = r[r.noise.eq(.15)]
    colors = {"filtered":"#007C83","direct":"#795548"}
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":8.2,"axes.spines.top":False,"axes.spines.right":False}):
        for metric in ("HV","IGD"):
            fig, axes = plt.subplots(2,3,figsize=(9.3,4.9),layout="constrained")
            for ax,(case,group) in zip(axes.ravel(),r.groupby("scenario")):
                for arm,x in group.groupby("arm"):
                    m = x[f"{metric}_mean"].to_numpy()
                    se = x[f"{metric}_std"].to_numpy()/30**.5
                    fe = x.offspring_FE.to_numpy()
                    ax.plot(fe,m,color=colors[arm],label=arm.title(),marker="o",lw=1.4,ms=3)
                    ax.fill_between(fe,m-se,m+se,color=colors[arm],alpha=.17,linewidth=0)
                ax.set_title(case,loc="left",fontweight="bold",fontsize=9)
                ax.set_xticks([0,40,80,120])
                ax.grid(axis="y",alpha=.25)
            fig.suptitle(f"Recovery after admission at prediction noise η = 0.15 · {metric}",fontsize=13,fontweight="bold")
            fig.supxlabel("Offspring objective-vector evaluations after admission")
            fig.supylabel("Normalized hypervolume" if metric == "HV" else "Inverted generational distance")
            handles,labels = axes[0,0].get_legend_handles_labels()
            fig.legend(handles,labels,loc="outside lower center",ncols=2,frameon=False)
            fig.savefig(dest_fig/f"noise_recovery_{metric}.pdf",metadata={"Author":"","Title":"Conditional recovery"})
            fig.savefig(dest_fig/f"noise_recovery_{metric}.png",dpi=200,metadata={"Author":""})
            plt.close(fig)
    for family in ("noise_endpoint","nominal","ablation","three_objective"):
        f=pd.read_csv(stats/f"{family}_tests.csv")
        columns=[k for k in ["scenario","noise","comparator","metric","mean","bootstrap_low","bootstrap_high","p_holm"] if k in f]
        latex=f[columns].to_latex(index=False,longtable=True,escape=True,float_format=lambda x:f"{x:.5g}")
        (dest_tab/f"{family}_tests.tex").write_text(latex,encoding="utf-8")


if __name__=="__main__":
    main()
