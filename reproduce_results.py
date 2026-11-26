"""Reproduce the manuscript's four tables and data for its numerical plots."""
import argparse
import csv
from dataclasses import fields, replace
import json
from pathlib import Path

import numpy as np

from market_boundaries import best_gross, bps, competitor_segments, corridor, entry_gross, share_at, status_metrics, ties
from model_sensitivity import Params, shares, profits, solve_aps, solve_bertrand, solve_sav_leader, solve_status_quo

HERE = Path(__file__).resolve().parent
SOLVERS = {"APS": solve_aps, "Bertrand": solve_bertrand, "SAV leader": solve_sav_leader}


def read_parameters(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    p = Params(**{field.name: data["baseline"][field.name] for field in fields(Params)})
    return p, float(data["b_H"]), data["scenarios"]


def export_csv(folder, name, columns, rows):
    with (folder / (name + ".csv")).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def compute(p, b_h, scenarios):
    pre = replace(p,b=b_h)
    old = solve_status_quo(pre)
    q, pi = status_metrics(old,pre)
    deterrence = bps(p)
    if deterrence is None or b_h != p.b:
        raise ValueError("Table 1 BPS uses the paper's baseline b_H=b_S and feasible deterrence.")
    _, bp, bq, bi = deterrence
    table1 = [["Status quo",*old,None,*q,None,*pi,None],["BPS",*bp,None,*bq,None,*bi,None]]
    thresholds = {"Status quo opportunity": float(entry_gross(old,p)[0])}
    for label, solver in SOLVERS.items():
        fare=solver(p)
        assert ties(fare,p)
        z=profits(fare,p)
        thresholds[label]=float(z[2]+p.I)
        table1.append([label,*fare,*(p.Q*shares(fare,p)),*z])
    table3=[]
    checks=[]
    for name,switches in scenarios.items():
        case=replace(p,**switches)
        entries={}
        for label,solver in SOLVERS.items():
            fare=solver(case)
            demand=case.Q*shares(fare,case)
            assert ties(fare,case)
            current=profits(fare,case)[2]
            peak,opt,branch=best_gross(fare,case)
            entries[label]=(demand,current)
            checks.append([name,label,*fare,current,peak-case.I,opt,branch])
        table3.append([name,*entries["APS"][0],*(entries[label][1] for label in SOLVERS)])
    table4 = [[operator,*lo,*hi] for operator,(lo,hi) in zip(("CB","RH","SAV"),corridor(p))]
    return old,pi,table1,thresholds,table3,table4,checks


def plot_figure2(folder, rows, p, lang):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    local_font=Path("C:/Windows/Fonts/msyh.ttc")
    zh = lang=="zh"
    if zh and local_font.exists():
        font_manager.fontManager.addfont(local_font)
        plt.rcParams["font.family"]=font_manager.FontProperties(fname=local_font).get_name()
    plt.rcParams["axes.unicode_minus"]=False
    vals=np.array([[float(x) if x is not None else np.nan for x in row] for row in rows])
    figure, axes=plt.subplots(1,3,figsize=(13.2,3.6),layout="constrained")
    titles=(["(a) 协调阻进入与现状","(b) 固定票价进入机会与容纳定价","(c) SAV利润与购置成本"] if zh else
            ["(a) Coordinated deterrence and status quo","(b) Fixed-fare entry and accommodation","(c) SAV profit and procurement cost"])
    names=(["CB现状","RH现状","CB阻进入","RH阻进入","固定票价进入","APS内点","伯特兰内点","SAV领导内点","CB容纳定价","RH容纳定价"] if zh else
           ["CB status quo","RH status quo","CB BPS","RH BPS","Fixed-fare entry","APS interior","Bertrand interior","SAV leader interior","CB APS","RH APS"])
    for ax,title,columns in zip(axes,titles,[(3,4,1,2),(1,2,5,6,9,10),(5,6,7,8)]):
        for column in columns:
            ax.plot(vals[:,0],vals[:,column],label=names[column-1],linestyle="--" if column in (1,2,7,8) else "-",linewidth=1.4)
        ax.set_title(title,fontsize=10)
        ax.set_xlabel("购置成本（元/90分钟）" if zh else "Procurement cost (CNY per 90 min)",fontsize=9)
        ax.axvline(p.I,color=".55",linewidth=.8,linestyle=":")
        ax.axhline(0,color=".72",linewidth=.75)
        ax.legend(fontsize=7,loc="upper right",frameon=False)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("利润（元/90分钟）" if zh else "Profit (CNY per 90 min)",fontsize=9)
    figure.savefig(folder/f"Figure_2_{lang}.png",dpi=220,metadata={"Software":"Matplotlib"})
    plt.close(figure)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters",type=Path,default=HERE/"parameters.json")
    parser.add_argument("--output",type=Path,default=Path("results"))
    parser.add_argument("--plots",choices=("en","zh","both"))
    args=parser.parse_args()
    folder=args.output
    folder.mkdir(parents=True,exist_ok=True)
    p,b_h,scenarios=read_parameters(args.parameters)
    old,pi,t1,t2,t3,t4,checks=compute(p,b_h,scenarios)
    export_csv(folder,"table1",("case","p_CB","p_RH","p_SAV","q_CB","q_RH","q_SAV","profit_CB","profit_RH","profit_SAV"),t1)
    export_csv(folder,"table2",("case","I"),t2.items())
    export_csv(folder,"table3",("scenario","APS_q_CB","APS_q_RH","APS_q_SAV","APS_profit","Bertrand_profit","SAV_leader_profit"),t3)
    export_csv(folder,"table4",("fare_varied","lower","lower_constraint","upper","upper_constraint"),t4)
    export_csv(folder,"price_deviations",("scenario","structure","p_CB","p_RH","p_SAV","candidate_SAV_profit",
                                        "best_SAV_profit_at_fixed_incumbent_fares","fare_or_limit","branch"),checks)
    fares=solve_aps(p)
    group_shares=[share_at(fares[2],competitor_segments(fares,replace(p,alpha_sav=a))) for a in (0.,1.,2.)]
    export_csv(folder,"acceptance_example",("group","SAV_share"),
               [("alpha=0",group_shares[0]),("alpha=2",group_shares[2]),
                ("equal-weight pooled",(group_shares[0]+group_shares[2])/2),("common alpha=1",group_shares[1])])
    export_csv(folder,"figure3_data",("case","CB_share","RH_share","SAV_share"),
               [[row[0],*(0 if v is None else v/p.Q for v in row[4:7])] for row in (t1[0],t1[2])])
    rows=[]
    for budget in sorted(set(range(0,3301,50))|set(t2.values())|{p.I}):
        sol=bps(replace(p,I=budget))
        bpi=(None,None) if sol is None else tuple(sol[3])
        rows.append([budget,*pi,*bpi,*(threshold-budget for threshold in t2.values()),*t1[2][7:9]])
    export_csv(folder,"figure2_data",("I","CB_status","RH_status","CB_BPS","RH_BPS","SAV_fixed",
                "SAV_APS","SAV_Bertrand","SAV_leader","CB_APS","RH_APS"),rows)
    if args.plots:
        for lang in ("en","zh") if args.plots=="both" else (args.plots,):
            plot_figure2(folder,rows,p,lang)
    print(f"Tables 1–4, deviation checks and plot data saved to {folder.resolve()}")


if __name__ == "__main__":
    main()
