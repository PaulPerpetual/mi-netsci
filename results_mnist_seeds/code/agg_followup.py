import json, numpy as np, sys
F = [json.load(open(f"results_mnist_seeds/per_seed/seed{s}/followup.json")) for s in range(10)]
f = lambda x, p=3: f"{np.mean(x):.{p}f} ± {np.std(x, ddof=1):.{p}f}"
R = {}
for net in ["trained", "untrained"]:
    n = [x["nulls"][net] for x in F]
    R[net] = {k: [d[k] for d in n] for k in ["Q", "Q_degree_preserving", "Q_permutation"]}
    rm = [d["rmt"] for d in n]
    R[net].update(n_eig=[d["n_eig_above_MP"] for d in rm], var_global=[d["share_var_global_mode"] for d in rm],
                  var_struct=[d["share_var_structured_modes"] for d in rm], Qrmt=[d["louvain_density10"]["Q_rmt"] for d in rm],
                  Qrmt_rand=[d["louvain_density10"]["Q_rmt_random_partition_mean"] for d in rm])
    print(net, {k: f(v) for k, v in R[net].items()})
print("paired trained>untrained Qrmt excess", sum((a-b) > (c-d) for a,b,c,d in zip(R['trained']['Qrmt'],R['trained']['Qrmt_rand'],R['untrained']['Qrmt'],R['untrained']['Qrmt_rand'])))
print("perm excess", f(np.array(R['trained']['Q'])-R['trained']['Q_permutation']), f(np.array(R['untrained']['Q'])-R['untrained']['Q_permutation']))
# modules
M = [m for x in F for m in x["module_ablation"]["modules"] if m["size"] >= 10]
print("n modules", len(M), "sizes", f([m["size"] for m in M], 1))
for mode in ["zero", "mean"]:
    o = np.array([m[mode]["overall_drop"] for m in M]); r = np.array([m[mode]["rand_overall_mean"] for m in M])
    mx = np.array([m[mode]["max_digit_drop"] for m in M]); rmx = np.array([m[mode]["rand_maxdigit_mean"] for m in M])
    sig = np.mean([m[mode]["overall_drop"] > m[mode]["rand_overall_p95"] for m in M])
    sigd = np.mean([m[mode]["max_digit_drop"] > m[mode]["rand_maxdigit_p95"] for m in M])
    print(mode, "overall", f(o*100,1), "rand", f(r*100,1), "| maxdigit", f(mx*100,1), "rand", f(rmx*100,1),
          f"| share>p95 overall {sig:.2f}, maxdigit {sigd:.2f}", "| share maxdigit>=80pp", np.mean(mx>=0.8).round(2))
# centrality control
fr = F[0]["centrality_control"]["fractions"]
for key in ["drops", "drops_mean_ablation"]:
    print(key)
    for k in ["coact_strength", "mean_activation", "weight_strength", "random"]:
        A = np.array([x["centrality_control"][key][k] for x in F]) * 100
        print(f"  {k:16s}", " | ".join(f"{int(fr[i]*100)}%: {f(A[:, i], 1)}" for i in range(len(fr))))
print("spearman strength~meanact", f([x["centrality_control"]["spearman_strength_vs_meanact"] for x in F], 2),
      "strength~weightstr", f([x["centrality_control"]["spearman_strength_vs_weightstrength"] for x in F], 2))
# backdoor clean graph
B = [x["backdoor_cleangraph"] for x in F]
best = [min(b["modules"], key=lambda m: m["asr"]) for b in B]
print("asr before", f([b["asr_before"] for b in B]))
print("best module per seed asr", [round(m["asr"], 2) for m in best], "clean", [round(m["clean"], 2) for m in best], "size", [m["size"] for m in best])
allm = [m for b in B for m in b["modules"] if m["size"] >= 10]
print("modules", len(allm), "asr<0.5:", sum(m["asr"] < 0.5 for m in allm), "asr<0.9:", sum(m["asr"] < 0.9 for m in allm),
      "mean asr", f([m["asr"] for m in allm]), "rand", f([m["rand_asr"] for m in allm]))
