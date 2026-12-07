import sys, collections
sys.path[:0] = ["analysis", "."]
import policy_table_merged as P
P.LC.set_clusters(); B = P.B; AT = P.ATYP
tags = {"fdb": "agentic-q3", "ego4d": "agentic-q3", "vsyn": "zs-q3-vsyn", "vsap": "zs-q3-vsap"}
for bed, t in tags.items():
    d = P.load(t, bed); ks = [k for k in d if k[0] in AT]
    v0 = next(iter(d.values())); 
    st = collections.Counter(d[k].get("state") for k in ks); n = len(ks)
    hasT = sum("A" in (d[k].get("state") or "") for k in ks)/n*100
    hasI = sum("I" in (d[k].get("state") or "") for k in ks)/n*100
    none = P.load(t + "-fxnone", bed); ai = P.load(t + "-fxAI", bed)
    acc = lambda x: B.agg(x, sorted(B.keys_of(x, AT)))["acc"]
    print(bed, "n", n, "acc", round(acc(d),1), "none", round(acc(none),1), "AI", round(acc(ai),1), f"T {hasT:.0f}% I {hasI:.0f}%", dict(st.most_common()), "keys", list(v0)[:8])
    print("   menu vs fxnone", B.paired(none, d, bed, AT), "| menu vs fxAI", B.paired(ai, d, bed, AT))
