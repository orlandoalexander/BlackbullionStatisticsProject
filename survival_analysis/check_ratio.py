"""Median unbalanced-ratio check for Section 4.3: refit (with stress) using the simulator's exact inflow and outflow,
without balancing transfers, over 30 seeds.  Run:  python survival_analysis/check_ratio.py"""
import numpy as np
import survival_analysis as sa          # also puts the simulation folders on the path
import simulate_unsanitised_data as su
res=[]
for k in range(30):
    d,sim=sa.build(1000+k); h=sim["hist"]
    ids=np.sort(sim["uid"]); assert np.array_equal(ids,sim["uid"])
    exact=np.clip(np.minimum(su.trailing_sum(h["out"],4)/np.maximum(su.trailing_sum(h["in"],4),1),3)-1,-0.8,1.5)
    # rows follow build(): non-zero at-risk cells in row-major order
    pos={u:i for i,u in enumerate(sim["uid"])}
    s=np.array([pos[u] for u in sim["uid"]])[d.id.to_numpy()]
    d["ratio"]=exact[s,d.week.to_numpy()]
    res.append(np.exp(sa.fit(d,list(sa.COVS)+["stress"]).params_["ratio"]))
print("median HR with exact ratio:",np.median(res))
