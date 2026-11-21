import time, numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
rng=np.random.default_rng(0)
for name,n,d in [("milling",3800,8),("hydraulic",150,25),("chemical",500,104),("turbofan",2450,14),("pump",9400,16)]:
    X=rng.normal(size=(n,d)); sc=StandardScaler().fit(X); nn=NearestNeighbors(n_neighbors=5).fit(sc.transform(X))
    x=rng.normal(size=(1,d)); ts=[]
    for _ in range(300):
        t=time.perf_counter(); nn.kneighbors(sc.transform(x)); ts.append(time.perf_counter()-t)
    print(f"{name:10s} reference states={n:5d} features={d:3d}  median score time = {np.median(ts)*1000:.2f} ms")
