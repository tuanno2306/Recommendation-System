# Ablation Study: Temporal Dynamics & Implicit Feedback

| Variant | Temporal Dynamics | Implicit Feedback | Val RMSE | Probe RMSE | Probe MAE | Δ Probe RMSE vs BiasedMF |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| 2. Biased MF | No | No | 0.8970 | **0.9288** | 0.7137 | +0.0000 |
| 3a. TimeMF (+Time) | Yes | No | 0.8926 | **0.9286** | 0.7142 | -0.0003 |
| 3b. SVD++ (+Implicit) | No | Yes | 0.8919 | **0.9236** | 0.7123 | -0.0052 |
| 3c. TimeSVD++ (Full) | Yes | Yes | 0.8926 | **0.9295** | 0.7161 | +0.0006 |
