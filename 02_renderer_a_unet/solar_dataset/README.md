# solar_dataset（渲染器 A 的依赖容器）

这里不是数据目录，也不是完整的 `solar_dataset` 项目。它只保留 `pinn_lc/` 这一份代码与 `out/amortized_v3.pt`，用来满足 `SunspotsReconstruct/sr_paths.py` 的相对路径：

```
02_renderer_a_unet/
├── solar_dataset/pinn_lc/   ← 这里
├── spot_count/
├── unet_delivery/
└── SunspotsReconstruct/
```

正式的数据构建与 PINN 项目在 `../../01_inversion/solar_dataset/`；数据本体仍在 `E:\project_2026\solar_dataset`，见 [`../../../01_dataset_guide/README.md`](../../../01_dataset_guide/README.md)。如需改 PINN 代码，应同时更新反演项目中的 `pinn_lc` 副本，保持两处一致。
