# sora_bridge（渲染器 A 的依赖容器）

`sora_bridge/` 是 `SunspotsReconstruct` 在运行中查找的格式桥接包。它原属于 `SunspotsReconstruct_DDPM`，为了让渲染器 A 单独也能找到 `sora_bridge`，这里保留了一份代码副本。

- `_find_sora_bridge()` 会优先使用本目录；
- 正式来源与前代 Sora 相关说明在 `../../99_support/sunspot-with-sora_RAW/`；
- 数据位置见 [`../../../01_dataset_guide/README.md`](../../../01_dataset_guide/README.md)。

更改桥接格式时，请同步修改渲染器 B 中的 `SunspotsReconstruct_DDPM/sora_bridge/`。
