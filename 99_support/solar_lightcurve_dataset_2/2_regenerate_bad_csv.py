"""
重新生成 bad_files.csv，补充每条坏数据的剔除原因
"""
import sys, os, glob, importlib.util
import pandas as pd

# 导入 process_fits_files 中的函数
spec = importlib.util.spec_from_file_location("pff", r"f:\project_2026\solar_lightcurve_dataset_2\2_process_fits_files.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

base = r"f:\project_2026\solar_lightcurve_dataset_2"
out_dir = os.path.join(base, "02_falut_point_processed")

# 读取有效文件列表
valid_df = pd.read_csv(os.path.join(out_dir, 'valid_files.csv'))
valid_files = set(valid_df['filename'].tolist())

# 遍历所有源目录，找出坏文件并记录原因
bad_records = []
dirs = ['01_data', '02_data', '03_data', '04_data', '05_data']

for d in dirs:
    path = os.path.join(base, "01_raw_fits", d, "*.fits")
    for f in sorted(glob.glob(path)):
        fn = os.path.basename(f)
        if fn in valid_files:
            continue

        info = {'filepath': f, 'filename': fn}
        info = mod.read_fits_header(info)
        if info is None:
            bad_records.append({
                'filename': fn, 'filepath': f,
                'DATE-OBS': 'N/A', 'CADENCE': 'N/A', 'DSUN_OBS': 'N/A',
                'QUALITY': 'N/A', 'SATVALS': 'N/A', 'MISSVALS': 'N/A',
                'reason': '无法读取文件头'
            })
            continue

        # 运行头检查（不加载数据）
        is_valid, reason = mod.check_header(info)
        bad_records.append({
            'filename': fn,
            'filepath': f,
            'DATE-OBS': info.get('DATE-OBS', 'N/A'),
            'CADENCE':  info.get('CADENCE', 'N/A'),
            'DSUN_OBS': info.get('DSUN_OBS', 'N/A'),
            'QUALITY':  info.get('QUALITY', 'N/A'),
            'SATVALS':  info.get('SATVALS', 'N/A'),
            'MISSVALS': info.get('MISSVALS', 'N/A'),
            'reason':   reason,
        })

# 保存
bad_df = pd.DataFrame(bad_records)
bad_csv = os.path.join(out_dir, 'bad_files.csv')
bad_df.to_csv(bad_csv, index=False, encoding='utf-8-sig')
print(f"已保存: {bad_csv}")
print(f"坏文件总数: {len(bad_df)}")
print(f"\n剔除原因分布:")
for reason, cnt in bad_df['reason'].value_counts().items():
    print(f"  [{cnt:2d}] {reason}")
