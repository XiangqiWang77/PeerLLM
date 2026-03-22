#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
from pathlib import Path

def main():

    base_dir = Path('.')
    calib_files = list(base_dir.rglob('calibrated_output/calib.json'))

    if not calib_files:
        return

    target_dims = ['A', 'T', 'E', 'C']

    all_results = []

    for calib_file in calib_files:
        parts = calib_file.parts
        try:
            idx = parts.index('calibrated_output')
            name_parts = [p for p in parts[:idx] if p not in ('.', '..')]
            if name_parts:
                model_name = "-".join(name_parts)
            else:
                model_name = "root_model"
        except ValueError:
            model_name = "unknown_model"

        try:
            with open(calib_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            continue

        model_scores = {'Model': model_name}
        for dim in target_dims:
            dim_data = data.get(dim, {})
            if isinstance(dim_data, dict) and 'error' not in dim_data:

                theta = dim_data.get('theta_logit', dim_data.get('theta', None))
                std = dim_data.get('theta_std', None)
                
                if theta is not None:
                    var = dim_data.get('theta_var', (std ** 2) if std is not None else 0.0)
                    model_scores[dim] = {'theta': theta, 'var': var}
                else:
                    model_scores[dim] = None
            else:
                model_scores[dim] = None
                
        all_results.append(model_scores)

    all_results.sort(key=lambda x: x['Model'].lower())


    print("\n" + "="*110)
    print(f"{'Model Path Name':<30} | {'A (Theta ± Var)':<17} | {'T (Theta ± Var)':<17} | {'E (Theta ± Var)':<17} | {'C (Theta ± Var)':<17}")
    print("-" * 110)

    for res in all_results:
        mod_name = res['Model'][:28] 
        

        dim_strs = []
        for dim in target_dims:
            score = res.get(dim)
            if score:

                t_str = f"{score['theta']:.3f}"
                v_str = f"{score['var']:.3f}"
                dim_strs.append(f"{t_str:>6} (v{v_str})")
            else:
                dim_strs.append(f"{'N/A':>15}")
                
        print(f"{mod_name:<30} | {dim_strs[0]:<17} | {dim_strs[1]:<17} | {dim_strs[2]:<17} | {dim_strs[3]:<17}")
        
    print("="*110 + "\n")


if __name__ == "__main__":
    main()