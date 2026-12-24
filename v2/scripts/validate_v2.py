"""v2 Validation: controls, ceilings, OUTBOUND v2, ablations, shuffled controls (include_test=False)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from outbound.byte_accounting import measure_bytes
from outbound.arms.base import EpisodeOutcome, trace_signature
from v2.outbound_v2.data import V2Stream, build_v2_script, load_bank_marketing, load_wine_quality
from v2.outbound_v2.arms import V2Agent, fit_core_models


def bal_acc(outs: List[EpisodeOutcome]) -> float:
    p_tot = sum(1 for o in outs if o.y_true == 1)
    n_tot = sum(1 for o in outs if o.y_true == 0)
    tpr = sum(1 for o in outs if o.y_true == 1 and o.y_pred == 1) / max(1, p_tot)
    tnr = sum(1 for o in outs if o.y_true == 0 and o.y_pred == 0) / max(1, n_tot)
    return 50.0 * (tpr + tnr)


def main() -> None:
    t0 = time.perf_counter()
    proto = json.loads((ROOT / "v2" / "configs" / "protocol_v2.json").read_text(encoding="utf-8"))
    arms = proto["arms"]
    controls = proto["non_ceiling_controls"]
    byte_capped = set(proto["byte_capped_arms"])

    out = {}
    for dsn, loader in [("bank_marketing", lambda: load_bank_marketing(False)), ("wine_quality", lambda: load_wine_quality(False))]:
        ds = loader()
        core_ok = fit_core_models(ds, shuffled_labels=False, seed=42)
        core_sh = fit_core_models(ds, shuffled_labels=True, seed=42)
        print(f"\n=== {dsn} (train={len(ds.y_train)} pos={ds.y_train.mean():.3f} | val={len(ds.y_val)} pos={ds.y_val.mean():.3f} | bins={core_ok.tot_bins}, meta={len(ds.bin_meta_raw)}B) ===", flush=True)
        print("  top MI:", [(ds.feature_names[i], round(float(ds.train_mi[i]), 4)) for i in (-ds.train_mi).argsort()[:5]], flush=True)

        # Bytes & round-trip verification
        ag0 = V2Agent("outbound_v2", ds, core_ok)
        blob = ag0.export_deployed_bytes()
        ag1 = V2Agent("outbound_v2", ds, core_ok)
        ag1.load_deployed_bytes(blob)
        assert ag1.export_deployed_bytes() == blob, "Round-trip mismatch!"
        byte_map = {}
        for a in arms:
            ag = V2Agent(a, ds, core_sh if a == "shuffled_labels" else core_ok)
            bb = measure_bytes(ag)
            byte_map[a] = bb.to_dict()
            if a in byte_capped:
                assert bb.within_cap, f"{dsn} {a} over byte cap: {bb.total_deployed_bytes}"
        print(f"  outbound_v2 bytes: {byte_map['outbound_v2']['total_deployed_bytes']} B (all byte-capped arms <= 1024 B)", flush=True)

        ds_res: Dict[str, Dict[str, dict]] = {}
        probe: Dict[str, List[EpisodeOutcome]] = {a: [] for a in arms}
        for reg in proto["regimes"]:
            sc = build_v2_script(ds, reg, budget=3)
            st = V2Stream(ds.X_val, ds.y_val, ds.n_bins_per_feature, sc, seed=601)
            ds_res[reg] = {}
            for a in arms:
                ag = V2Agent(a, ds, core_sh if a == "shuffled_labels" else core_ok)
                outs = ag.run_stream(st, seed=601)
                ds_res[reg][a] = {
                    "acc_pp": round(100.0 * sum(o.correct for o in outs) / len(outs), 3),
                    "bal_pp": round(bal_acc(outs), 3),
                    "fb": round(sum(o.fell_back for o in outs) / len(outs), 3),
                    "qd": [int(x) for x in ag.q_draft],
                }
                if reg in ("C_nominal", "C_compound_shift", "C_untrusted_reliable"):
                    probe[a].extend(outs[:120])

            ob = ds_res[reg]["outbound_v2"]["acc_pp"]
            mp = ds_res[reg]["dropout_lr_mapper"]["acc_pp"]
            mr = ds_res[reg]["dropout_lr_mapper_recovery"]["acc_pp"]
            gi = ds_res[reg]["greedy_ig"]["acc_pp"]
            sp = ds_res[reg]["shuffled_posterior"]["acc_pp"]
            st_ = ds_res[reg]["shuffled_typing"]["acc_pp"]
            sl = ds_res[reg]["shuffled_labels"]["acc_pp"]
            fi = ds_res[reg]["ceiling_full_info"]["acc_pp"]
            hi = ds_res[reg]["ceiling_hindsight"]["acc_pp"]
            print(
                f"  {reg:20s} | OB={ob:6.2f}% (bal={ds_res[reg]['outbound_v2']['bal_pp']:5.1f} fb={ds_res[reg]['outbound_v2']['fb']:.2f} qd={ds_res[reg]['outbound_v2']['qd']}) "
                f"| map={mp:5.2f} mrec={mr:5.2f} gig={gi:5.2f} | shuf={sp:5.1f}/{st_:5.1f}/{sl:5.1f} | full={fi:5.2f} hind={hi:5.2f}",
                flush=True,
            )

        sigs = {a: trace_signature(probe[a]) for a in arms}
        dups = [(a, b) for i, a in enumerate(arms) for b in arms[i + 1:] if sigs[a] == sigs[b]]
        print(f"  arm-distinctness dups: {dups if dups else 'NONE (all 16 distinct)'}", flush=True)
        out[dsn] = {"bytes": byte_map, "results": ds_res, "dups": dups}

    out_dir = ROOT / "v2" / "results" / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "v2_validation.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nDone in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
