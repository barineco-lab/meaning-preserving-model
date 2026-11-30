"""Summarize Stage 1A Candidate 1 (linear probes + norm/gradient diag) and Candidate 6 (bind 7550)."""
from __future__ import annotations

import json
import os

from . import run_models as RM


def print_summary() -> None:
    p_path = os.path.join(RM.REC_DIR, "candidate1_probes.json")
    data = json.load(open(p_path))

    for ds in ("bind_ref", "mid_ref"):
        print(f"\n==================== DATASET: {ds} ====================")
        first = next(iter(data.values()))["datasets"][ds]
        sb = first["surface_baseline"]
        print(
            "Surface baseline:",
            f"P2(ylat)={sb['P2_ylatest']['acc']:.3f}",
            f"P3(has_ev bal)={sb['P3_has_event']['bal_acc']:.3f}",
            f"P4(is_lat bal)={sb['P4_is_later']['bal_acc']:.3f}",
            f"P5(food_qp)={sb['P5_food_of_qp']['acc']:.3f}",
            f"P6(marked)={sb['P6_marked']['bal_acc']:.3f}",
        )

        print("\n--- P1: Within-sentence binding (EV obj -> same-sentence actor, 7-way, chance=0.143) ---")
        print(f"{'ckpt':18s} | {'a':>5s} {'g':>5s} {'h':>5s} {'c':>5s} {'ch':>5s} | {'g:s0':>5s} {'g:s1':>5s} {'g:s2+':>5s} | {'c:s0':>5s} {'c:s1':>5s} {'c:s2+':>5s}")
        for k, v in data.items():
            p1 = v["datasets"][ds]["probes"]["P1_within_sent_obj"]
            al = p1["all"]
            bs = p1["by_sent"]
            print(
                f"{k:18s} | {al['a']['acc']:5.3f} {al['g']['acc']:5.3f} {al['h']['acc']:5.3f} {al['c']['acc']:5.3f} {al['ch']['acc']:5.3f} | "
                f"{bs['sent0']['g']['acc']:5.3f} {bs['sent1']['g']['acc']:5.3f} {bs['sent2p']['g']['acc']:5.3f} | "
                f"{bs['sent0']['c']['acc']:5.3f} {bs['sent1']['c']['acc']:5.3f} {bs['sent2p']['c']['acc']:5.3f}"
            )

        print("\n--- P2: Cross-sentence food->actor at REFS/BELP period (7-way, chance=0.143) ---")
        print(f"{'ckpt':18s} | {'a':>5s} {'g':>5s} {'ag':>5s} {'h':>5s} {'c':>5s} {'ch':>5s} {'wg':>5s} {'wc':>5s}")
        for k, v in data.items():
            p2 = v["datasets"][ds]["probes"]["P2_refs_period_to_ylatest"]
            print(f"{k:18s} | " + " ".join(f"{p2[r]['acc']:5.3f}" for r in ("a", "g", "ag", "h", "c", "ch", "wg", "wc")))

        print("\n--- P3: Cross-sentence has_event(qp, F) at q_end (Layer N, binary bal_acc, chance=0.500) ---")
        print(f"{'ckpt':18s} | {'a':>5s} {'g':>5s} {'ag':>5s} {'h':>5s} {'c':>5s} {'ch':>5s} {'wg':>5s} {'wc':>5s} {'wg+wc':>5s}")
        for k, v in data.items():
            p3 = v["datasets"][ds]["probes"]["P3_q_end_has_event"]
            print(f"{k:18s} | " + " ".join(f"{p3[r]['bal_acc']:5.3f}" for r in ("a", "g", "ag", "h", "c", "ch", "wg", "wc", "wg_plus_wc")))

        print("\n--- P4: Cross-sentence is_later(qp, F) at q_end (Layer O, binary bal_acc, chance=0.500) ---")
        print(f"{'ckpt':18s} | {'a':>5s} {'g':>5s} {'ag':>5s} {'h':>5s} {'c':>5s} {'ch':>5s} {'wg':>5s} {'wc':>5s} {'wg+wc':>5s}")
        for k, v in data.items():
            p4 = v["datasets"][ds]["probes"]["P4_q_end_is_later"]
            print(f"{k:18s} | " + " ".join(f"{p4[r]['bal_acc']:5.3f}" for r in ("a", "g", "ag", "h", "c", "ch", "wg", "wc", "wg_plus_wc")))

        print("\n--- P5: Cross-sentence food_of(qp) at q_actor (BEFORE F appears! 6-way, chance=0.167) ---")
        print(f"{'ckpt':18s} | {'a':>5s} {'g':>5s} {'ag':>5s} {'h':>5s} {'c':>5s} {'ch':>5s}")
        for k, v in data.items():
            p5 = v["datasets"][ds]["probes"]["P5_q_actor_food_of_qp"]
            print(f"{k:18s} | " + " ".join(f"{p5[r]['acc']:5.3f}" for r in ("a", "g", "ag", "h", "c", "ch")))

        print("\n--- P6: Sanity (q_end -> marked) & Readout Norms W_G(g) vs W_C(ch) ---")
        print(f"{'ckpt':18s} | {'mk_g':>5s} {'mk_c':>5s} {'mk_ch':>5s} | {'|WG|q':>6s} {'|WC|q':>6s} {'WC/WG':>6s} {'cos_q':>6s} | {'g_ans':>6s} {'g_non':>6s} {'a/n':>6s} {'g_cos':>6s}")
        for k, v in data.items():
            p6 = v["datasets"][ds]["probes"]["P6_q_end_marked"]
            nm = v["datasets"][ds]["norms"]
            gd = v.get("gradient_diag_bind")
            gd_s = (
                f"{gd['grad_norm_answer']:6.3f} {gd['grad_norm_non_answer']:6.3f} {gd['answer_to_nonanswer_ratio']:6.3f} {gd['grad_cosine_ans_nonans']:6.3f}"
                if gd
                else "   -      -      -      -"
            )
            print(
                f"{k:18s} | {p6['g']['bal_acc']:5.3f} {p6['c']['bal_acc']:5.3f} {p6['ch']['bal_acc']:5.3f} | "
                f"{nm['wg_qend']:6.3f} {nm['wc_qend']:6.3f} {nm['wc_over_wg_qend']:6.3f} {nm['cos_wg_wc_qend']:6.3f} | {gd_s}"
            )


if __name__ == "__main__":
    print_summary()
