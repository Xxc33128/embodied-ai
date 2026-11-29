#!/usr/bin/env python3
"""Read-only extraction of per-request (per model round-trip) details for the DeepSeek V4.1
subagent20 batch (2026-09-15) from the local opencode session store.
Outputs: panda-deepseek-request-details.csv, panda-deepseek-session-map.csv, checks.json.
Usage: python3 extract_requests.py --db <opencode.db> --session-map <input.csv> --outdir <dir>
"""
import argparse, csv, json, re, sqlite3
from datetime import datetime, timezone

ap = argparse.ArgumentParser()
ap.add_argument("--db", required=True); ap.add_argument("--session-map", required=True); ap.add_argument("--outdir", required=True)
args = ap.parse_args()
con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
def iso(ms): return datetime.fromtimestamp(ms/1000, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + "%03dZ" % (ms % 1000)

COLS = ["trial","scene_seed","attempt","session_id","msg_index","message_id","policy_call","mailbox_ops",
        "request_created_ms","request_completed_ms","request_created_utc","request_completed_utc","duration_s",
        "first_output_wait_s","first_output_kind","thinking_stream_s","thinking_window_s","text_stream_s","text_window_s",
        "output_window_s","inter_output_gap_s","post_output_tail_s","times_complete","n_reasoning_parts","n_text_parts",
        "n_tool_parts","tools","tool_error","finish","flags","status_note","tokens_input_uncached","tokens_cache_read",
        "tokens_cache_write","tokens_input_total","tokens_output_visible","tokens_reasoning","tokens_output_total",
        "tokens_total","cost_estimate_usd","model_id","provider","variant"]

def opfmt(op):
    if op["op"] == "next":
        if op["res"] == "ok" and op["out_call"]: return "next->call%d" % op["out_call"]
        return "next[%s]" % op["res"]
    base = "submit#%s" % ("?" if op["call"] is None else op["call"])
    if op["res"] == "error": return base + "[error]"
    if op["res"] == "ok_tail": return base + ("[ok·tail]->call%d" % (op["call"] + 1) if op["call"] else "[ok·tail]")
    if op["res"] == "timeout": return base + "[timeout]"
    if op["res"] == "finished": return base + "[finished]"
    return base + ("->call%d" % op["out_call"] if op["out_call"] else "[ok]")

smap = list(csv.DictReader(open(args.session_map, encoding="utf-8")))
details, maps, checks = [], [], {"sessions": {}, "totals": {}, "anomalies": []}
T = {k: 0 for k in ("assistant_msgs","tokens_total","tokens_input_uncached","tokens_cache_read","tokens_cache_write",
    "tokens_output_visible","tokens_reasoning","submit_ok","submit_tail","submit_finished","submit_error","submit_timeout","submit_other",
    "msgs_with_call","msgs_without_call","reasoning_only_unknown","tool_error_msgs")}

for ent in smap:
    sid, trial, seed = ent["session_id"], int(ent["trial"]), int(ent["scene_seed"])
    pcalls = int(ent.get("policy_calls") or 0)
    srow = con.execute("select title, time_created, time_updated, model from session where id=?", (sid,)).fetchone()
    title, tc_s, tu_s, model_field = (srow + (None,))[:4] if srow else (None, None, None, None)
    try:
        mi = json.loads(model_field or "{}"); model_id, provider, variant = mi.get("id"), mi.get("providerID"), mi.get("variant")
    except Exception: model_id = provider = variant = None

    msgs = con.execute("select id, time_created, data from message where session_id=? order by time_created, id", (sid,)).fetchall()
    mo = []
    for mid, mtime, data in msgs:
        d = json.loads(data)
        parts = [json.loads(pd) for (pd,) in con.execute("select data from part where message_id=? order by time_created", (mid,))]
        mo.append({"id": mid, "tc": mtime, "d": d, "parts": parts})

    accepted, failed, timeouts = [], 0, 0
    for m in mo:
        if m["d"].get("role") != "assistant": continue
        ops = []
        for p in m["parts"]:
            if p.get("type") == "tool" and p.get("tool") == "bash":
                c = p.get("state", {}).get("input", {}).get("command", "")
                if "subagent_mailbox.py" not in c: continue
                op = "next" if re.search(r"\snext['\"]?\s*$", c) or c.rstrip().endswith("next") else ("submit" if "submit" in c else "?")
                cm = re.search(r"--call[=\s]+'?(\d+)", c)
                out = str(p.get("state", {}).get("output", ""))
                mo2 = re.search(r'\{"call":\s*(\d+),\s*"request"', out)
                if mo2: res = "ok"; oc = mo2
                elif "TRIAL_FINISHED" in out: res = "finished"; oc = None
                elif out.startswith("PENDING"): res = "timeout"; oc = None
                elif any(mk in out for mk in ("Traceback", "zsh:", "unrecognized arguments",
                        "usage: subagent_mailbox", "No matching pending request", "Response already submitted")):
                    res = "error"; oc = None
                elif "tail -c" in c: res = "ok_tail"; oc = None
                else: res = "other"; oc = None
                ops.append({"op": op, "call": int(cm.group(1)) if cm else None,
                            "out_call": int(oc.group(1)) if oc else None, "res": res, "raw_out": out[:700]})
                if op == "submit":
                    if res in ("ok", "finished", "ok_tail"): accepted.append(int(cm.group(1)) if cm else None)
                    elif res == "timeout": timeouts += 1
                    else: failed += 1
        m["mailbox"] = ops

    pending = None; ai = 0
    for m in mo:
        if m["d"].get("role") != "assistant": continue
        ai += 1
        assign = pending
        for op in m["mailbox"]:
            if op["op"] == "next":
                if op["res"] == "ok" and op["out_call"]: pending = op["out_call"]
                elif op["res"] == "finished": pending = None
            elif op["op"] == "submit":
                if op["res"] == "ok" and op["out_call"]: pending = op["out_call"]
                elif op["res"] == "ok_tail" and op["call"]: pending = op["call"] + 1
                elif op["res"] == "finished": pending = None
        if assign is None:
            for op in m["mailbox"]:
                if op["op"] == "next" and op["res"] == "ok" and op["out_call"]: assign = op["out_call"]; break

        d, parts = m["d"], m["parts"]
        tk = d.get("tokens") or {}; ca = tk.get("cache") or {}
        inp, out_t, rea = int(tk.get("input",0)), int(tk.get("output",0)), int(tk.get("reasoning",0))
        cr, cw = int(ca.get("read",0)), int(ca.get("write",0))
        tt = int(tk.get("total", inp+out_t+rea+cr+cw))
        rp = [p for p in parts if p.get("type") == "reasoning"]; tp = [p for p in parts if p.get("type") == "text"]
        tl = [p for p in parts if p.get("type") == "tool"]
        outp_all = sorted([p for p in parts if p.get("type") in ("reasoning","text") and (p.get("time") or {}).get("start") is not None],
                          key=lambda p: p["time"]["start"])
        outp = [p for p in outp_all if p["time"].get("end") is not None]
        times_complete = len(outp_all) == len(outp)
        def win(ps):
            qs = [p for p in ps if p["time"].get("end") is not None]
            return (min(p["time"]["start"] for p in qs), max(p["time"]["end"] for p in qs)) if qs else None
        def stream(ps):
            qs = [p for p in ps if p["time"].get("end") is not None]
            return sum((p["time"]["end"] - p["time"]["start"]) for p in qs) if qs else None
        f_start = outp_all[0]["time"]["start"] if outp_all else None
        l_end = outp[-1]["time"]["end"] if outp else None
        gaps = 0.0; prev_e = None
        for p in outp:
            if prev_e is not None: gaps += max(0, p["time"]["start"] - prev_e)
            prev_e = p["time"]["end"] if prev_e is None else max(prev_e, p["time"]["end"])
        cms, comp = m["tc"], (d.get("time") or {}).get("completed")
        t_err = any(p.get("type") == "tool" and (p.get("state") or {}).get("status") == "error" for p in parts)
        status = d.get("finish") or "none"
        flags = []
        if any(op["op"] == "submit" and op["res"] == "error" for op in m["mailbox"]): flags.append("submit_error")
        if any(op["op"] == "submit" and op["res"] == "ok_tail" for op in m["mailbox"]): flags.append("submit_output_trimmed_by_caller")
        if any(op["op"] == "submit" and op["res"] == "other" for op in m["mailbox"]): flags.append("submit_result_ambiguous")
        if any(op["op"] == "submit" and op["res"] == "timeout" for op in m["mailbox"]): flags.append("submit_timeout")
        if any(op["op"] == "submit" and op["res"] == "finished" for op in m["mailbox"]): flags.append("trial_finished")
        if t_err: flags.append("tool_error")
        note = ""
        if status == "unknown" and not tl and rp and not tp:
            flags.append("reasoning_only"); note = "reasoning-only response; usage recorded as 0; no tool call (client finish missing)"; T["reasoning_only_unknown"] += 1
        elif status == "stop":
            flags.append("post_trial_summary"); note = "final assistant message after trial finished"
        if t_err: note = (note + "; " if note else "") + "contains tool error"; T["tool_error_msgs"] += 1
        if "submit_error" in flags: note = (note + "; " if note else "") + "contains failed submit attempt (retried)"
        def s(v): return None if v is None else round(v/1000.0, 3)
        row = [trial, seed, ent["attempt"], sid, ai, m["id"], assign,
               "; ".join(opfmt(op) for op in m["mailbox"]),
               cms, comp, iso(cms), iso(comp) if comp else None, s(comp - cms) if comp else None,
               s(f_start - cms) if f_start else None, (outp_all[0]["type"] if outp_all else None),
               s(stream(rp)), (lambda w: s(w[1]-w[0]) if w else None)(win(rp)),
               s(stream(tp)), (lambda w: s(w[1]-w[0]) if w else None)(win(tp)),
               s(l_end - f_start) if (f_start and l_end) else None, s(gaps) if len(outp) > 1 else None,
               s(comp - l_end) if (comp and l_end) else None, int(times_complete),
               len(rp), len(tp), len(tl), ",".join(filter(None, (p.get("tool") for p in tl))) if tl else None,
               int(t_err), status, ";".join(flags), note,
               inp, cr, cw, inp + cr + cw, out_t, rea, out_t + rea, tt, d.get("cost"), model_id, provider, variant]
        details.append(row)
        T["assistant_msgs"] += 1
        for k, v in (("tokens_total",tt),("tokens_input_uncached",inp),("tokens_cache_read",cr),("tokens_cache_write",cw),
                     ("tokens_output_visible",out_t),("tokens_reasoning",rea)):
            T[k] += v
        if assign is None: T["msgs_without_call"] += 1
        else: T["msgs_with_call"] += 1

    n_oktail = sum(1 for m2 in mo for op in m2.get("mailbox", []) if op["op"] == "submit" and op["res"] == "ok_tail")
    n_other = sum(1 for m2 in mo for op in m2.get("mailbox", []) if op["op"] == "submit" and op["res"] == "other")
    n_plainok = len(accepted) - n_oktail - sum(1 for m2 in mo for op in m2.get("mailbox", []) if op["op"] == "submit" and op["res"] == "finished")
    T["submit_ok"] += n_plainok; T["submit_tail"] += n_oktail; T["submit_finished"] += sum(1 for m2 in mo for op in m2.get("mailbox", []) if op["op"] == "submit" and op["res"] == "finished")
    T["submit_error"] += failed; T["submit_timeout"] += timeouts; T["submit_other"] += n_other
    acc_set = sorted(set(x for x in accepted if x))
    checks["sessions"][str(trial)] = {"session_id": sid, "assistant_msgs": ai, "policy_calls": pcalls,
        "accepted_submits": len(accepted), "failed_submits": failed, "timeout_submits": timeouts,
        "accepted_set_ok": acc_set == list(range(1, pcalls + 1))}
    maps.append([trial, seed, ent["attempt"], sid, title, model_id, provider, variant,
                 iso(tc_s) if tc_s else None, iso(tu_s) if tu_s else None, pcalls, len(accepted), failed, timeouts, ent.get("note","")])

with open(f"{args.outdir}/panda-deepseek-request-details.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(COLS); w.writerows(details)
with open(f"{args.outdir}/panda-deepseek-session-map.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["trial","scene_seed","attempt","session_id","title","model_id","provider","variant",
        "session_created_utc","session_updated_utc","policy_calls","accepted_submits","failed_submits","timeout_submits","note"]); w.writerows(maps)
checks["others"] = [{"trial": r[0], "mailbox_ops": r[7], "note": r[30]} for r in details if "submit_result_ambiguous" in (r[29] or "")]
checks["totals"] = T
with open(f"{args.outdir}/checks.json", "w", encoding="utf-8") as f: json.dump(checks, f, ensure_ascii=False, indent=1)
print(json.dumps(T, indent=1))
bad = [k for k, v in checks["sessions"].items() if not v["accepted_set_ok"]]
print("sessions failing accepted_set_ok:", bad)
print("rows:", len(details))
