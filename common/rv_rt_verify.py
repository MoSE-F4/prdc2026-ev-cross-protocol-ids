#!/usr/bin/env python3
# READ-ONLY verification of value rules RV01-04 and timing rules RT05, RT07
# on collected NORMAL data. Does not touch the collector.
# Data: OCPP MeterValues (CSMS log, timestamped) + MQTT everest/# round master
# (powermeter timestamped; ISO update_dc_present_values gets pseudo-ts from the
# nearest preceding powermeter message; v2g_messages 'id' is plaintext).
#
# Generalized from the original single-target version to support the
# multi-current sweep (scripts/collect.sh --current): --target-current /
# --target-voltage / --file let this be re-run per current bucket instead of
# only against the latest normal_*.log at the fixed 20A/400V default. RV03,
# RV04, RT05 and RT07 don't depend on the target current/voltage at all (they
# compare ISO vs OCPP, or check internal consistency), so they are valid
# as-is for every bucket; only RV01/RV02 (target-vs-OCPP) need the actual
# per-bucket target to mean anything. Called with no args, behavior is
# unchanged from the original (latest normal_*.log, target 20A/400V).
import argparse, json, glob, os, re
import pandas as pd
import sys  # noqa: E401
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="/root/data")
ap.add_argument("--file", default=None, help="round-master MQTT log to analyze (default: latest normal_*.log in --data-dir)")
ap.add_argument("--csms", default=None, help="CSMS log (default: <data-dir>/_csms.log)")
ap.add_argument("--target-current", type=float, default=20.0)
ap.add_argument("--target-voltage", type=float, default=400.0)
ap.add_argument("--interval", type=float, default=10.0, help="expected Sample.Periodic interval (s)")
ap.add_argument("--out", default=None)
args = ap.parse_args()

DATA = args.data_dir
CFG_TARGET_I = args.target_current
CFG_TARGET_V = args.target_voltage
CFG_INTERVAL = args.interval
buf = []
def p(*a):
    s = " ".join(str(x) for x in a); print(s); buf.append(s)

if args.file:
    mqf = args.file
else:
    rounds = sorted(glob.glob(DATA + "/normal_*.log"), key=os.path.getmtime)
    mqf = rounds[-1] if rounds else None
csms = args.csms or (DATA + "/_csms.log")
OUT = args.out or (os.path.join(results_dir("common"), "rv_rt_verify_%s.txt" % os.path.splitext(os.path.basename(mqf))[0]) if args.file
                    else os.path.join(results_dir("common"), "rv_rt_verify.txt"))

def ts(s): return pd.to_datetime(s, utc=True, errors="coerce")

# ---------- OCPP TransactionEvents ----------
def parse_te(line):
    i = line.find('"TransactionEvent",')
    if i < 0: return None
    pl = line[i+len('"TransactionEvent",'):].rstrip()
    if pl.endswith("]"): pl = pl[:-1]
    try: return json.loads(pl)
    except Exception: return None

ocpp_rows=[]; ended=[]
with open(csms, errors="replace") as f:
    for line in f:
        if '"TransactionEvent"' not in line: continue
        te=parse_te(line)
        if not te: continue
        et=te.get("eventType"); ti=te.get("transactionInfo",{})
        txid=ti.get("transactionId"); cs=ti.get("chargingState")
        if et=="Ended": ended.append({"ts":ts(te.get("timestamp")),"txid":txid})
        for mv in te.get("meterValue",[]):
            svs=mv.get("sampledValue",[]); ctx=svs[0].get("context") if svs else None
            row={"ts":ts(mv.get("timestamp")),"txid":txid,"event":et,"context":ctx,"cs":cs}
            for sv in svs: row[sv.get("measurand","?")]=sv.get("value")
            ocpp_rows.append(row)
ocpp=pd.DataFrame(ocpp_rows).dropna(subset=["ts"]).sort_values("ts").reset_index(drop=True)
ended=pd.DataFrame(ended).dropna(subset=["ts"])

# ---------- MQTT: powermeter (ts), ISO present (pseudo-ts), v2g ids ----------
# NOTE: this parsing is agnostic to whether the round master was captured with
# plain `-v` (topic payload) or `-F '%I %t %p'` (ts topic payload) - it only
# looks for topic substrings and the first '{' for the JSON payload, so a
# leading per-line timestamp doesn't change what's matched.
pm=[]; iso=[]; last=None; v2g=[]
if mqf:
    with open(mqf, errors="replace") as f:
        for line in f:
            if "interface_definitions" in line: continue
            if "/var/powermeter " in line:
                j=line.find("{")
                try:
                    d=json.loads(line[j:])["data"]["data"]; t=ts(d.get("timestamp")); last=t
                    pm.append({"ts":t,"pm_i":d["current_A"]["DC"],"pm_v":d["voltage_V"]["DC"],
                               "pm_p":d.get("power_W",{}).get("total"),"pm_e":d.get("energy_Wh_import",{}).get("total")})
                except Exception: pass
            elif "update_dc_present_values " in line and "/response/" not in line:
                j=line.find("{")
                try:
                    pv=json.loads(line[j:])["data"]["args"]["present_voltage_current"]
                    iso.append({"ts":last,"iso_i":pv.get("evse_present_current"),"iso_v":pv.get("evse_present_voltage")})
                except Exception: pass
            elif "/var/v2g_messages " in line:
                m=re.search(r'"id":"([A-Za-z]+)"', line)
                if m: v2g.append(m.group(1))
pm=pd.DataFrame(pm).dropna(subset=["ts"]).sort_values("ts").reset_index(drop=True)
iso=pd.DataFrame(iso).dropna(subset=["ts"]).sort_values("ts").reset_index(drop=True)

# round time window (for fair OCPP-Ended vs ISO-stop comparison)
win0,win1=(pm["ts"].min(),pm["ts"].max()) if len(pm) else (None,None)

# When --csms spans multiple sessions (e.g. one long-lived csms_ocpp201_v2.py
# serving 75 back-to-back sweep sessions with only ~10-15s gaps), narrow
# `ocpp`/`ended` down to just the txid whose events actually fall inside this
# session's own [win0,win1] window - a neighboring session's Ended event can
# otherwise land within a padded time-window margin and get miscounted here
# (RT07 false positive) or dilute RV01/RV02 with other sessions' currents.
if win0 is not None and args.file:
    in_window = ocpp[(ocpp["ts"] >= win0) & (ocpp["ts"] <= win1)]
    if len(in_window):
        session_txid = in_window["txid"].mode().iloc[0]
        ocpp = ocpp[ocpp["txid"] == session_txid].reset_index(drop=True)
        ended = ended[ended["txid"] == session_txid].reset_index(drop=True)

# ---------- as-of joins onto OCPP timeline ----------
tol=pd.Timedelta("3s")
m=ocpp
if len(iso): m=pd.merge_asof(m, iso, on="ts", direction="nearest", tolerance=tol)
if len(pm):  m=pd.merge_asof(m, pm,  on="ts", direction="nearest", tolerance=tol)

# steady charging subset
steady=m[(m["cs"]=="Charging")].copy() if "cs" in m else m.iloc[0:0]

def rate(mask_ok, mask_valid):
    n=int(mask_valid.sum()); ok=int((mask_ok & mask_valid).sum())
    return ok, n, (100.0*ok/n if n else float("nan"))

p("="*72)
p("EVIDS RV/RT rule verification (NORMAL data, read-only)")
p("round master :", mqf)
p("csms log     :", csms)
p("OCPP meter events: %d | powermeter rows: %d | ISO present rows: %d" % (len(ocpp), len(pm), len(iso)))
p("sessions (txid) with charging samples:", steady["txid"].nunique() if "txid" in steady else 0)
p("NOTE: ISO present values carry no MQTT timestamp -> pseudo-timestamped from the")
p("      nearest preceding powermeter message (~1s). RV01/RV02 use config target")
p("      %.0fA/%.0fV as EVTarget proxy (EXI not decoded)." % (CFG_TARGET_I,CFG_TARGET_V))
p("="*72)

# ---------- RV03: |ISO V - OCPP V|/OCPP <= 2% ----------
d=steady.dropna(subset=["Voltage","iso_v"]) if "Voltage" in steady and "iso_v" in steady else steady.iloc[0:0]
d=d[d["Voltage"]>10] if len(d) else d
pv=(d["iso_v"]-d["Voltage"]).abs()/d["Voltage"] if len(d) else pd.Series(dtype=float)
ok,n,r=rate(pv<=0.02, pd.Series(True,index=d.index))
p("\n[RV03] |EVSEPresentVoltage - OCPP Voltage| <= 2%%   samples=%d  compliance=%.1f%%" % (n,r))
if n: p("       example: ISO_V=%.1f OCPP_V=%.1f  median|Δ|=%.3f%%" % (d["iso_v"].iloc[len(d)//2], d["Voltage"].iloc[len(d)//2], 100*pv.median()))

# ---------- RV04: |ISO I - OCPP I|/OCPP <= 2% ----------
d=steady.dropna(subset=["Current.Import","iso_i"]) if "Current.Import" in steady and "iso_i" in steady else steady.iloc[0:0]
d=d[d["Current.Import"]>0.5] if len(d) else d
pv=(d["iso_i"]-d["Current.Import"]).abs()/d["Current.Import"] if len(d) else pd.Series(dtype=float)
ok,n,r=rate(pv<=0.02, pd.Series(True,index=d.index))
p("\n[RV04] |EVSEPresentCurrent - OCPP Current.Import| <= 2%%   samples=%d  compliance=%.1f%%" % (n,r))
if n: p("       example: ISO_I=%.2f OCPP_I=%.2f  median|Δ|=%.3f%%" % (d["iso_i"].iloc[len(d)//2], d["Current.Import"].iloc[len(d)//2], 100*pv.median()))

# ---------- RV01: |target current - OCPP Current| <= 10% of target ----------
d=steady.dropna(subset=["Current.Import"]) if "Current.Import" in steady else steady.iloc[0:0]
d=d[d["Current.Import"]>0.5] if len(d) else d
dev=(d["Current.Import"]-CFG_TARGET_I).abs() if len(d) else pd.Series(dtype=float)
ok,n,r=rate(dev<=0.10*CFG_TARGET_I, pd.Series(True,index=d.index))
p("\n[RV01] |EVTargetCurrent(~%.0fA approx) - OCPP Current| <= 10%%   samples=%d  compliance=%.1f%%" % (CFG_TARGET_I,n,r))
if n: p("       OCPP current median=%.2f A (target %.0f A) [APPROX: real EVTarget in EXI]" % (d["Current.Import"].median(),CFG_TARGET_I))

# ---------- RV02: |target voltage - OCPP Voltage| <= 5% of target ----------
d=steady.dropna(subset=["Voltage"]) if "Voltage" in steady else steady.iloc[0:0]
d=d[d["Voltage"]>10] if len(d) else d
dev=(d["Voltage"]-CFG_TARGET_V).abs() if len(d) else pd.Series(dtype=float)
ok,n,r=rate(dev<=0.05*CFG_TARGET_V, pd.Series(True,index=d.index))
p("\n[RV02] |EVTargetVoltage(~%.0fV approx) - OCPP Voltage| <= 5%%   samples=%d  compliance=%.1f%%" % (CFG_TARGET_V,n,r))
if n: p("       OCPP voltage median=%.1f V (target %.0f V) [APPROX: real EVTarget in EXI]" % (d["Voltage"].median(),CFG_TARGET_V))

# ---------- RT05: OCPP Sample.Periodic adjacent interval ~ CFG_INTERVAL +-5s ----------
per=ocpp[ocpp["context"]=="Sample.Periodic"].dropna(subset=["ts"]).copy() if "context" in ocpp else ocpp.iloc[0:0]
gaps=[]
for tx,g in per.groupby("txid"):
    tvals=g.sort_values("ts")["ts"]
    d=tvals.diff().dt.total_seconds().dropna()
    gaps.extend(d.tolist())
gaps=pd.Series(gaps)
in_win=gaps.between(CFG_INTERVAL-5, CFG_INTERVAL+5)
p("\n[RT05] OCPP Sample.Periodic interval in [%d,%d]s (config %.0fs)   intervals=%d  in-window=%.1f%%" % (CFG_INTERVAL-5,CFG_INTERVAL+5,CFG_INTERVAL,len(gaps),100*in_win.mean() if len(gaps) else float('nan')))
if len(gaps): p("       interval median=%.2fs  mean=%.2fs  p10=%.2f p90=%.2f" % (gaps.median(),gaps.mean(),gaps.quantile(.1),gaps.quantile(.9)))

# ---------- RT07: OCPP TransactionEvent Ended without ISO session stop ----------
n_stopreq=v2g.count("SessionStopReq"); n_pdreq=v2g.count("PowerDeliveryReq")
ended_win=ended
if win0 is not None and len(ended):
    ended_win=ended[(ended["ts"]>=win0-pd.Timedelta("30s")) & (ended["ts"]<=win1+pd.Timedelta("30s"))]
n_ended=len(ended_win)
rt07_viol=max(0, n_ended - n_stopreq)
p("\n[RT07] OCPP TransactionEvent Ended WITHOUT ISO stop (should be 0 on normal data)")
p("       OCPP Ended (in round window) = %d | ISO SessionStopReq = %d | ISO PowerDeliveryReq = %d" % (n_ended,n_stopreq,n_pdreq))
p("       lone-Ended (Ended not covered by an ISO SessionStopReq) = %d" % rt07_viol)

# ---------- verdict ----------
def verdict(r,thr): return "PASS" if (r==r and r>=thr) else "CHECK"
p("\n"+"="*72)
def comp(d,col_iso,col_ocpp,thr,cur=True):
    if col_iso not in d or col_ocpp not in d: return float('nan')
    d=d.dropna(subset=[col_ocpp,col_iso]); d=d[d[col_ocpp]>(0.5 if cur else 10)]
    if not len(d): return float('nan')
    pv=(d[col_iso]-d[col_ocpp]).abs()/d[col_ocpp]
    return 100.0*(pv<=thr).mean()
rv03=comp(steady,"iso_v","Voltage",0.02,False)
rv04=comp(steady,"iso_i","Current.Import",0.02,True)
def comp_t(d,col,target,thr,cur=True):
    if col not in d: return float('nan')
    d=d.dropna(subset=[col]); d=d[d[col]>(0.5 if cur else 10)]
    if not len(d): return float('nan')
    return 100.0*((d[col]-target).abs()<=thr*target).mean()
rv01=comp_t(steady,"Current.Import",CFG_TARGET_I,0.10,True)
rv02=comp_t(steady,"Voltage",CFG_TARGET_V,0.05,False)
rt05=100*in_win.mean() if len(gaps) else float('nan')
p("VERDICT (normal data expects high compliance / RT07=0):")
p("  RV03 present-voltage vs OCPP  : %.1f%%  %s" % (rv03, verdict(rv03,95)))
p("  RV04 present-current vs OCPP  : %.1f%%  %s" % (rv04, verdict(rv04,95)))
p("  RV01 target-current vs OCPP   : %.1f%%  %s (approx target %.0fA)" % (rv01, verdict(rv01,90), CFG_TARGET_I))
p("  RV02 target-voltage vs OCPP   : %.1f%%  %s (approx target %.0fV)" % (rv02, verdict(rv02,90), CFG_TARGET_V))
p("  RT05 periodic interval ~%.0fs   : %.1f%%  %s" % (CFG_INTERVAL, rt05, verdict(rt05,80)))
p("  RT07 forged-Ended violations  : %d  %s" % (rt07_viol, "PASS" if rt07_viol==0 else "FAIL"))
p("="*72)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT,"w").write("\n".join(buf)+"\n")
try: os.chown(OUT,1003,1003)
except Exception: pass
print("\n[saved]", OUT)
