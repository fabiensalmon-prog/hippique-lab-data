"""Partie fictive « placé favoris » : 500 € au départ le 14/12/2026, règle figée le 19/11/2026.
Décision à H-2 avec les seules cotes relevées à H-2 ; mise = 2 % du capital du début de journée (arrondi à 0,50 €, mini 1 €) ;
réglée au rapport placé définitif PMU (non-partant : remboursé, la course est ignorée).
Usage : python3 analysis/partie_500.py live ../hippique-lab-odds/data sortie.html"""
import json, os, random, sys, html
from collections import defaultdict
from datetime import datetime, timezone, timedelta
L, O, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
START, CAP0, G, DL = "2026-12-14", 500.0, 0.8, 0.6
def place_probs(p, k, n=4000):
    nums = list(p); w = [[p[x] for x in nums], [p[x]**G for x in nums], [p[x]**DL for x in nums]]
    cnt = defaultdict(int); rnd = random.Random(7)
    for _ in range(n):
        left = list(range(len(nums)))
        for pos in range(k):
            ww = w[min(pos, 2)]; tot = sum(ww[i] for i in left); r = rnd.random()*tot; acc = 0
            for i in left:
                acc += ww[i]
                if acc >= r: break
            cnt[nums[i]] += 1; left.remove(i)
    return {x: cnt[x]/n for x in nums}
days, bets, cap = [], [], CAP0
for day in sorted(d for d in os.listdir(O) if d >= START):
    rp_path = f"{L}/{day}/results.json"
    res = json.load(open(rp_path)) if os.path.exists(rp_path) else None
    stake = max(1.0, round(cap*0.02*2)/2); dbets = []
    for f in sorted(os.listdir(f"{O}/{day}")):
        if not f.endswith(".jsonl"): continue
        rc = f[:-6]
        snaps = [json.loads(l) for l in open(f"{O}/{day}/{f}")]
        c = [s for s in snaps if s.get("SIMPLE_GAGNANT") and s.get("SIMPLE_PLACE") and s["avant_depart_s"] >= 75]
        if not c: continue
        s = min(c, key=lambda s: abs(s["avant_depart_s"] - 120))
        if s["avant_depart_s"] > 400: continue                      # pas de relevé proche du départ
        od = {x["numPmu"]: x["rapportDirect"] for x in s["SIMPLE_GAGNANT"]["rapportsParticipant"] if x.get("rapportDirect")}
        pl = {x["numPmu"]: x for x in s["SIMPLE_PLACE"]["rapportsParticipant"] if x.get("statut", "PARTANT") == "PARTANT"}
        if len(od) < 4: continue
        k = 3 if len(od) >= 8 else 2
        inv = {n: 1/v for n, v in od.items()}; t = sum(inv.values()); pp = place_probs({n: v/t for n, v in inv.items()}, k)
        key = [x for x in (res or {}) if x.endswith("_" + rc)]
        rr = res[key[0]] if key else None
        meet = key[0].split("_")[1] if key else ""
        for n, x in pl.items():
            m = x.get("minRapportProbable")
            if not m or n not in pp or not (1 <= m < 3) or pp[n]*m <= 1: continue
            b = dict(date=day, rc=rc, meeting=meet, num=n, horse=x.get("nom", ""), min_rapport=m, p_place=round(pp[n], 3),
                     odds_h2=od.get(n), stake=stake, status="EN ATTENTE", rapport=None, pnl=None)
            if rr is not None:
                rp = {int(a): v for a, v in (rr.get("rapport_place") or {}).items()}
                if n in (rr.get("non_partants") or []): b.update(status="REMBOURSÉ", pnl=0.0)
                elif rp:
                    got = rp.get(n, 0.0); b.update(status="PLACÉ" if got else "PERDU", rapport=got or None, pnl=round(stake*got - stake, 2))
            dbets.append(b)
    pnl = round(sum(b["pnl"] or 0 for b in dbets), 2); done = res is not None
    days.append(dict(date=day, start=round(cap, 2), n=len(dbets), pnl=pnl if done else None, end=round(cap + pnl, 2) if done else None))
    bets += dbets
    if done: cap += pnl
settled = [b for b in bets if b["pnl"] is not None and b["status"] != "REMBOURSÉ"]
summary = dict(capital=round(cap, 2), n=len(settled), won=sum(1 for b in settled if b["status"] == "PLACÉ"),
               staked=round(sum(b["stake"] for b in settled), 2), pnl=round(cap - CAP0, 2),
               pending=sum(1 for b in bets if b["pnl"] is None),
               updated=datetime.now(timezone(timedelta(hours=1))).strftime("%d/%m/%Y %H:%M"))
summary["roi"] = round(summary["pnl"]/summary["staked"], 4) if summary["staked"] else None
data = json.dumps(dict(summary=summary, days=days, bets=bets), ensure_ascii=False).replace("</", "<\\/")
tpl = open(os.path.join(os.path.dirname(__file__), "partie_500.html")).read()
open(OUT, "w").write(tpl.replace("__DATA__", data))
print(f"PARTIE 500 € : capital {summary['capital']:.2f} € ({summary['pnl']:+.2f} €) · {summary['n']} paris réglés, {summary['won']} placés"
      + (f", ROI {summary['roi']:+.1%}" if summary["roi"] is not None else "") + f" · {summary['pending']} en attente")
