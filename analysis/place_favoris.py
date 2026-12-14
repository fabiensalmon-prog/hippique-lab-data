"""Placé 'Dr Z' à H-2 : proba de place tirée des cotes gagnant H-2 (Harville corrigé gamma/delta, simulation),
EV(min) = P(place) x rapport placé minimum probable - 1. Pari 1 € si EV(min) > 0, réglé au rapport placé définitif."""
import json, os, random, sys
from collections import defaultdict
L = sys.argv[1] if len(sys.argv) > 1 else "live"; O = sys.argv[2] if len(sys.argv) > 2 else "../hippique-lab-odds/data"
G, DL = 0.8, 0.6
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
bets = []
for day in sorted(os.listdir(O)):
    try: res = json.load(open(f"{L}/{day}/results.json"))
    except FileNotFoundError: continue
    for f in sorted(os.listdir(f"{O}/{day}")):
        if not f.endswith(".jsonl"): continue
        rc = f[:-6]; key = [k for k in res if k.endswith("_" + rc)]
        if not key: continue
        rr = res[key[0]]; rp = {int(k): v for k, v in (rr.get("rapport_place") or {}).items()}
        if not rp or rr.get("dead_heat"): continue
        snaps = [json.loads(l) for l in open(f"{O}/{day}/{f}")]
        c = [s for s in snaps if s.get("SIMPLE_GAGNANT") and s.get("SIMPLE_PLACE") and s["avant_depart_s"] >= 75]
        if not c: continue
        s = min(c, key=lambda s: abs(s["avant_depart_s"] - 120))
        od = {x["numPmu"]: x["rapportDirect"] for x in s["SIMPLE_GAGNANT"]["rapportsParticipant"] if x.get("rapportDirect")}
        mn = {x["numPmu"]: x.get("minRapportProbable") for x in s["SIMPLE_PLACE"]["rapportsParticipant"] if x.get("statut", "PARTANT") == "PARTANT"}
        nr = set(rr.get("non_partants") or [])
        od = {k: v for k, v in od.items() if k not in nr}
        if len(od) < 4: continue
        k = 3 if len(od) >= 8 else 2
        if len(rp) != k: continue
        inv = {n: 1/v for n, v in od.items()}; t = sum(inv.values()); p = {n: v/t for n, v in inv.items()}
        pp = place_probs(p, k)
        for n, m in mn.items():
            if not m or n not in pp or n in nr: continue
            ev = pp[n]*m - 1
            if ev > 0: bets.append((day, rc, n, m, ev, rp.get(n, 0.0)))
def stat(b):
    if not b: return (0, None, 0)
    return (len(b), round(sum(x[5] for x in b)/len(b) - 1, 3), sum(1 for x in b if x[5] > 0))
fav = [b for b in bets if 1 <= b[3] < 3]
print("jours", sorted({b[0] for b in bets})[0], "->", sorted({b[0] for b in bets})[-1])
print("PLACÉ EV(min)>0 tous :", stat(bets))
print("FAVORIS (min 1-3) tous :", stat(fav))
for lo, hi in ((1, 2), (2, 3), (3, 5), (5, 10), (10, 999)):
    print(f"  min {lo}-{hi}", stat([b for b in bets if lo <= b[3] < hi]))
for a, z, lab in (("2026-11-09", "2026-11-19", "avant filtre (09→19/11)"), ("2026-11-20", "2026-11-29", "20→29/11"), ("2026-11-30", "2026-12-31", "30/11→")):
    print("FAVORIS", lab, stat([b for b in fav if a <= b[0] <= z]), "| tous", stat([b for b in bets if a <= b[0] <= z]))
for d in sorted({b[0] for b in fav}):
    print(" ", d, stat([b for b in fav if b[0] == d]))
# bootstrap par jour sur les favoris
import statistics
days = sorted({b[0] for b in fav}); rnd = random.Random(1); out = []
for _ in range(5000):
    smp = [b for d in (rnd.choice(days) for _ in days) for b in fav if b[0] == d]
    if smp: out.append(sum(x[5] for x in smp)/len(smp) - 1)
out.sort(); print("bootstrap jours ROI favoris : 5 %", round(out[250], 3), "médiane", round(out[2500], 3), "95 %", round(out[4750], 3), "P(ROI<0)", round(sum(1 for x in out if x < 0)/len(out), 3))

# Test hors échantillon (règle figée le 19/11/2026) : paris favoris à partir du 20/11
oos = [b for b in fav if b[0] >= "2026-11-20"]
n, roi, w = stat(oos)
print(f"HORS ECHANTILLON favoris depuis le 20/11 : {n} paris, ROI {roi:+.1%}, {w} placés")
if n >= 300:
    print("DECISION :", "CONTINUER (ROI >= +5 %)" if roi >= 0.05 else "ARRET (ROI < +5 %)")
else:
    print(f"DECISION : en cours ({300 - n} paris avant la décision)")
