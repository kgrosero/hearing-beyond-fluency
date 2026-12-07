"""FDB-Access test v2: rebalanced domains, unique fresh names, wider test pools.

    # GPU job (vLLM, same model as v1); --limit 20 = dry run of the first 20 candidate plans:
    python -m hbf.trainsets.llm_jobs --task fdb_access_test_v2 [--limit 20]
    python -m hbf.trainsets.fdb_access_v2 --plan        # CPU: the keep/drop/replace plan and the fresh-pool checks

v1 (manifests/source/fdb_access_test_v1.jsonl) stays as committed. v2 keeps as many v1 items as possible unchanged
(same item_id, text and reference) and adds new items, with new item_ids, only where needed:
* family A: exactly `quota.A[domain]` items per domain; an over-full domain keeps the subset that loses the fewest
  distinct values (greedy), an under-full one gets new plans on skeletons not yet in the test set;
* family B: health_care / mobility_home per `quota.B`, built the same way;
* names: every name token occurs once in the test set and nowhere (as a word) in FDB-v3, fdb_train_v1 or
  fdb_train_access_v1 (references and scripts); a kept item that breaks this is replaced by a new plan on the same
  skeleton. New names come from a fresh pool of first names and surnames (FRESH_FIRST / FRESH_LAST);
* other pools: new plans draw first from values not yet used in the test set, and from fresh test-only pools
  (side requests, neighborhoods, specialties, devices + issues, products) whose every entry is checked not to occur
  in the three other sets. Entries that fail the check are dropped and listed by --plan.
New scenarios go through the same generator, validation and similarity checks as v1 (hbf/trainsets/fdb_access.generate),
with the blocked phrases of FDB-v3 and of both train manifests, and the similarity corpus = both train manifests.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter

import yaml

from hbf.trainsets import fdb_access as A
from hbf.trainsets import fdb_train as F
from hbf.trainsets.common import DATA_DIR, REPO, output_path, write

CFG_PATH = REPO / "configs" / "data" / "fdb_access_test_v2.yaml"

FRESH_FIRST = """Adaeze Bongani Chiamaka Dagny Eluned Folasade Gaukhar Hinemoa Ifeoma Jarrah Kaveh Lanakila Mahala
Nalani Obiageli Parisa Qadira Rangi Sefa Tavita Ulani Vusi Wiremu Xiadani Yeshi Anwen Bjorg Caoimhe Dumisani Eitan
Fintan Gulnara Ioana Jovana Kalani Leilani Makoa Nkechi Oluwaseun Pania Rehana Sunniva Tenzin Uzoma Vaitiare Waleed
Xochitl Yaretzi Zuleika Aroha Bolat Cerys""".split()
FRESH_LAST = """Adeyemi Balogun Chukwu Dlamini Ekwueme Fonoti Gyamfi Hakimi Ilunga Jaramillo Kealoha Laszlo Mahlangu
Nwosu Okonkwo Pohatu Quispe Rakotomalala Sithole Tuilagi Vaipulu Wanjiru Xaba Yazdani Zhakupov Achebe Bakshi Dvorak
Eriksdottir Fakatava Gunawardena Huaman Jungwirth Kipchoge Lemalu Mwangi Ngata Ocampo Phiri Rautenbach Uribe Whetu
Abubakar Bekov Chaudhry Danjuma""".split()
FRESH = {
    "neighborhood": ["Quarry Hill", "Saltmarsh", "Tidewater", "Copperfield", "Wrenfield", "Marigold Heights",
                     "Sandpiper Cove", "Elderberry Row", "Harrowgate", "Bellhaven"],
    "specialty": ["hepatologist", "hematologist", "infectious disease specialist", "lymphedema therapist", "orthotist",
                  "prosthetist", "vestibular therapist", "neuropsychologist", "pelvic floor therapist",
                  "low vision specialist", "movement disorder specialist", "palliative care doctor"],
    "product": ["rocker knife", "plate guard", "bidet attachment", "bath transfer board", "zipper pull", "bed cane",
                "key turner", "nonslip stair treads", "folding reacher", "contoured seat cushion", "padded toilet seat",
                "wheelchair cup holder"],
}
FRESH_DEVICES = {
    "bariatric wheelchair": ["armrest won't lock", "seat belt buckle is broken"],
    "transfer board": ["surface is chipped", "grip strip came off"],
    "tilt-in-space wheelchair": ["tilt lever is jammed", "headrest keeps slipping"],
    "suction machine": ["no suction at all", "tubing keeps popping off"],
    "TENS unit": ["pads won't stick", "display flickers"],
    "van wheelchair lift": ["platform won't fold", "lift stops midway"],
    "speech generating device": ["touchscreen freezes", "voice output is garbled"],
    "bed alarm": ["false alarms at night", "sensor pad is cracked"],
    "pressure mattress pump": ["pump is very loud", "mattress keeps deflating"],
}
FRESH_UNSUPPORTED = {
    "travel_identity": ["add a checked bag", "buy a lounge pass", "change the seat to first class"],
    "finance_billing": ["close an old savings account", "set up a travel notice on the card",
                        "lower the interest rate"],
    "housing_location": ["negotiate the rent with the landlord", "set up internet at the new place"],
    "ecommerce_support": ["gift wrap the order", "leave a product review", "split the payment over two cards"],
    "health_care": ["write a sick note for work", "update their emergency contact"],
    "mobility_home": ["set up a medical alert pendant", "arrange a home safety inspection",
                      "sign them up for meal delivery"],
}


def load_cfg(path=CFG_PATH) -> dict:
    return yaml.safe_load(open(path))


# ----------------------------------------------------------------------------- the "occurs anywhere" corpus
class Corpus:
    """Normalised words / phrases of every reference value and script of FDB-v3, fdb_train_v1, fdb_train_access_v1."""

    def __init__(self, bench, recs: list[dict]):
        texts = []
        for s in bench["scenarios"]:
            texts += [t["user"] for t in s["dialogue"]] + [t["ai"] for t in s["dialogue"]]
            texts += [json.dumps(c["args"]) for c in s["expected_tool_calls"]]
            if s.get("state_rollback_details"):
                texts.append(json.dumps(s["state_rollback_details"]))
        for r in recs:
            texts += [r["text"], r["meta"].get("expected_intent") or "", json.dumps(r["reference"]),
                      json.dumps(r["meta"].get("state_rollback_details"))]
        self.blob = " " + " ".join(F.norm(t) for t in texts) + " "
        self.words = set(self.blob.split())

    def has_word(self, w: str) -> bool:
        return F.norm(w) in self.words

    def has_phrase(self, p: str) -> bool:
        return f" {F.norm(p)} " in self.blob


def fresh_pools(corpus: Corpus) -> tuple[dict, dict]:
    """Fresh pools with every entry that occurs anywhere in the three sets removed; and the removed entries."""
    removed = {}

    def keep(name, vals, test):
        removed[name] = [v for v in vals if test(v)]
        return [v for v in vals if not test(v)]

    pools = {
        "first": keep("first", FRESH_FIRST, corpus.has_word),
        "last": keep("last", FRESH_LAST, corpus.has_word),
        **{cls: keep(cls, vals, corpus.has_phrase) for cls, vals in FRESH.items()},
        "device": keep("device", list(FRESH_DEVICES), corpus.has_phrase),
        "unsupported": {d: keep(f"unsupported/{d}", v, corpus.has_phrase) for d, v in FRESH_UNSUPPORTED.items()},
    }
    pools["issue"] = {d: [i for i in FRESH_DEVICES[d] if not corpus.has_phrase(i)] for d in pools["device"]}
    pools["device"] = [d for d in pools["device"] if pools["issue"][d]]
    removed["issue"] = sorted({i for d, iss in FRESH_DEVICES.items() for i in iss if corpus.has_phrase(i)})
    return pools, {k: v for k, v in removed.items() if v}


# ----------------------------------------------------------------------------- partition + sampler for v2
class PartitionV2(A.Partition):
    """v1's partition, plus fresh test-only values (they occur in none of the three sets)."""

    def __init__(self, base: A.Partition, pools: dict):
        self.__dict__.update(base.__dict__)
        self.pools = pools
        self.fresh = {(cls, A.vkey(cls, v)) for cls in ("neighborhood", "specialty", "product", "device")
                      for v in pools[cls]}
        self.fresh |= {("issue", A.vkey("issue", i)) for iss in pools["issue"].values() for i in iss}
        self.fresh_tokens = {F.norm(t) for t in pools["first"] + pools["last"]}

    def ok(self, split, cls, v) -> bool:
        if split == "test" and cls == "name":
            toks = F.norm(v).split()
            if toks and all(t in self.fresh_tokens for t in toks):
                return True
        if split == "test" and cls is not None and (cls, A.vkey(cls, v)) in self.fresh:
            return True
        return super().ok(split, cls, v)


def make_sampler_cls(used: set, used_tokens: set, pools: dict):
    class SamplerV2(A.Sampler):
        """Prefers values not yet used in the test set (and fresh ones); names only from the fresh pool, every
        token used once in the whole test set."""

        def pick(self, cls, pool):
            pool = list(pool) + [v for v in pools.get(cls, []) if v not in pool] if cls in FRESH or cls == "device" \
                else pool
            cand = [v for v in pool if self.ok(cls, v)]
            if not cand:
                raise RuntimeError(f"empty pool {cls}")
            unused = [v for v in cand if (cls, A.vkey(cls, v)) not in used]
            fresh = [v for v in unused if (cls, A.vkey(cls, v)) in self.part.fresh]
            v = self.rng.choice(fresh or unused or cand)
            used.add((cls, A.vkey(cls, v)))
            return v

        def money(self, lo, hi, steps=(50, 25, 10, 5)):
            for st in steps:
                cand = [v for v in A.MONEY_UNIVERSE if lo <= v <= hi and v % st == 0 and self.ok("money", v)
                        and ("money", A.vkey("money", v)) not in used]
                if len(cand) >= 3:
                    v = self.rng.choice(cand)
                    used.add(("money", A.vkey("money", v)))
                    return v
            return super().money(lo, hi, steps)

        def name(self) -> str:
            f = [x for x in pools["first"] if F.norm(x) not in used_tokens]
            l = [x for x in pools["last"] if F.norm(x) not in used_tokens]
            v = f"{self.rng.choice(f)} {self.rng.choice(l)}"
            used_tokens.update(F.norm(v).split())
            return v

        def value(self, fn, key, ctx, family):
            if key == "issue":
                iss = pools["issue"].get(ctx["device_type"]) or A.DEVICES[ctx["device_type"]]
                return self.pick("issue", iss)
            if key == "device_type":
                return self.pick("device", list(A.DEVICES))
            return super().value(fn, key, ctx, family)

    return SamplerV2


# ----------------------------------------------------------------------------- the keep / replace plan
def rec_values(r: dict) -> set:
    plan = {"calls": r["reference"], "rollback": []}
    vals = {(cls, A.vkey(cls, v)) for cls, v, _ in A.plan_values(plan) if not A.vkey(cls, v).startswith("closed:")}
    rb = r["meta"].get("state_rollback_details")
    if rb:
        for k, v in rb["original_param"].items():
            fn = next((c["function"] for c in r["reference"] if k in c["args"]), r["reference"][0]["function"])
            cls = A.vclass(fn, k, next(c["args"] for c in r["reference"] if c["function"] == fn))
            if cls:
                vals.add((cls, A.vkey(cls, v)))
    if r["meta"].get("unsupported_request"):
        vals.add(("unsupported", r["meta"]["unsupported_request"]))
    return vals


def name_tokens(r: dict) -> list[str]:
    toks = []
    for c in r["reference"]:
        if "passenger_name" in c["args"]:
            toks += F.norm(c["args"]["passenger_name"]).split()
    rb = r["meta"].get("state_rollback_details") or {}
    if "passenger_name" in rb.get("original_param", {}):
        toks += F.norm(rb["original_param"]["passenger_name"]).split()
    return toks


def choose_kept(v1: list[dict], quota: dict, corpus: Corpus) -> tuple[list[dict], dict]:
    """-> kept v1 records, and {group: [skeleton ids of items to replace or add]} per (family, domain)."""
    groups = {}
    for r in v1:
        groups.setdefault((r["meta"]["scenario_family"], r["meta"]["domain"]), []).append(r)
    # names: first occurrence of every token keeps; a repeat, or a token found in the other sets, is replaced
    seen, bad_name = set(), set()
    for r in v1:
        toks = name_tokens(r)
        if any(t in seen or corpus.has_word(t) for t in toks):
            bad_name.add(r["item_id"])
        seen.update(toks)
    reasons = {i: "replaced: repeated or non-fresh name token" for i in bad_name}
    for r in v1:                 # self-correction must state the original before the corrected value's first mention
        rb = r["meta"].get("state_rollback_details")
        if not rb:
            continue
        rbl = [{"call": next(i for i, c in enumerate(r["reference"]) if k in c["args"]), "arg": k, "original": v,
                "corrected": rb["corrected_param"][k]} for k, v in rb["original_param"].items()]
        A.STRICT_ROLLBACK, old = True, A.STRICT_ROLLBACK
        errs = [e for e in A.script_errors(r["text"], {"calls": r["reference"], "rollback": rbl,
                                                       "skeleton": r["meta"]["skeleton_id"]}, []) if "order" in e]
        A.STRICT_ROLLBACK = old
        if errs:
            bad_name.add(r["item_id"])
            reasons[r["item_id"]] = "replaced: corrected value said before the original (strict self-correction order)"
    kept, need, why = [], {}, {}
    for (fam, dom), rs in groups.items():
        q = quota[fam][dom]
        cand = [r for r in rs if r["item_id"] not in bad_name]
        for r in rs:
            if r["item_id"] in bad_name:
                why[r["item_id"]] = reasons[r["item_id"]]
        while len(cand) > q:      # drop the item whose removal loses the fewest distinct values
            def loss(r):
                rest = set().union(*[rec_values(x) for x in cand if x is not r])
                diff = Counter(x["meta"]["difficulty"] for x in cand)
                return (len(rec_values(r) - rest), -diff[r["meta"]["difficulty"]], -int(r["item_id"][-4:]))
            r = min(cand, key=loss)
            cand.remove(r)
            why[r["item_id"]] = f"dropped: {dom} over quota {q}"
        kept += cand
        need[(fam, dom)] = q - len(cand)
    order = {r["item_id"]: i for i, r in enumerate(v1)}
    kept.sort(key=lambda r: order[r["item_id"]])
    return kept, need, why, bad_name


def new_plans(cfg, bench, part2, kept, need, bad_name, v1, pools) -> list[dict]:
    a_skels = F.skeletons(bench)
    used = set().union(*[rec_values(r) for r in kept])
    used_tokens = {t for r in kept for t in name_tokens(r)}
    S = make_sampler_cls(used, used_tokens, pools)
    in_test = Counter(r["meta"]["skeleton_id"] for r in kept)
    by_id = {r["item_id"]: r for r in v1}
    plans, idx = [], cfg["first_new_index"]
    rng0 = random.Random(f"{cfg['seed']}-v2")
    for (fam, dom), n in sorted(need.items()):
        if n <= 0:
            continue
        # replaced-name items keep their skeleton; the rest prefer skeletons not yet in the test set
        same = [by_id[i]["meta"]["skeleton_id"] for i in sorted(bad_name)
                if by_id[i]["meta"]["domain"] == dom and by_id[i]["meta"]["scenario_family"] == fam]
        pool = [s for s in (a_skels if fam == "A" else A.B_SKELETONS) if s["domain"] == dom]
        pref = cfg.get("prefer_skeletons", {}).get(dom, [])
        pool.sort(key=lambda s: (s["id"] not in pref, in_test[s["id"]], rng0.random()))
        chosen = (same + [s["id"] for s in pool if s["id"] not in same])[:n]
        for sid in chosen:
            sk = next(s for s in pool if s["id"] == sid)
            in_test[sid] += 1
            slot = []
            for v in range(cfg["candidates_per_slot"]):
                for t in range(20):
                    try:
                        p = A.make_plan(idx, sk, fam, "test", random.Random(f"{cfg['seed']}-v2-{idx}-{t}"), part2,
                                        a_skels, sampler_cls=S)
                        break
                    except RuntimeError:
                        continue
                if sk["unsupported"] or (fam == "A" and sk["id"] in F.UNSUPPORTED):
                    asks = pools["unsupported"].get(dom) or []
                    unused = [a for a in asks if ("unsupported", a) not in used]
                    p["unsupported"] = random.Random(f"ask-{idx}").choice(unused or asks)
                    used.add(("unsupported", p["unsupported"]))
                p["slot"] = (fam, dom, sid, len(plans))
                slot.append(p)
                idx += 1
            plans.append(slot)
    return plans


def setup(cfg):
    acfg = A.load_cfg()
    bench = F.load_bench(acfg)
    from hbf.common.schema import read_manifest
    v1_train = A.load_v1(acfg)
    train_access = read_manifest(REPO / cfg["train_access"])
    test_v1 = read_manifest(REPO / cfg["test_v1"])
    corpus = Corpus(bench, v1_train + train_access)
    pools, removed = fresh_pools(corpus)
    part2 = PartitionV2(A.make_partition(acfg, bench, v1_train), pools)
    kept, need, why, bad_name = choose_kept(test_v1, cfg["quota"], corpus)
    slots = new_plans(cfg, bench, part2, kept, need, bad_name, test_v1, pools)
    for slot in slots:
        for p in slot:
            e = A.schema_errors(p["calls"]) + A.value_errors(p, part2)
            assert not e, (p["item_id"], e)
    return dict(acfg=acfg, bench=bench, v1_train=v1_train, train_access=train_access, test_v1=test_v1,
                corpus=corpus, pools=pools, removed=removed, part=part2, kept=kept, need=need, why=why,
                bad_name=bad_name, slots=slots)


def record_phrases(recs: list[dict]) -> list:
    plans = []
    for r in recs:
        rb = r["meta"].get("state_rollback_details") or {}
        rbl = []
        for k, v in rb.get("original_param", {}).items():
            ci = next((i for i, c in enumerate(r["reference"]) if k in c["args"]), 0)
            rbl.append({"call": ci, "arg": k, "original": v, "corrected": None})
        plans.append({"calls": r["reference"], "rollback": rbl})
    return A.value_phrases(plans)


def run(cfg: dict, limit: int | None, base_url: str) -> dict:
    from openai import OpenAI
    st = setup(cfg)
    acfg = dict(st["acfg"], attempts=cfg["attempts"])
    plans = [p for slot in st["slots"] for p in slot]
    if limit:           # dry run: candidate 0 of every slot first, then candidate 1, ... (covers A and B slots)
        k = max(len(x) for x in st["slots"])
        plans = [slot[j] for j in range(k) for slot in st["slots"] if j < len(slot)][:limit]
    work = (DATA_DIR / "dryrun" / "fdb_access_test_v2") if limit else (DATA_DIR / "data_work" / "fdb_access_test_v2")
    work.mkdir(parents=True, exist_ok=True)
    client = OpenAI(base_url=base_url, api_key="local", timeout=600)
    A.STRICT_ROLLBACK = True
    ctx_text = " ".join(F.norm(c[0]) for c in A.CONTEXTS)
    phrases = F.test_blocklist(st["bench"])["phrases"] + [
        (p, lab) for p, lab in record_phrases(st["v1_train"] + st["train_access"])
        if not re.search(p, ctx_text)]          # e.g. "power wheelchair" (a train device) inside a context sentence
    corpus = [(r["item_id"], r["text"].lower()) for r in st["v1_train"] + st["train_access"]]
    done, summary = A.generate(client, acfg, plans, st["bench"], phrases, corpus, True, work, "test_v2")
    # first valid candidate per slot (slot order), no duplicate script
    seen = {F.norm(r["text"]) for r in st["kept"]}
    new, short = [], []
    for slot in st["slots"]:
        rec = None
        for p in slot:
            r = done.get((p["family"], p["idx"]))
            if r is not None and F.norm(r["text"]) not in seen:
                rec = r
                break
        if rec is None:
            short.append(slot[0]["slot"])
            continue
        seen.add(F.norm(rec["text"]))
        new.append(rec)
    if short and not limit:
        raise RuntimeError(f"slots without a valid scenario: {short}")
    fam_order = {"A": 0, "B": 1}
    out = sorted(st["kept"] + new, key=lambda r: (fam_order[r["meta"]["scenario_family"]],
                                                 r in new, st["kept"].index(r) if r in st["kept"] else new.index(r)))
    write(output_path("fdb_access_test", 2, limit), out if not limit else new, check_files=False)
    v1_ids = {r["item_id"] for r in st["test_v1"]}
    changed = {"new": [r["item_id"] for r in new],
               "removed_from_v1": sorted(v1_ids - {r["item_id"] for r in st["kept"]}),
               "why_removed": st["why"]}
    (work / "fdb_access_test_v2_changed.json").write_text(json.dumps(changed, indent=1))
    if not limit:
        (DATA_DIR / "data_work" / "fdb_access_test_v2_changed.txt").write_text(
            "# fdb_access_test_v2: new item_ids (need rendering / pictures); v1 items kept unchanged otherwise\n"
            + "\n".join(changed["new"]) + "\n# removed v1 item_ids (not in v2)\n"
            + "\n".join(changed["removed_from_v1"]) + "\n")
    summary.update(slots=len(st["slots"]), filled=len(new), short=short, kept=len(st["kept"]),
                   written=dict(Counter((r["meta"]["scenario_family"], r["meta"]["domain"]) for r in out)))
    summary["written"] = {f"{a}/{b}": n for (a, b), n in summary["written"].items()}
    (work / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true", help="print the keep/replace plan and fresh-pool checks (no LLM)")
    args = ap.parse_args(argv)
    if args.plan:
        st = setup(load_cfg())
        print("removed from fresh pools (occur in FDB-v3 / fdb_train_v1 / fdb_train_access_v1):",
              json.dumps(st["removed"]))
        print("fresh pool sizes:", {k: (len(v) if not isinstance(v, dict) else sum(map(len, v.values())))
                                    for k, v in st["pools"].items()})
        print("kept:", len(st["kept"]), dict(Counter((r["meta"]["scenario_family"], r["meta"]["domain"])
                                                     for r in st["kept"])))
        print("need:", {f"{a}/{b}": n for (a, b), n in st["need"].items()})
        print("removed v1 items:", json.dumps(st["why"], indent=0))
        for slot in st["slots"]:
            p = slot[0]
            print(p["slot"], [q["item_id"] for q in slot], json.dumps(p["calls"]), p["rollback"], p["unsupported"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
