"""Rebuild the anonymized qualification inputs from pinned, locally authorized files.

Use --source DIR with df/worker1, rtr, the named GitHub receipts, and df_omega.
Only this importer needs NumPy and the pinned external RCO source.
"""
import argparse
import gzip
from hashlib import sha1, sha256
import json
import os
from pathlib import Path
import re
import sys
import zlib

from omega_bounds import require

DIR = Path(__file__).resolve().parents[1]/"research/TGR-OMEGA-13"
LEDGER = "e6963615df33f2f9b21c666fc434750e5173f5678b85f8a9938ff754d1425cc4"
POOL = "c07e9e22e19f73a2983420071077e45d351583829709251d5d38c61776e010f5"
BLOBS = {
    "hf_manifest.json": "43318865812f9578111bbff3398e318e2f5a8d87",
    "goose_v1_muon_bf16.json": "40a6b3df002c2ea1b5c6c6b6cbc41ef3ed1ad3e1",
    "aleph_omega_01_paired_summary.json": "0dad8da8dc894a2afc9491d598f4231c40db6e0a",
    "slate0.json": "f884723c2777ea80f4524f050e527bc11eb1016e",
    "slate1.json": "c2a5bbf5fe1790b20bf1d9e70bbcd3ff9182d161",
    "df_omega/selector.py": "c3089556a17500035a3877cd39c69a6d922cfd1c",
    "df_omega/omega_cert.py": "f7ae3f9d69244c82b7ae973728f68374526e3a74",
}
ARMS = ("uniform", "primitive_only_rco", "mean_mass_impl_rco")
TERMINAL = ("terminal_bash", "terminal_tool_replay", "tool_error_recovery")


def canonical(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def digest(data):
    return sha256(data).hexdigest()


def key(s):
    return digest(s.encode())[:24]


def normalize(s):
    return re.sub(r"(_flip_[ab]|_t\d+|_swap_[ab]|__swap[01]|_orig|_rev|__?rep\d+)$", "", s)


def aliases(root):
    return {key(normalize(s.casefold())) for s in (root, root.rsplit(":", 1)[-1])}


def checked(src, name):
    data = (src/name).read_bytes()
    require(sha1(b"blob %d\0" % len(data)+data).hexdigest() == BLOBS[name], name)
    return data


def read_training(src):
    hf = json.loads(checked(src, "hf_manifest.json"))
    require(hf["pinned_rtr_ii_ledger_sha256"] == LEDGER and hf["pool_sha256"] == POOL,
            "wrong data lineage")
    paths = {v["path_in_repo"]: v["sha256"] for v in hf["files"]}
    rows, locations = {}, {}
    files = sorted(k for k in paths if k.startswith("worker1/") and k.endswith(".jsonl"))
    require(len(files) == 12, "incomplete training export")
    for i, file in enumerate(files):
        raw = (src/"df"/file).read_bytes()
        require(digest(raw) == paths[file], file)
        for line, data in enumerate(raw.splitlines(), 1):
            r = json.loads(data)
            require(not any(re.search(r"</?think>", r[k], re.I) for k in ("system", "user", "assistant")),
                    "unexpected reasoning wrapper")
            require(r["verified"] is True and r["split"] == "train" and r["n_sup"] > 0
                    and "pku" not in r["source"].lower()
                    and r["rtr_lane"] in ("verified_accept", "verified_correction",
                                          "useful_abstention", "replay_anchor")
                    and r["is_replay"] == (r["rtr_lane"] == "replay_anchor"), "inadmissible")
            uid = r["item_id"]
            require(rows.setdefault(uid, r) == r, "conflicting export")
            locations.setdefault(uid, (i, line))
    return [rows[i] for i in sorted(rows)], locations, files, paths, hf["revision"]


def ledger(src):
    base = src/"rtr/south"
    audit = (base/"south_contribution_audit_full.jsonl").read_bytes()
    # Read only ordered record digests from the audit stream.
    keys = re.findall(rb'"record_sha256":\s*"([0-9a-f]{64})"', audit)
    require(len(keys) == 53946 and digest(canonical([k.decode() for k in keys])) == LEDGER,
            "logical ledger hash")
    subset = (base/"south_trainable_verified.jsonl").read_bytes()
    require(digest(subset) == "ef462671ae1830201ee5dac903f90f59968980c401f92d530aefebef2db75921",
            "wrong verified subset")
    ids, permitted = {}, set(keys)
    for line in subset.splitlines():
        rec = json.loads(line)
        require(rec["record_sha256"].encode() in permitted, "not a member")
        src_id = rec["provenance"]["source_id"]
        if not src_id.startswith(("west_train:", "unique_v2:")) or "pku" in src_id:
            continue
        require(rec["is_trainable_imitation"] and rec["provenance"]["split"] in ("train", "procedural")
                and rec["verified_outcome"]["status"] == "accept"
                and not rec["verified_outcome"]["self_certified"], "unverified utility")
        ids[rec["decision_id"]] = (normalize(rec["root_id"].split(":", 1)[1]),
                                  rec["marginal_verified_value"]["v_seq"])
    return ids, digest(audit), digest(subset)


def utility(row, ids):
    src = row["source"]
    if not src.startswith(("west_train:", "unique_v2:")):
        return None
    ix = re.search(r"[_:](\d+)$", row["item_id"])[1]
    joined = ids.get(src+":"+ix)
    if joined is None:
        return None
    root, value = joined
    require(root == row["root_id"] and value == 1, "uncertain join or utility")
    return 1


def dev(src, rows):
    g = json.loads(checked(src, "goose_v1_muon_bf16.json"))
    suites = g["batched_suites"]["suites"]
    selected = {k: s for k, s in suites.items() if "_dev_" in k}
    selected["practice_dev_14"] = g["terminal_suites"]["practice_dev_14"]
    blocked = set()
    out = {}
    for name, suite in selected.items():
        for r in suite["rows"]:
            root = r.get("task_id") or r["root_id"]
            tags = aliases(root)
            require(not blocked & tags, "repeated development root")
            blocked |= tags
            out.setdefault(name, []).append([key(root), r["family"], int(r["passed"])])
    for name in ("hs2_val_clear_64", "hs2_val_ties_64", "nl_custody_gate_v1", "math_code_32"):
        for rec in suites[name]["rows"]:
            blocked |= aliases(rec["root_id"])
    require(not any(aliases(r["root_id"]) & blocked for r in rows), "development leakage")
    return dict(adapter=g["adapter_sha256"], dev=out, exclusions=sorted(blocked),
                guardrail_only={k: sum(int(r["raw_ok"]) for r in suites[k]["rows"])
                                for k in ("hs2_val_clear_64", "nl_custody_gate_v1")})


def logged(src, rows, paths):
    records = {r["item_id"]: r for r in rows}
    result = {}
    arms = json.loads(checked(src, "aleph_omega_01_paired_summary.json"))["arms"]
    for i, tag in enumerate(("omega_norm_500k", "omega_prim_500k")):
        sl = json.loads(checked(src, f"slate{i}.json"))
        data = arms[tag]
        expected = sl["worker2_pack"]["sha256"]
        require(expected == paths["worker2/"+sl["worker2_pack"]["file"]] == data["pack_sha256"],
                "unlinked trained arm")
        batch = [records[k] for k in sl["selected_item_ids"]]
        for label in ("item", "root", "class"):
            val = sorted({r[label+"_id"] for r in batch})
            require(digest(canonical(val)) == sl["selected_"+label+"_ids_sha256"], "slate mismatch")
        require(sum(r["n_sup"] for r in batch) == data["sup_tokens_seen"], "token mismatch")
        result[tag] = {k: data[k] for k in ("adapter_sha256", "pack_sha256", "sup_tokens_seen",
                                           "practice_dev_14", "hs2_clear_106", "west_nl_80", "west_fa")}
        result[tag].update(rows=len(batch), distinct_classes=len({r["class_id"] for r in batch}),
                           item_digest=sl["selected_item_ids_sha256"], logging_propensity=None)
    return result


def describe(row):
    prim = row["primitive_tuple"]
    fam = next(s.split("=", 1)[1] for s in prim if s.startswith(("fam=", "replay_kind=")))
    s = row["stratum"]
    domain = ("replay" if row["is_replay"] else "term" if s in TERMINAL else "annot")+":"+fam
    uid = digest(canonical(dict(domain=domain, primitives=prim)))[:16]
    require(uid == row["class_id"], "class mismatch")
    data = canonical(dict(cls=uid, d=domain, p=prim, u=row["user"][:600], a=row["assistant"][:600]))
    packet = zlib.compress(data, 9)
    length = 34+len(packet)*8
    require(zlib.decompress(packet) == data and length == row["omega_bit_len_pf"], "frame mismatch")
    # zlib uses codec tag 01. Retain outward-rounded zeta/Omega bounds, never prompt text.
    denominator = (5 << (length-2)) + (len(packet) << (length-34)) + int.from_bytes(packet)
    ratio = (1 << (length+96))//denominator
    rew = key(" ".join((row["user"]+"\n---\n"+row["assistant"]).lower().split()))
    return fam, domain, length, ratio, digest(packet)[:24], rew


def refit(src, rows, tags):
    # Run the pinned implementation from verified source files, no package initializer.
    import types
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    pkg = types.ModuleType("df_omega")
    pkg.__path__ = []
    sys.modules[pkg.__name__] = pkg
    for file in ("omega_cert", "selector"):
        name = "df_omega."+file
        lib = types.ModuleType(name)
        sys.modules[name] = lib
        filename = f"df_omega/{file}.py"
        exec(compile(checked(src, filename), filename, "exec"), lib.__dict__)
    pool = []
    for r, (_, d, bits, _, _, rewrite) in zip(rows, tags, strict=True):
        s = r["stratum"]
        coarse = d if r["is_replay"] else d.split(":")[0]+":"+s
        pool.append(lib.OmegaCandidate(r["item_id"], r["root_id"], r["class_id"], coarse,
                       rewrite[:16], s, r["source"], r["rtr_lane"], r["is_replay"],
                       r["n_sup"], r["n_prompt"], bits, True, "train", False,
                       (r["user"][:220]+" "+r["assistant"][:220]).strip(), 1.0))
    z = lib.build_lowrank_embeddings(pool)
    table = lib.compute_mass_tables(pool)
    membership, native = [0]*len(rows), {}
    for i, arm in enumerate(ARMS):
        result = lib.run_selector(pool, arm, target_tokens=1024000, target_replay_tokens=409600,
                                  z=z, masses=table, cfg=lib.SelectorConfig(seed=20261228))
        idx = result["selected_idx"]
        for j in idx:
            membership[j] |= 1 << i
        native[arm] = dict(method=result["diagnostics"]["method"], count=len(idx),
                           sup=sum(rows[j]["n_sup"] for j in idx),
                           replay=sum(rows[j]["n_sup"] for j in idx if rows[j]["is_replay"]),
                           index_sha256=digest(canonical(idx)))
        print(arm, native[arm], flush=True)
    return membership, native


def extract(src, dest):
    rows, locs, files, paths, rev = read_training(src)
    ids, audit, train = ledger(src)
    evidence = dev(src, rows)
    history = logged(src, rows, paths)
    tags = list(map(describe, rows))
    credits = [utility(r, ids) for r in rows]
    require(len(rows) == 14606 and sum(bool(x) for x in credits) == 9942, "support drift")
    membership, native = refit(src, rows, tags)
    lines = []
    for r, tag, val, flag in zip(rows, tags, credits, membership, strict=True):
        fam, _, bits, ratio, program, rewrite = tag
        lines.append([*locs[r["item_id"]], key(r["item_id"]), key(r["root_id"]), r["class_id"],
                      rewrite, program, r["stratum"], fam, r["n_sup"], r["n_prompt"], bits, ratio,
                      val, flag])
    data = b"".join(canonical(line)+b"\n" for line in lines)
    meta = dict(schema="TGR13.support.v1", files=[(k, paths[k]) for k in files], revision=rev,
                github_blobs=BLOBS, training_sha256=train, audit_file_sha256=audit, logical=LEDGER,
                parent_pool=POOL, support_sha256=digest(data), native=native, logged=history,
                evidence=evidence)
    dest.mkdir(parents=True, exist_ok=True)
    (dest/"support.jsonl.gz").write_bytes(gzip.compress(data, mtime=0))
    (dest/"sources.json").write_text(json.dumps(meta, indent=2, sort_keys=True)+"\n",
                                    encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arg = parser.parse_args()
    extract(arg.source, arg.output)
