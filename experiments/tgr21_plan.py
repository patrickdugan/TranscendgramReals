"""One masked task plan, with no fold assignments, fitted reference scores or calibration."""
from collections import Counter

from omega_bounds import require
from tgr13_ingest import canonical, digest
from tgr14 import schedule_summary
from tgr14_languages import dictionary
from tgr15_game import from_lengths
from tgr18_bounds import durations
from tgr18_search import Planner
from tgr20_schedule import assign


def build(rows, advance=2):
    require(all(r.credit is None for r in rows), "unmasked credit")
    words = dictionary(rows,family=True)
    keys = sorted(words)
    mid = from_lengths([len(words[k]) for k in keys],True)["z"]
    neutral = Planner(rows).plan(dict(zip(keys,mid)))
    summary = schedule_summary(neutral,rows)
    replay = [[i for i in wave if rows[i].replay] for wave in neutral]
    depth = durations(neutral,len(rows))
    size = Counter(r.root for r in rows if not r.replay)
    deferred = Counter(r.skill for i,r in enumerate(rows)
                       if not r.replay and size[r.root]==1 and depth[i]<3)
    skill = min(deferred,key=lambda k:(-deferred[k],k))
    priority = [depth[i]+advance*int(r.skill==skill) for i,r in enumerate(rows)]
    waves = assign(rows,[0]*len(rows),[priority],replay)
    return waves,dict(neutral=summary["ordered_sha256"],codebook=digest(canonical(words)),
                      replay=digest(canonical(replay)),deferred=dict(deferred),
                      skill=skill,advance=advance)
