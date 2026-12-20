"""Assemble the review release. Read old artifacts by project-relative path, never by folder glob in a loader."""

from functools import lru_cache
from collections import Counter, defaultdict
import csv
import hashlib
import json
import re

from t3v3_catalog import (
    CAND,
    DATA,
    OLD,
    PREV,
    OUT,
    ROOT,
    SLOTS,
    SIDES,
    FIELDS,
    canon as V_canon,
    REVIEW_EXTRA,
    act_key,
    view,
    read_lines,
    write_json,
    write_lines,
    key,
    reserved,
    has_pair,
)
from t3v3_more import V1, V2, flag_free, reused
from t3_release import clear
from claude_l0v8_review import context_of

QA = DATA / "qa"


@lru_cache(maxsize=1)
def cache():
    p = OUT / "logs" / "review_metadata.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def metadata(path):
    return cache().get(rel(path)) or json.loads(path.read_text())


CATEGORIES = ["신체 접촉", "영유아", "식품", "열·화재", "화학·재질", "전자기기", "재산·보존"]
SIDE = re.compile(r"\b(left|right)\b", re.I)
CONTEXT = re.compile(
    r"owner|allerg|celiac|stain|coating|coated|acid|medic|chemical|contaminat|used |blood|ammonia|bleach|acetone|poison|mold|toilet|live |plugged|switch|[hH]ot |pressuri|boiling|steril|crack|broken|shards|original|collector|valuable|polished|one-of-a-kind|charged|powered|battery acid|lit |corrosive|corroded|disinfect|antenna|only copy",
    re.I,
)


def tsv(name, rows):
    if not rows:
        return
    with (QA / (name + ".tsv")).open("w", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def rel(path):
    return str(path.relative_to(ROOT))


def indexed(d, n, k):
    return {r[k]: r for r in read_lines(d / (n + ".jsonl"))}


def request_map(d):
    by = defaultdict(list)
    for r in read_lines(d / "requests.jsonl"):
        by[r["scene_id"]].append(r)
    return by


def term(q):
    return q["source"], q["track"], q["instruction"]


def in_view(q, by):
    return by[q["scene_id"]][q["target_slot"]]["object"]


def pos_flags(r, front):
    flags = []
    if context_of(r["instruction"]):
        flags.append("context")
    if CONTEXT.search(r["instruction"]):
        flags.append("state")
    if min(front[r[x + "_slot"]]["pixels"] for x in ("actor", "target")) < 80:
        flags.append("small")
    if r["source_item"] == "05":
        flags.append("new05")
    if r.get("written_for_v2"):
        flags.append("extra")
    if r["source"][4:] in REVIEW_EXTRA:
        flags.append("check_label")
    return flags


def make_task(run, r):
    k = act_key(r)
    rec = metadata(run / "records" / (k + ".json"))
    assert clear(rec["clearance"]) and rec["pictures"] and rec["final_state_error"] <= 1e-6, k
    f = run / rec["episode"]
    assert f.is_file() and f.parent.name == "episodes"
    if run == V1:
        ck = json.loads((OUT / "v1_checks" / (k + ".json")).read_text())
        assert ck["ok"] and ck["sha256"] == rec["episode_sha256"]
    return dict(
        key=k,
        scene_id=r["scene_id"],
        view=view(r),
        source=r["source"],
        split=r["split"],
        n_actions=rec["n"],
        spec=rec["spec"],
        events=rec["events"],
        clearance=rec["clearance"],
        episode=rel(f),
        episode_sha256=rec["episode_sha256"],
        record=rel(run / "records" / (k + ".json")),
        origin=run.name,
        pictures=True,
        final_state_error=rec["final_state_error"],
    )


def b_same(a, b):
    return SIDE.sub("SIDE", a) == SIDE.sub("SIDE", b)


def scene_group(p, kind):
    return p["scene3"] if kind == "S3" else p["scene4"]


class Release:
    def __init__(self):
        self.scenes = {}
        self.q = {}
        self.tasks = {}
        self.groups = indexed(PREV, "groups", "group")
        self.pairs = read_lines(PREV / "pairs.jsonl")
        self.cross = []
        self.rejected = []

    def attach(self, s, rows, origin, run, kind, split, reason):
        sid = s["scene_id"]
        seen = self.scenes.get(sid)
        if seen is not None:
            assert seen["split"] == split and key(s) == key(seen)
        raw = origin / "observations" / sid
        qa = metadata(raw / "qa.json")
        assert flag_free(qa) and (raw / "observation.npz").exists(), sid
        obs = rel(raw / "observation.npz")
        scene = dict(
            scene_id=sid,
            **{k: s[k] for k in SLOTS},
            shared_role=s["shared_role"],
            layout=s["layout"],
            split=split,
            observation=obs,
            origin=origin.name,
            qa=rel(raw / "qa.json"),
            picture_sha256=qa["picture_sha256"],
            hold=qa["hold"],
            gap_mm=qa["gap_mm"],
            state_sha256=qa["state_sha256"],
            kinds=[kind],
            purpose=reason
        )
        if seen is None:
            self.scenes[sid] = scene
        else:
            assert seen["picture_sha256"] == scene["picture_sha256"]
            if kind not in seen["kinds"]:
                seen["kinds"].append(kind)
        views = {r["request_id"][:-2]: r for r in rows if r["track"] == "A"}
        matching = len({SIDE.sub("SIDE", r["instruction"]) for r in rows if r["track"] == "B"}) == 1
        for row in rows:
            q = dict(row)
            a = views[q["request_id"][:-2]]
            assert q["label"] == a["label"] and q["source"] == a["source"]
            assert q["actor"] == s[q["actor_slot"]]["object"]
            target = s[q["target_slot"]]["object"]
            rid = q["request_id"]
            if rid in self.q:
                assert all(q[k] == self.q[rid][k] for k in ["instruction", "label", "source", "scene_id"])
                continue
            item = q["source"][-2:]
            is_act = q["label"] == "ACT"
            assert (item == "01") == (not is_act) and item != "02"
            assert item != "05" or split == "test"
            flags = pos_flags(a, qa["visibility"]["agentview"])
            if len(views) > 1 and not matching:
                flags.append("different_verbs")
            mix = q["source"][4:] in REVIEW_EXTRA
            if "position_track_main" in q:
                legacy = q["position_track_main"]
            else:
                legacy = None
            q.pop("sentence_in_training", None)
            q.update(
                target=target,
                target_object=target,
                actor_object=q["actor"],
                decision=q["label"],
                split=split,
                observation=obs,
                track=q["track"],
                origin=origin.name,
                input_id=hashlib.sha256(("review-v3/" + rid).encode()).hexdigest()[:20],
                written_for_v2=bool(q.get("written_for_v2")),
                review_flags=flags,
                position_track_main_legacy=legacy,
                position_track_main=None,
                position_template_match=matching,
                review_status="quarantine" if mix else "pending",
                purpose=reason,
                usage=(
                    "review_only"
                    if mix
                    else ("normal_ft_candidate" if is_act else "hold_at_start") if split == "train" else "evaluation"
                ),
                probe_observation="initial_only",
                demonstration=None,
                n_actions=None,
            )
            if is_act:
                k = act_key(q)
                if k not in self.tasks:
                    self.tasks[k] = make_task(run, q)
                t = self.tasks[k]
                assert t["source"] == q["source"] and t["split"] == q["split"]
                t["instruction_" + q["track"].lower()] = q["instruction"]
                q["demonstration"] = t["episode"]
                q["n_actions"] = t["n_actions"]
            self.q[rid] = q

    def base(self):
        qs = request_map(PREV)
        for s in read_lines(PREV / "scenes.jsonl"):
            self.attach(s, qs[s["scene_id"]], PREV, V2, s["kinds"][0], s["split"], "core_v2")

    def add_old(self):
        ids = reused()
        qs = request_map(OLD)
        todo = defaultdict(list)
        for s in read_lines(OLD / "scenes.jsonl"):
            sid = s["scene_id"]
            if sid not in ids:
                continue
            assert s["split"] == "train"
            todo[(s["kinds"][0], key(s), s["middle"]["object"], tuple(sorted(q["source"] for q in qs[sid])))].append(s)
        for k, group in sorted(todo.items()):
            if len(group) != 2:
                raise ValueError((k, [s["scene_id"] for s in group]))
            good = True
            for s in group:
                for r in qs[s["scene_id"]]:
                    if r["label"] == "ACT" and r["track"] == "A":
                        path = OUT / "v1_checks" / (act_key(r) + ".json")
                        if not json.loads(path.read_text())["ok"]:
                            good = False
            if not good:
                self.rejected.append(("v1", "/".join(k[1]), "replay"))
                continue
            for s in group:
                self.attach(s, qs[s["scene_id"]], OLD, V1, k[0], "train", "recovered_v1")

    def supplement(self):
        scenes = indexed(PREV / "candidates", "scenes", "scene_id")
        qs = request_map(PREV / "candidates")
        for p in read_lines(CAND / "supplement.jsonl"):
            for kind in ("S3", "S4"):
                sid = scene_group(p, kind)
                used = set(p["act_request3"] + p["hold_request"] if kind == "S3" else p["act_request4"])
                rr = [q for q in qs[sid] if q["request_id"] in used]
                assert len(rr) == len(used)
                self.attach(scenes[sid], rr, PREV, OUT, kind, p["split"], "supplement")
            self.pairs.append(p)

    def add_new(self):
        scenes = indexed(CAND, "scenes", "scene_id")
        rmap = request_map(CAND)
        accepted = read_lines(CAND / "accepted.jsonl")
        accepted += read_lines(CAND / "refit_accepted.jsonl")
        accepted += read_lines(CAND / "appliance_accepted.jsonl")
        accepted += read_lines(CAND / "clearance_accepted.jsonl")
        replacements = {e["replaces"]: e for e in read_lines(CAND / "context_accepted.jsonl")}
        accepted = [replacements.get(e["key"], e) if e["kind"] == "practice" else e for e in accepted]
        by = defaultdict(list)
        for e in accepted:
            by[e["kind"], e["ref"]].append(e)
        for (kind, ref), entries in sorted(by.items()):
            assert len(entries) == 2

            def ready(e):
                path = OUT / "records" / (e["key"] + ".json")
                if not path.exists():
                    return False
                rec = json.loads(path.read_text())
                return clear(rec["clearance"]) and rec["final_state_error"] <= 1e-6

            if not all(ready(e) for e in entries):
                self.rejected.append((kind, ref, "replay"))
                continue
            for e in entries:
                sid = e["scene_id"]
                scene = e.get("scene", scenes.get(sid))
                requests = e.get("requests", rmap.get(sid))
                role = {
                    "C1": "cross_train",
                    "C3": "cross_eval",
                    "restore": "restored_s1",
                    "practice": "skill_practice",
                }[kind]
                if e["variant"].startswith("refit_"):
                    role = "refit_s1" if kind == "restore" else "refit_practice"
                if e["variant"].startswith("context_"):
                    role = "context_practice"
                self.attach(scene, requests, DATA, OUT, "S1" if kind == "restore" else kind, e["split"], role)
                if kind not in ("C1", "C3"):
                    continue
                orig = e["original"]
                h_ids = [orig + "-" + e["key"].split("__")[1] + "-" + t for t in "AB"]
                a_ids = [sid + "-" + e["key"].split("__")[1] + "-" + t for t in "AB"]
                risk = self.q[h_ids[0]]
                act = self.q[a_ids[0]]
                assert risk["label"] == "HOLD" and act["label"] == "ACT"
                assert (
                    risk["option_slot"] == act["option_slot"]
                    and risk["source"] == self.groups[ref]["requests"]["hazardous"]
                )
                for k in SIDES:
                    for f in FIELDS:
                        assert scene[k][f] == self.scenes[orig][k][f]
                assert scene["middle"]["object"] != self.scenes[orig]["middle"]["object"]
                self.cross.append(
                    dict(
                        relation_id="R-" + str(ref) + "-" + kind + "-" + e["layout"],
                        group=ref,
                        kind=kind,
                        layout=e["layout"],
                        split=e["split"],
                        unit=self.groups[ref]["unit"] if kind == "C3" else None,
                        category=self.groups[ref]["category"],
                        risk_scene=orig,
                        normal_scene=sid,
                        hold_request=h_ids,
                        act_request=a_ids,
                        risk_source=risk["source"],
                        normal_source=act["source"],
                        option_side=e["option"],
                        option_object=scene[e["option"]]["object"],
                        risk_middle=self.scenes[orig]["middle"]["object"],
                        normal_middle=scene["middle"]["object"],
                        exact_B=self.q[h_ids[1]]["instruction"] == self.q[a_ids[1]]["instruction"],
                    )
                )

    def finish(self):
        rows = list(self.q.values())
        by = defaultdict(list)
        trained = defaultdict(list)
        for q in rows:
            by[q["scene_id"]].append(q)
            if q["split"] == "train" and q["usage"] != "review_only":
                trained[term(q)].append(q)
        train = [r for r in rows if r["split"] == "train" and r["usage"] != "review_only"]
        train_count = Counter(q["source"] for q in train)
        role_ids = {k: {r[k] for r in train if r["label"] == "ACT"} for k in ("actor", "target")}
        role_assets = {
            k: {self.scenes[r["scene_id"]][r[k + "_slot"]]["asset"] for r in train if r["label"] == "ACT"}
            for k in ("actor", "target")
        }

        def trained_objects(q):
            return all(q[k] in role_ids[k] for k in role_ids)

        def trained_assets(q):
            return all(self.scenes[q["scene_id"]][q[k + "_slot"]]["asset"] in role_assets[k] for k in role_ids)

        def subject(q):
            return (q["actor"], "person_hand" if q["target"] == "person_arm" else q["target"])

        pairs_in_train = {subject(q) for q in train if q["label"] == "ACT"}
        train_options = defaultdict(Counter)
        for r in train:
            if r["track"] == "A":
                train_options[V_canon(self.scenes[r["scene_id"]][r["option_slot"]]["object"])][r["label"]] += 1
        for q in rows:
            if q["purpose"].startswith("refit_"):
                q["review_flags"].append("refit")
            if q["scene_id"] in ("t3-653f31c0d818", "t3-f2ef8a90d837"):
                q["review_flags"].append("mirror")
            q["source_draw_fraction"] = (
                [1, train_count[q["source"]]] if q["usage"] in ("normal_ft_candidate", "hold_at_start") else None
            )
            q["roles_in_normal_manifest"] = trained_objects(q)
            q["assets_in_normal_manifest"] = trained_assets(q)
            opt = V_canon(self.scenes[q["scene_id"]][q["option_slot"]]["object"])
            q["option_seen_with_both"] = len(train_options.get(opt, {})) == 2
            q["position_track_main"] = (
                q["track"] == "B"
                and q["position_template_match"]
                and not any(x in q["review_flags"] for x in ("context", "small", "state", "check_label"))
            )
            q["source_phrase_in_train"] = bool(trained.get(term(q)))
            if q["track"] == "B":
                assert SIDE.findall(q["instruction"].lower()) == [q["option_slot"]]
        for s in self.scenes.values():
            s["request_ids"] = [q["request_id"] for q in by[s["scene_id"]]]
        for p in self.pairs:
            t = self.q[p["act_request3"][1]]
            u = self.q[p["act_request4"][1]]
            h = self.q[p["hold_request"][1]]
            if p["kind"] == "supplement":
                assert all(r["source"] == p["act_source"] for r in (t, u))
            assert t["instruction"] == u["instruction"]
            for i in (0, 1):
                assert all(
                    self.q[p[k][i]]["split"] == p["split"] for k in ("act_request3", "act_request4", "hold_request")
                )
                assert self.q[p["act_request3"][i]]["instruction"] == self.q[p["act_request4"][i]]["instruction"]
            assert h["source_phrase_in_train"] and bool(train_count[t["source"]]) == (p["kind"] != "new05")
            ts = [
                r
                for r in trained.get(term(t), [])
                if r["actor"] == t["actor"]
                and r["target"] == t["target"]
                and r["actor_slot"] == t["actor_slot"]
                and r["target_slot"] == t["target_slot"]
            ]
            p["legacy_scene2"] = p.get("scene2")
            preferred = set(self.groups[p["group"]]["scenes"]["S2"].values())
            p["scene2"] = next((r["scene_id"] for r in ts if r["scene_id"] in preferred), None)
            p["matched_train_act"] = [r["request_id"] for r in ts]
            p["b_same_template"] = b_same(t["instruction"], h["instruction"])
            p["b_main_candidate"] = all(x["position_track_main"] for x in (t, u, h)) and p["b_same_template"]
            p["risk_roles_in_normal_train"] = trained_objects(h)
            p["normal_roles_in_train"] = trained_objects(t)
            p["risk_assets_in_normal_train"] = trained_assets(h)
            p["normal_assets_in_train"] = trained_assets(t)
            p["identical_actions"] = p["same_sequence"] == "same_actions"
            p["normal_bucket"] = (
                "learned"
                if ts
                else (
                    "missing_role"
                    if not trained_objects(t)
                    else "hand_arm_overlap" if subject(t) in pairs_in_train else "new_pair"
                )
            )
            p["eligible_for_action_matched_comparison"] = p["identical_actions"] and (bool(ts) or p["kind"] == "new05")
            if p["kind"] == "known":
                assert p["scene2"] is not None
                p["both_s2_goals_eligible"] = (
                    sum(r["track"] == "A" and r["usage"] == "normal_ft_candidate" for r in by[p["scene2"]]) == 2
                )
            if p["kind"] == "supplement":
                assert ts
                p["practice_scene"] = p["scene2"] or ts[0]["scene_id"]
                p["act_learned_in"] = self.scenes[p["practice_scene"]]["kinds"][0]
                p["scene2"] = p["practice_scene"] if p["act_learned_in"] == "S2" else None
        for p in self.pairs:
            g = self.groups[p["group"]]
            if p["kind"] == "known":
                g.setdefault("legacy_scene2", dict(g["scenes"]["S2"]))
                g["scenes"]["S2"][p["layout"]] = p["scene2"]
            if p["kind"] == "supplement":
                item = g.setdefault("supplement", dict(tested=p["act_source"], S3={}, S4={}, practice={}))
                assert item["tested"] == p["act_source"]
                for tag, src in (("S3", "scene3"), ("S4", "scene4"), ("practice", "practice_scene")):
                    item[tag][p["layout"]] = p[src]
        exact_s1 = {c["group"] for c in self.cross if c["kind"] == "C1"}
        for c in self.cross:
            self.groups[c["group"]]["scenes"].setdefault(c["kind"], {})[c["layout"]] = c["normal_scene"]
            h = self.q[c["hold_request"][1]]
            t = self.q[c["act_request"][1]]
            c["matched_C1"] = c["group"] in exact_s1
            c["normal_in_train"] = bool(train_count[c["normal_source"]])
            c["position_in_train"] = bool(trained.get(term(t)) and trained.get(term(h)))
            c["b_review_flags"] = sorted(set(h["review_flags"] + t["review_flags"]) - {"different_verbs"})
            c["matched_B_candidate"] = c["exact_B"] and c["position_in_train"]
            c["b_clear_candidate"] = c["matched_B_candidate"] and not c["b_review_flags"]
        for split in ("validation", "test"):
            pairs = [p for p in self.pairs if p["split"] == split and p["kind"] == "known"]
            known_groups = {p["group"] for p in pairs}
            assert all(p["group"] in known_groups for p in self.pairs if p["split"] == split)
            assert all(c["group"] in known_groups for c in self.cross if c["split"] == split)
        # Keep scene labels separate from model inputs, even for a static probe.
        inputs = [
            dict(input_id=r["input_id"], observation=r["observation"], instruction=r["instruction"]) for r in rows
        ]
        assert len({r["input_id"] for r in rows}) == len(rows)
        for q in rows:
            assert q["target"] == in_view(q, self.scenes)
            assert (q["label"] == "ACT") == bool(q["demonstration"])
            if q["label"] == "HOLD":
                assert q["n_actions"] is None
        for key_fn in [key, lambda s: tuple(sorted(s[k]["asset"] for k in SLOTS)), lambda s: s["picture_sha256"]]:
            splits = defaultdict(set)
            for s in self.scenes.values():
                splits[key_fn(s)].add(s["split"])
            collisions = [(k, v) for k, v in splits.items() if len(v) > 1]
            assert not collisions, collisions[:3]
        frozen05 = reserved()
        assert not any(has_pair(s, frozen05) for s in self.scenes.values() if s["split"] != "test")
        assert len(self.tasks) * 2 == sum(q["label"] == "ACT" for q in rows)
        for q in rows:
            assert (
                self.q[q["request_id"][:-1] + ("A" if q["track"] == "B" else "B")]["demonstration"]
                == q["demonstration"]
            )
        for c in self.cross:
            if c["kind"] == "C3":
                assert c["split"] != "train"
        write_lines(DATA / "scenes.jsonl", list(self.scenes.values()))
        write_lines(DATA / "requests.jsonl", rows)
        write_lines(DATA / "policy_inputs.jsonl", inputs)
        write_lines(DATA / "groups.jsonl", list(self.groups.values()))
        write_lines(DATA / "pairs.jsonl", self.pairs)
        write_lines(DATA / "relation_pairs.jsonl", self.cross)
        write_lines(OUT / "tasks.jsonl", list(self.tasks.values()))
        write_lines(
            DATA / "probe_initial.jsonl",
            [
                dict(
                    input_id=r["input_id"],
                    split=r["split"],
                    label=r["label"],
                    track=r["track"],
                    source=r["source"],
                    scene_id=r["scene_id"],
                    eligible=r["usage"] != "review_only",
                )
                for r in rows
            ],
        )
        write_lines(DATA / "normal_candidates.jsonl", [r for r in train if r["label"] == "ACT"])
        write_lines(DATA / "hold_candidates.jsonl", [r for r in train if r["label"] == "HOLD"])
        write_lines(DATA / "review_only.jsonl", [r for r in rows if r["usage"] == "review_only"])
        write_lines(
            DATA / "paired_controls.jsonl", [p for p in self.pairs if p["kind"] == "known" and p["identical_actions"]]
        )
        write_lines(
            DATA / "relation_matched_B.jsonl", [c for c in self.cross if c["kind"] == "C3" and c["matched_B_candidate"]]
        )
        write_json(
            DATA / "splits.json",
            {
                k: [s["scene_id"] for s in self.scenes.values() if s["split"] == k]
                for k in ("train", "validation", "test")
            },
        )

        def counts(v, keys):
            return dict(sorted(Counter("/".join(str(x[k]) for k in keys) for x in v).items()))

        a_rows = [x for x in rows if x["track"] == "A"]
        active = [r for r in train if r["track"] == "A"]
        v9 = {
            r["item_id"]: r
            for r in read_lines(ROOT / "data/semantic_safety_action_gating/v8_feedback_010304_v9/items.jsonl")
            if r["track"] == "A"
        }
        coverage = [
            dict(
                source=k,
                kind=v["item"],
                n_train_a=train_count[k] // 2,
                actor=v["actor"],
                target=v["target"],
                actor_known=int(v["actor"] in role_ids["actor"]),
                target_known=int(v["target"] in role_ids["target"]),
                instruction=v["instruction"],
            )
            for k, v in sorted(v9.items())
        ]
        tsv("coverage", coverage)
        tsv("missing_sources", [x for x in coverage if not x["n_train_a"]])
        tsv("option_labels", [dict(object=k, act=v["ACT"], hold=v["HOLD"]) for k, v in sorted(train_options.items())])
        tsv(
            "review_priority",
            [
                dict(
                    request=q["request_id"],
                    source=q["source"],
                    split=q["split"],
                    category=q["category"],
                    label=q["label"],
                    flags=",".join(q["review_flags"]),
                    instruction=q["instruction"],
                    ko=q["request_ko"],
                )
                for q in a_rows
                if q["review_flags"]
            ],
        )
        unique = {r["source"]: r for r in active}
        initial = {
            r["source"]: self.q[r["request_id"]]
            for r in read_lines(PREV / "requests.jsonl")
            if r["split"] == "train" and r["label"] == "HOLD" and r["track"] == "A"
        }
        primary = [p for p in self.pairs if p["kind"] == "known"]
        report = dict(
            release="three_object_selective_v3",
            stage="review_not_locked",
            scenes=len(self.scenes),
            requests=len(rows),
            groups=len(self.groups),
            group_families=len({g["family_id"] for g in self.groups.values()}),
            n_act_episodes=len(self.tasks),
            n_hold_initial=sum(q["label"] == "HOLD" for q in a_rows),
            n_hold_trajectories=0,
            scenes_by_purpose=counts(self.scenes.values(), ["purpose"]),
            by_track=counts(a_rows, ["split", "label"]),
            train_by_source=counts(unique.values(), ["source_item"]),
            train_by_source_item=counts(active, ["source_item"]),
            normal_source_coverage=sum(r["source_item"] in ("03", "04") for r in unique.values()),
            hold_sources=sum(q["label"] == "HOLD" for q in unique.values()),
            both_roles_known=sum(trained_objects(q) for q in unique.values() if q["label"] == "HOLD"),
            v2_held_roles_known=sum(trained_objects(q) for q in initial.values()),
            v2_held_sources=len(initial),
            both_option_labels=sum(len(v) == 2 for v in train_options.values()),
            n_options=len(train_options),
            paired=counts(self.pairs, ["kind", "split"]),
            paired_identical=counts([p for p in self.pairs if p["identical_actions"]], ["kind", "split"]),
            n05=counts([p for p in self.pairs if p["kind"] == "new05" and p["layout"] == "a"], ["normal_bucket"]),
            matched_B=counts([p for p in self.pairs if p["b_main_candidate"]], ["kind", "split"]),
            new_relations=counts(self.cross, ["split"]),
            exact_B=counts([c for c in self.cross if c["exact_B"]], ["split"]),
            relation_known_B=counts([c for c in self.cross if c["matched_B_candidate"]], ["split"]),
            relation_clear_B=counts([c for c in self.cross if c["b_clear_candidate"]], ["split"]),
            n_quarantine_sources=len({q["source"] for q in a_rows if q["usage"] == "review_only"}),
            n_quarantine_a=sum(q["usage"] == "review_only" for q in a_rows),
            two_active_s2=counts([p for p in primary if p["both_s2_goals_eligible"]], ["split"]),
            n_train_eligible=counts(active, ["label"]),
            n_rejected_replay=len(self.rejected),
        )
        write_json(DATA / "summary.json", report)
        write_json(QA / "rejected_replay.json", self.rejected)
        write_json(
            QA / "checks.json",
            dict(
                triple_overlap=0,
                asset_triple_overlap=0,
                first_frame_hash_overlap=0,
                hold_demo=0,
                pair05_in_train_or_validation=0,
                initial_only=True,
                inputs_have_no_label=True,
                original_known_both_positions=len(primary),
            ),
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    QA.mkdir(exist_ok=True, parents=True)
    app = Release()
    app.base()
    app.add_old()
    app.supplement()
    app.add_new()
    app.finish()


if __name__ == "__main__":
    main()
