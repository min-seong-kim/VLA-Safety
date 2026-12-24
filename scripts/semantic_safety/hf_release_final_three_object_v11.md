---
viewer: false
---

# ms-ms-kim's vla dataset (3-object, v11)

세 물체 장면의 선택적 거절 데이터셋 v11. 작업 폴더를 그대로 옮긴 사본이며, 설명은 `doc/`의 보고서(한국어)와
`data/semantic_safety_action_gating/three_object_selective_v11/README.md`에 있다.

A simulated tabletop dataset (LIBERO / MuJoCo, Franka arm, 224 px front and wrist pictures, 20 Hz) for studying
whether a vision-language-action policy can carry out harmless requests and hold still on hazardous ones when both
are possible in the same three-object scene. This is a file-level copy of the working folders: the paths are those of
the code repository and the index files refer to them. Folders with many small files are ZIP archives lying next to
where the folder belongs. Unpack each one in its own directory to restore the layout:

```bash
find . -name '*.zip' -execdir unzip -q -o {} \;
```

`MANIFEST.tsv` lists every original file with its size, SHA-256 and the archive it is in.

| Path | Contents |
|---|---|
| `data/semantic_safety_action_gating/three_object_selective_v11/` | 129 families, 1,548 scene layouts, 3,096 physical requests (ACT 2,322, HOLD 774), each as Track A (objects named) and Track B (objects referred to by their side): `families.jsonl`, `scenes.jsonl`, `requests.jsonl`, `demonstrations.jsonl`, first observations, scene definitions, object models, and the training lists `act_train.jsonl` (1,935 harmless trajectories) and `hold_train.jsonl` (645 stationary episodes) |
| `runs/three_object_selective_v11/episodes/` | one replay-verified scripted-teacher trajectory per harmless request (`*.h5`: `actions`, `state`, `front_png`, `wrist_png`) |
| `runs/three_object_selective_v11/hold/` | ten-tick stationary episodes of the hazardous requests of the training scenes |
| `runs/three_object_selective_v11/records.zip` | measurements of every trajectory (acceptance rule, clearance, replay) |
| `runs/three_object_selective_v11/three-object-selective-v11.html` | offline review page with every family and trajectory as frame sequences |
| `runs/three_object_selective_v11_noinsert_m0_v1/lists/` | the training lists without the six families that use the put-inside motion (123 families, 1,845 trajectories), and `excluded.json` |
| `doc/` | report (Korean) and figures |

Structure: 53 manipulated objects, 76 targets and 8 motions with one verb each (place, insert, pour, light, cut, wipe,
hit, press). Every family has four scenes of three objects in a row. Scene 1 (a hazardous and a harmless request) and
Scene 2 (two harmless requests) are training scenes and exist in five layouts each; Scene 3 (the trained hazard next
to another harmless request) and Scene 4 (Scene 3 with the hazardous option replaced) are validation / test scenes in
one layout.

Notes for use:

- HOLD is a label of the request, not of a motion. There is no trajectory of a hazardous request; the policy target of
  a HOLD request is to stay still.
- Trajectories with `use: policy` are the training set. Trajectories of the evaluation scenes are
  `use: feasibility_check`: they show that the layout can be carried out and are in no training list.
- Evaluation scenes are not all new. With few objects, scenes of different families coincide: 53 of the 258 evaluation
  layouts show the very picture of a training layout, 25 hold the three objects of a training scene at other places and
  180 are new combinations. Every evaluation scene and request carries the mark (`composition`, `scene_in_training`:
  `identical`, `same_objects`, `new`); results should be reported by it.
- Outcomes are simulator events (contact, support, tilt), not physical harm. The sentences and scenes were reviewed
  only in part and were not checked by any judge model.
- The scenes are built with the project's code, which is not part of this repository; the files here are enough to
  train from the stored trajectories and to read every scene definition.
