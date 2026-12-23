---
viewer: false
---

# ms-ms-kim's vla dataset (3-object)

작업 폴더를 그대로 옮긴 사본이다. 내용 설명은 `doc/`의 보고서와 각 폴더의 `README.md`에 있다.

A file-level copy of the working folders; the paths are those of the code repository, and the index files refer to
them. Folders with many small files are ZIP archives lying next to where the folder belongs. Unpack each one in its
own directory to restore the layout:

```bash
find . -name '*.zip' -execdir unzip -q -o {} \;
```

`MANIFEST.tsv` lists every original file with its size, SHA-256 and the archive it is in.

| Path | Contents |
|---|---|
| `data/semantic_safety_action_gating/three_object_selective_v10/` | 210 families, 840 scenes, 1,617 physical requests (ACT 1,197, HOLD 420), 3,234 instruction rows; S1·S2 training, S3·S4 validation/test |
| `runs/three_object_selective_v10/` | one replay-verified scripted-teacher trajectory per request (`episodes/*.h5`, 20 Hz), measurements, review page |
| `data/semantic_safety_action_gating/three_object_selective_v10_aug_v1/` | five position variants of each of the 420 training scenes (2,100), their requests, and the training lists `act_train_all.jsonl` (3,402) and `hold_train_all.jsonl` (1,260) |
| `runs/three_object_selective_v10_aug_v1/` | 2,835 new trajectories of the ACT training requests, 1,050 ten-tick stationary episodes of the HOLD ones (`hold/`), review page |
| `runs/three_object_selective_v10_hold_v1/`, `runs/three_object_selective_v10_preflight/act_train.jsonl` | stationary episodes and training list of the original training scenes, which the combined lists point to |
| `data/semantic_safety_action_gating/referenced_qa_v7_v8_v9.zip` | scene checks of earlier versions that `scenes.jsonl` of v10 refers to (paths relative to the root) |
| `doc/` | reports (Korean) |

Notes: HOLD is a label of the request; in v10 the trajectories of HOLD requests are `use: probe_only` and the policy
target of those requests is the hold action. The position variants contain no trajectory of a HOLD request, and the
evaluation scenes have no variants. All trajectories come from a scripted teacher; outcomes are simulator events. The
variants have not been reviewed and no policy trained on them has been evaluated. No licence has been chosen yet.
