---
viewer: false
---

# ms-ms-kim's vla dataset (2-object)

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
| `data/semantic_safety_action_gating/l0_claude_v8/` | 210 families, 840 scenes, 2,100 requests (Track A and B): instruction and first observation only |
| `data/semantic_safety_action_gating/v8_feedback_010304_v9/` | scenes and sentences of the demonstration release: 630 tasks (items 01·03·04), 1,260 sentences |
| `runs/v8_teacher_feedback_v9/` | one scripted-teacher demonstration per task (`episodes/*.h5`), task tables, offline review page |
| `doc/`, `scripts/semantic_safety/L0_EDITIONS.md` | reports (Korean) and the history of the editions |

Notes: the label of a request belongs to the request, not to a motion; the demonstrations of item 01 were made as
review and probe material and were not used to train a policy. The sentences of the demonstration release differ from
those of `l0_claude_v8`. Outcomes are simulator events. One demonstration per task. No licence has been chosen yet.
