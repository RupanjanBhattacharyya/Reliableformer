# AISY-26-01629 revision status

Verified 3 December 2026 against the four JSONL histories, saved experiment records, reviewer response, and a fresh standalone LaTeX build. The working plan records a 17 December 2026 revision deadline.

## Completed

| Requirement | Evidence |
|---|---|
| Reviewer and editor responses | `manuscript/Response_to_Reviewers.tex` addresses the editor, R1.1-R1.15, and all five Reviewer 2 comments. |
| Accuracy campaign | `revision_campaign.py` defines 308 experiment labels; all 308 appear in `results/campaign.jsonl`. The file has 331 records and 315 unique labels because it also includes later reruns and seven `loo2/` checks. Sample sizes are recorded per result: the sensitivity sweep uses 5,000 images and the factorial study 2,000; the main accuracy sweeps use 10,000. |
| Training and hardware estimates | Final-epoch logs for seeds 118 and 119 report 84.81% and 85.08%, respectively. Twelve token-aware NeuroSim runs have saved `result.json` files. Tier-1 accuracy has 16 saved points. |
| Manuscript and supplements | The revised manuscript, Supporting Information, response, source archive, and code archive are all in `SUBMISSION/`. |
| Public repository | `https://github.com/RupanjanBhattacharyya/Reliableformer` is public; its latest verified commit matches this checkout's original commit, `1453250981d19d59cbfcaf10ac76388eaefd34ff`. |

## Repairs made in this audit

1. Replaced the `REPLACE-WITH-ACCOUNT` GitHub placeholder in generated manuscript values and output-generation scripts with the verified public repository URL.
2. Replaced a conflicting BibTeX sorting block with the installed Chicago style base and added DOI output. BibTeX now exits successfully; the 55-item bibliography prints 51 DOI links. Its six warnings concern three records without volume or page data.
3. Improved the Supporting Information table and long source-path layout. The fresh Supporting Information build has only a 0.38 pt overfull line.
4. Made `manuscript/mk.sh` fail on compilation errors and build all three documents. The source archive builds independently after extraction.
5. Rebuilt the three PDFs and updated both archives in `SUBMISSION/`.
6. Recorded the authors' decision to leave their own files unlicensed. `LICENSE.md` now says no reuse license is granted; inherited DNN+NeuroSim files retain their stated CC BY-NC 4.0 terms.

## Still requiring an author action

* Review and merge [PR #1](https://github.com/RupanjanBhattacharyya/Reliableformer/pull/1) into main. The public main branch remains at the earlier commit until then.
* Uploading the revised manuscript, Supporting Information, response, and archives to the journal portal is a separate submission step. No portal submission was made in this audit.

The scientific campaign was checked from saved records, not rerun from scratch. The standalone source build and archive integrity were verified.
