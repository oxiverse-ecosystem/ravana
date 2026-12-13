# Stale branch archive (2026-12-13)

## What was cleaned up

The repo carried **400 local branches**. Everything merged during the knowledge-recovery
arc (PRs #708–#725) landed on `main`; the rest were leftovers from earlier attempts,
dating back to 2026-11-08.

| category | count | action |
|---|---|---|
| fully merged into `main` | 102 | deleted — content is in `main` |
| not merged, commits ahead of `main` | 297 | **tagged `archive/<branch>`**, then deleted |

**Zero commits were deleted.** Every one of the 297 stale tips is preserved as an annotated
tag ref, pushed to `origin`, and reachable by SHA:

```
$ git tag -l 'archive/*' | wc -l
297
$ git ls-remote --tags origin 'archive/*' | wc -l
297
```

The full list — branch, tip SHA, date — is in `scratch/stale_branches_manifest.txt`.

## Restoring one

```bash
# look at it without touching the working tree
git switch --detach archive/docs/boost-not-the-lever

# or resurrect it as a real branch
git branch docs/boost-not-the-lever archive/docs/boost-not-the-lever
```

## Why archive rather than delete

113 of those branches carried **363 commits whose patches were never applied to `main`**.
Several are failed experiments whose negative results are recorded in
`docs/investigations/`, and a few may still be worth revisiting. Deleting them would have
thrown away the only copy of that work; tagging keeps the branch list honest (it no longer
claims ~300 things are live) without destroying history.

## Recording history here rather than only in tags

Tags are easy to lose sight of. This file is the durable note: if the archive tags ever
disappear, the manifest lists what existed and the commits referenced remain in the object
database as long as the objects are packed.
