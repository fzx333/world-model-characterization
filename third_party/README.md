# third_party

Upstream repositories, added as git submodules pinned to a specific commit.
Do not edit them in place; hook from `wmh/adapters/` or keep a diff in `../patches/`.

```bash
git submodule add <lingbot-world-repo-url>   third_party/lingbot-world
git submodule add <matrix-game-repo-url>     third_party/Matrix-Game
git submodule add <hy-world-1.5-repo-url>    third_party/HY-World
git submodule add <wbench-repo-url>          third_party/WBench
```

| dir            | model / tool       | pinned commit | notes |
|----------------|--------------------|---------------|-------|
| lingbot-world  | LingBot-World-Fast | TODO          |       |
| Matrix-Game    | Matrix-Game 2.0    | TODO          |       |
| HY-World       | HY-World 1.5       | TODO          |       |
| WBench         | WBench             | TODO          |       |
