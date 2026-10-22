# patches

Minimal diffs against `third_party/` repos, only when wrapping from an adapter
is not enough. Name them `<submodule>-<short-purpose>.patch` and apply with:

```bash
git -C third_party/<submodule> apply ../../patches/<submodule>-<purpose>.patch
```

Record every patch here with the reason it exists.
