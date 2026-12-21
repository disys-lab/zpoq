Patched dependencies for the zkVM guest (wired up in ../Cargo.toml):

- inventory 0.3.27 (upstream copy): `target_os = "zkvm"` added to the
  platforms that place constructors in `.init_array` (one line in src/lib.rs).
  The guest calls those constructors itself at start-up.
- tar 0.4.47 (upstream copy): every `target_family = "wasm"` cfg widened to
  `any(target_family = "wasm", target_os = "zkvm")`, so the portable code paths
  are used.
- filetime: a stub with the API tar uses; every setter returns Unsupported.

Upstream licences are kept in each folder.
