# Production drift and integration requirements

The seven originally reported files are marked original. Further drift is recorded separately; hashes are observations, not a publication lock.

## src/lower/semantic_to_bytecode.rs (original)
Owner: Agent 3. Preserve current eval/module lowering; rebase template ToString sentinel lowering and Temporal constructor evaluation onto verified bytecode; keep verifier and guest evaluation order.
Captured live SHA-256: 0cd6d50962ba4a310ead6c8d7b82ed1929cb003e2f1c2411e3ea9387635d6c53
Observed live SHA-256: fc8f7dcee893a0094735d01c5e79241563973acf49ff652eb7cf0fa6673fcb76
Candidate SHA-256: 269c93e513393a47fcd8e46910b5b8f29156bcd01382c53b235e812b415f86e6

## src/reference/interpreter.rs (original)
Owner: Agent 2. Merge shared Temporal.Now, RegExp execution planning and Gregorian day-count imports; retain current reference built-ins and module fixes; remove duplication only with matched regression proof.
Captured live SHA-256: 0acd8323f65f1d191a53d2ac840cba66c60a4ccebf8a3632848e6dda77fadf5a
Observed live SHA-256: 20709124284896dee836ec7d382d82eb96aec5a3b4e7fe3f3f13227a0fa6c683
Candidate SHA-256: 127676aea4a7e85728e3249123ffa334d507510468d0b1465b229dd3efb8757a

## src/runtime/mod.rs (original)
Owner: Agent 2 + Agent 1. Register shared temporal_now and intl_datetime alongside all current runtime modules; avoid duplicate module declarations; agree RuntimeContext and public/crate visibility.
Captured live SHA-256: 3a4d4143516dc277f51bad6a5a18c347386b4fb0ff7922e40648547ffd6ef49f
Observed live SHA-256: b48fd8c7e1562ef9c72ddad8fe0ddbb6ac301b8ff1d75cd829068da32cfe0c5e
Candidate SHA-256: 8eb0dbe312bf4ca2f73a29f743b11da3cbcfb485ca977da4b962c4c02a17525a

## src/vm/ops_async.rs (original)
Owner: Agent 2 + Agent 3. Rebase Instant/Duration/Intl/RegExp continuations and actual receiver dispatch; retain proxy, typed-array, async and module paths; root/remap state values, preserve exact throw/completion propagation.
Captured live SHA-256: 9bb6554835ad56bb519bc54f6312bc060cfd160fb9f7d9273f40e1aa212436c7
Observed live SHA-256: b3f4a484e281066beeb0e7150210fdbc22de366be980e48ede9e4a831796a361
Candidate SHA-256: dca3c59513b5c1afd10cb48f20ecbe9d81f3b2483f29b15d848fc62c1e65ac3a

## src/vm/ops_calls.rs (original)
Owner: Agent 3. Keep current guest-call/eval/module handling; reconcile template ToString intrinsic dispatch and callback continuation return routing.
Captured live SHA-256: e4ff8f30095e39cbf7b6becf979c970bdb0c25dd97bc8a29b4265df5ecaf1078
Observed live SHA-256: 3c7e255ea085631a9d1ba7ff718bce0c43aeeaea8962eba1cca51e2a7c0b2641
Candidate SHA-256: bccc82a55e903ef0eb49b6a4af65846287db5b0df51c533945f369cddf09dd91

## src/vm/ops_classes.rs (original)
Owner: Agent 2 + Agent 3. Merge RegExp and Temporal prototypes, native constructors, subclass/newTarget handling, wrapper coercion and splice registration; retain latest async-generator, typed-array, Annex B and module behavior.
Captured live SHA-256: 23b9cca900ce6e15799ca69d02744352a3a526221ed9541ee7dbc93f9f550130
Observed live SHA-256: 1209f2bd7a9dc5b8d0235c478e43f33e736902ac2deca53ce994d91e02734734
Candidate SHA-256: ca796d3c3897d65c88da1142536d3719f651eafbc32d8f83aff48cc77e4a85ab

## src/vm/ops_objects.rs (original)
Owner: Agent 1 + Agent 2. Merge native static descriptors and brands into canonical property machinery, preserve current proxy/array/typed-array/namespace descriptor walks and property attributes; replace temporary storage only with stable slot/identity equivalence.
Captured live SHA-256: 01b0b06e051d28c1015ec3793da888530ef26c7bb185f53c235ff246381ca5a0
Observed live SHA-256: 0fb8d8ca4aa387a5864dd8e55ac6ab7f5a784aae3777f74df240abc6b48ce6e4
Candidate SHA-256: 1dc5f481448e1f46d3aae01ab3fb45d5f09f338c2d01ae5cc5e430b00d4e9a25

## src/reference/interpreter/regexp_getters.rs (additional)
Owner: Agent 2. Rebase flags_with and shared getter conversion on latest reference changes; preserve ordered reads, Unicode flags and exception semantics.
Captured live SHA-256: 3c0589a5a9deb844ec03c1eee15961db5851dd39f30b50d90c03cb00a8cb6754
Observed live SHA-256: 59f3e33036777f04ed76d75967be853a3e2f171c56d905789bbc03d77b9103e0
Candidate SHA-256: aac28ed6fac395afdf089c3ce8ed3fbb779fe750ddfc596338955c1fe49db49a

## src/vm/helpers.rs (additional)
Owner: Agent 1 + Agent 3. Rebase precise root scanning, native slot remapping/sweep and static-storage rooting with the latest GC and frame ownership. Preserve generational write barriers, weak slot lifetime and existing optimized allocation paths.
Captured live SHA-256: 92fc21adad632c3117c9e7d96a49ab67edef04858219cee08ed205dddb65c68e
Observed live SHA-256: 26d6fdcdbac073416131dbf434518a2fd17119166cf32e4ef09c34e3f4740477
Candidate SHA-256: 8d138d25616bf9fe422d1313062421b93527d623b2e9ff6c8d74aabe5b1c4572

## src/vm/interpreter.rs (additional)
Owner: Agent 3 + Agent 1. Rebase relational and constructor opcode dispatch, receiver selection and GC-rooted slot ownership; preserve current frame/module execution and fast paths.
Captured live SHA-256: 36070d5dc19f0bfb44560bb9ce9586c509b19239212432b405f2a3efdae5c244
Observed live SHA-256: 3f14c95e802904c6e644a700323ffb582f4d5aec9251ada95f6c9fee02fe91a9
Candidate SHA-256: b1b44c30b190f90dd38b94f109212fe0e4f93654cacdb47925e89da40d47b746

## src/vm/ops_arrays.rs (additional)
Owner: Agent 2. Own generic Array.splice migration; use guarded dense path only with descriptor/prototype/species guards and route effectful/exotic cases through canonical guest continuation; preserve existing array and typed-array changes.
Captured live SHA-256: 42805a9d60200dc5d786b0117eaf2ef118d6707a4814c2e2399eb2c525554a16
Observed live SHA-256: 81ea1fa5b9bb93c7efbe51c6e77046b54b18fc6d0fc5538802f33f207a019464
Candidate SHA-256: 8391eb04ef02f9d5d12ea4358250b5f39aac17931a200d8ce20452a3184bb7e9
