# Historical Input-Lock Provenance & Standalone Release Mapping

The JSON files `protocols/*_input_lock.json` preserve the exact pre-execution SHA-256 locks recorded in the development archive prior to running each experimental suite.

## 1. Relationship Between Historical Workspace Locks and This Standalone Release

- **36 / 36 Python source files (`*.py`)** in the shared 58-file workspace lock (`workspace_hashes` / `workspace_58_locks`) are shipped in this repository at their identical relative paths with **exact raw-byte SHA-256 parity** (`LF` line endings enforced via `.gitattributes`).
- **22 / 58 non-code historical stage artifacts** (`inventory.json`, `status.json`, `tests.xml`, `PROTOCOL.md`, `REPORT_zh.md`, and the unused 46.7 MB historical archive `research/projection_cost_contract_v1/model_payloads.npz`) belong to multi-gigabyte intermediate workspace run archives that are not required at runtime and are omitted from the public git repository.
- **Runner script adaptations (`scripts/*.py`)**: Relative to the historical runner locks (`script_sha256` / `aux_sha256`), the packaged runner scripts in `scripts/` replace development-archive directory layouts with self-contained repository paths (`checkpoints/actor_seed22/final_actor.pt`, `checkpoints/passage_gnn/8e2d2_4899.pt`, `protocols/pd_tuned_controller_protocol.json`) and invoke `scripts/release_runtime.py` when executing in a standalone clone.
- **Self-contained cryptographic lock (`protocols/RELEASE_MANIFEST.json`)**: Every Python module, frozen checkpoint (`actor_seed22` and `Passage-GNN`), formation library (`results/sota_reference_v1/cc_mdfp_library.json`), vendored simulator (`third_party/VMAS`), and protocol JSON shipped in this repository is locked by SHA-256 in `protocols/RELEASE_MANIFEST.json` and verified before and after every standalone simulation run.

## 2. Raw-Byte Verified Python Source Files from the 58-File Lock (36 / 36)

| Relative Path | Raw-Byte SHA-256 (Identical in Historical Lock & Release) |
|---|---|
| `research/B_native_restoration_baseline_v1/native_run.py` | `99f8afa859ac94247458f1c3870fcbeb83c0009da2fbc84250be21ae16edf618` |
| `research/cvar_new_scene_check_v1/run.py` | `ec8f6c0b31f28d7dd49e6cfdf3d6aa1bf76e65efb4b5f1de42f4789ef60e4733` |
| `research/exit_gated_task_reference_v1/adapter.py` | `8d55d1ad56061eddc7949dbc2b5ff1636670caf9c9a075f22b422c9a211a06e4` |
| `research/exit_gated_task_reference_v1/controller.py` | `f6d0389667e0cff2ee59a47cb82bcabd144e794e188d270b54be6ff127614466` |
| `research/exit_gated_task_reference_v1/cost.py` | `486af3caa3bc192ac85842df7420ffda60d420960c645d895dd5ffe95939a29e` |
| `research/exit_gated_task_reference_v1/gate.py` | `a209784a7bfecfa9622d783329c11d6bd7bce81485778e0f9c59100d50d80364` |
| `research/gradient_mpc_reference_v1/controller.py` | `5510176799cf705c9980943629a131a0be5a8ee4c6aab2dd4bc715193dafdd80` |
| `research/mission_clearance_reference_v1/run.py` | `1da63b7879e4138e189c3400bfb7d9d7d9a4f3931e69e26fce7aa45758f131c3` |
| `research/mission_external_reference_v1/design.py` | `1b1af2cdd9b5b6285f437c1749a4bb6a432626d73c1f53cdd5d54fea0a6c0972` |
| `research/mission_external_reference_v1/integration.py` | `5181f8978c772438fe8baf998db01c89ef236178fe00be2d3b8d284b2d773d63` |
| `research/mppi_execution_reference_v1/adapter.py` | `d980c9a0adf4ef1e4ffc642148d82802381c9a40c0e0bb17cbf22f79be3b5d98` |
| `research/mppi_execution_reference_v1/model.py` | `0ceed4f7a6d7b045e754f7a15289ca28a5a41cf35f9f2e258d59194cc97a9f61` |
| `research/mppi_open_calibration_v1/controller.py` | `538c0f739bb5ce7407150816143598a56f55441c0c79b9a6d6c476731529248c` |
| `research/native_24scene_mechanism_ablation_v1/analyse.py` | `304b2512680fbbd064deadc4f97b1199f08858eaaad8c1daffb67086b5da7ee6` |
| `research/native_24scene_mechanism_ablation_v1/common.py` | `0e04591ad085623fc83bd1c4d3ad3724cf1dbb446a3da8c47ac580f540edb580` |
| `research/native_24scene_mechanism_ablation_v1/driver.py` | `920e6313588f0f4a837a7b3e46f9af178a625ab646032c8c52aa0be227aa5267` |
| `research/native_24scene_mechanism_ablation_v1/finalize.py` | `9746ca34fa5bd4fcf9620839803d9b73bad558fb430cfc2fb98d4ebe77df429f` |
| `research/native_24scene_mechanism_ablation_v1/run.py` | `c45190ad61bbb89bca8a8f4d14059b90182e729e637636a92c1e8b289ff719ba` |
| `research/native_24scene_mechanism_ablation_v1/test_protocol.py` | `885ef594baec49c13cf4c6b78971e4ae84012c0bed4ad64b4fc7f2b5429efd20` |
| `research/native_admission_reference_v1/controller.py` | `6f0b915beb23a23d2099e86473286fb1f69f32ce30ce6493e7af9bb5fb543cf2` |
| `research/native_admission_reference_v1/integration/native_runner.py` | `43727abc483d70c24a5b5fa07151d42fc533d6d5126622a79f7b8fdb609b4713` |
| `research/native_headroom_batch_runtime_v1/analyse.py` | `cf4a537590b163bedc0b5a894ed74ee44b0c11892a99904c87b87e1054175c81` |
| `research/native_headroom_batch_runtime_v1/common.py` | `001ee9c8660514f68cd090b096a2ae87d2e170bc81024c366039a45179009ae8` |
| `research/native_headroom_batch_runtime_v1/driver.py` | `abada37a7bf3722f84d663a95215341c18778ffc88910c01e213e6f56dbd657d` |
| `research/native_headroom_batch_runtime_v1/recording.py` | `c4c64b892fea1b762059a16c9bb24296fad35dc879d296f5d5f255c152e6c916` |
| `research/native_headroom_batch_runtime_v1/run.py` | `0f9b8984d17a2dc775d36c30f3c833bd986bcebf59d31f15c6a9d4e00ca4008a` |
| `research/native_headroom_batch_runtime_v1/test_recording.py` | `ae641f03eb6b1c5d09a75547bbc1aaed5b8fe52a649ff57f6758593c76dedc69` |
| `research/native_headroom_check_v1/analyse.py` | `1f4b903da269773ee9a8526213d247a02fc2ae6d13262db419d73680cf859887` |
| `research/native_headroom_check_v1/common.py` | `574204d9150a42d2b9e44b251e9de5b1bec867a3ba0d36a69ef0d64336cabbce` |
| `research/native_headroom_check_v1/driver.py` | `70cf4947cf5548521b9ba8f50fff55d77c416f4b6da2f6e8d553f5fb456ac3fe` |
| `research/native_headroom_check_v1/preflight.py` | `fcf2f0cc91676ed4624faffc58971914f007446d5e8eaa0c58fd7796be1f9a60` |
| `research/native_headroom_check_v1/run.py` | `98b2ff6859cb9409d791d55d346e163dfc110260982e569e1d29960bc8dbd07d` |
| `research/native_headroom_check_v1/test_manifest.py` | `c3c1900f91c3f59df2858b8a2f9ad84fc097d881396400e7d0516afc91c54e78` |
| `research/parameter_information_routing_v1/run.py` | `c7b5794e15ebfbe702c46c7327e4f3f93eca381c264aa3a6e13c9d14b31ad9b5` |
| `research/public_model_validation_native_v1/controller.py` | `a5df1b926adf6963380b27a40e304dc7c3b918efd76b7fcac45bc284c0f504da` |
| `research/strong_reference_seed_transfer_v1/run_job.py` | `66cca7aee066a8ce44824187d2f5fa0d993d4c26fa3297d86eafa556aed45eca` |

## 3. Omitted Non-Runtime Historical Archive Entries from the 58-File Lock (22 / 58)

| Historical Relative Path | Historical SHA-256 | Reason Omitted from Standalone Repo |
|---|---|---|
| `research/cvar_new_scene_check_v1/inventory.json` | `cc499094677f89ece2c3ef1a065646283aa46c76a003bc19cb50a376c5259022` | Historical stage audit/status metadata |
| `research/cvar_new_scene_check_v1/status.json` | `8a05dba815854ebd0960b0fb550a0dc067f082d36cf8b00c1dbd19c95937f630` | Historical stage audit/status metadata |
| `research/cvar_new_scene_checkpoint_v1/REPORT_zh.md` | `13cf70631735ddb5973d01b6696ce7c8fc13c2e687d23b91b39b6f9020246298` | Historical stage audit/status metadata |
| `research/cvar_new_scene_checkpoint_v1/inventory.json` | `b1b4630828f6b980e5529bc7124d564fdd702030befa646c4a817bca4dd139dd` | Historical stage audit/status metadata |
| `research/cvar_terminal_reuse_qualification_v1/inventory.json` | `e0dda594a96d88aade0239af373b9459371b7518a90752dbdb57657bb7e14111` | Historical stage audit/status metadata |
| `research/cvar_terminal_reuse_qualification_v1/status.json` | `d8f9a4bddfc21ea20b55cdec3abf841c0176f22815236850d4677329f438f659` | Historical stage audit/status metadata |
| `research/native_24scene_mechanism_ablation_v1/PROTOCOL.md` | `9818d0a458e2efccc153d86506c46715476ac6b5b20f479b3a902171d07315e5` | Historical stage audit/status metadata |
| `research/native_24scene_mechanism_ablation_v1/preflight_gpu0.json` | `9dcd0d70dd2d1b85c13ea8e4da5cd02489c1ced18ce3f141e7c8c2823bcb6625` | Historical stage audit/status metadata |
| `research/native_24scene_mechanism_ablation_v1/preflight_gpu1.json` | `e5345bc5e07691ecf0662012edfccbc1ebd62f5afca51849df385bbfabcc6087` | Historical stage audit/status metadata |
| `research/native_24scene_mechanism_ablation_v1/tests.xml` | `2616fc6aeb78eb624e6bb4273baa96c18eeb7d9ed2dea1c199fa94ea48aacb0f` | Historical stage audit/status metadata |
| `research/native_headroom_batch_runtime_v1/PROTOCOL.md` | `987c650b085ae75f05c19ac480e8edd1a0ddd9f816ca2c4e8aa23540ea8ae753` | Historical stage audit/status metadata |
| `research/native_headroom_batch_runtime_v1/TEST_IMPORT_NOTE.md` | `2285dd2735a564eced301d173ea9be6b6b754437fbca76090e4b974e86ce3c73` | Historical stage audit/status metadata |
| `research/native_headroom_batch_runtime_v1/inventory.json` | `63dd3f7ba5f0d3e840a09af0eb3a756da674d302fb6578afc75af8416a0bca4b` | Historical stage audit/status metadata |
| `research/native_headroom_batch_runtime_v1/preflight_gpu0.json` | `9dcd0d70dd2d1b85c13ea8e4da5cd02489c1ced18ce3f141e7c8c2823bcb6625` | Historical stage audit/status metadata |
| `research/native_headroom_batch_runtime_v1/preflight_gpu1.json` | `e5345bc5e07691ecf0662012edfccbc1ebd62f5afca51849df385bbfabcc6087` | Historical stage audit/status metadata |
| `research/native_headroom_batch_runtime_v1/status.json` | `c970a8cd72d34e0113e7725de858b600dc362c3093965eab9be3539a7eba5c82` | Historical stage audit/status metadata |
| `research/native_headroom_batch_runtime_v1/tests.xml` | `c6c39ccdf4c3a2d194e293f2264538cd98c952ce2034e3b1bc2da738f9028884` | Historical stage audit/status metadata |
| `research/native_headroom_check_v1/PROTOCOL.md` | `c53e60cdbc6a41d9b41d6e3566406265fcaa770c102f1703960ab7062ba695d5` | Historical stage audit/status metadata |
| `research/native_headroom_check_v1/inventory.json` | `ddfe424659a085de22f518620cc33f31efbf038a2b9505734ecc849a9945be42` | Historical stage audit/status metadata |
| `research/native_headroom_check_v1/status.json` | `dd6996da62d209e755edf85533f03effd1c9bc66edb76783bac777adadcb1d6b` | Historical stage audit/status metadata |
| `research/native_headroom_check_v1/tests.xml` | `a5ae4e069a902cae2e1f8bf23ff81d70727e1d56463e4920d2e18b87a50e63d7` | Historical stage audit/status metadata |
| `research/projection_cost_contract_v1/model_payloads.npz` | `72a0800a273b53fe019fd608701de54fe34e92e06ccdbe1b11fca4cf5c27a071` | 46.7 MB historical archive payload (not loaded at runtime) |
