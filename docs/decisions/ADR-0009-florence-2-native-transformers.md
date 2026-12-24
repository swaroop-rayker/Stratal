# ADR-0009 — Florence-2 through the native transformers implementation

**Status:** Accepted, 2026-11-13 (SPEC CL-08), pending the caption-quality check in spike S-06.

## Context

- LABEL-1.1 makes Florence-2-base the default captioner.
- The input's stack note says to pin the model revision and use `trust_remote_code`. That flag makes the library download and run Python code from the model repository at load time.
- NFR-8 forbids unsafe loading of untrusted files and requires downloads only from configured sources.
- transformers gained a native Florence-2 implementation in August 2025, with converted checkpoints published under `florence-community/`.
- Users report that the original `microsoft/` checkpoints, which depend on remote code, fail to load on newer transformers versions.

## Decision

- The default captioner is `florence-community/Florence-2-base`, loaded with the native `Florence2ForConditionalGeneration` class.
- The model revision is pinned to a commit hash in config. Weights load from safetensors.
- `trust_remote_code` is not used anywhere in the codebase. A test fails if the string appears in source.
- BLIP stays as the alternative for the 50-image comparison the input asks for.

## Alternatives

| Option | Why not |
|---|---|
| `microsoft/Florence-2-base` with a pinned revision and `trust_remote_code` | Pinning limits what code runs, but it still runs repository code, and it ties the project to old library versions |
| BLIP only | The input makes Florence-2 the default and asks for a measured comparison |

## Consequences

- The project needs a transformers release that includes the native class. Which release first shipped it has not been confirmed; it is pinned in the lockfile when the labeling dependencies are added.
- The converted checkpoints must caption as well as the originals. Spike S-06 checks quality and speed on 50 images, and its result decides the open question "Florence-2 vs BLIP".
- If S-06 shows a problem, this ADR is revisited before any 10k run.

## Sources

- [Transformers documentation: Florence-2](https://huggingface.co/docs/transformers/main/en/model_doc/florence2)
- [florence-community checkpoints](https://huggingface.co/florence-community)

## Addendum A: a conversion bot's safetensors commit (2026-12-11, accepted)

**Accepted by the owner on 2026-12-11, as proposed ("Approve as proposed").** **For** TRANS-1.1 and M15's K3 (approved 2026-12-11, "Approved as recommended"); NFR-8. The Florence-2 decision above is unchanged.

**Context.**
- **The problem:** Helsinki-NLP's MarianMT repositories hold only `pytorch_model.bin` (pickle), plus `tf_model.h5` and `rust_model.ot`, on their main branch. NFR-8 refuses pickle, so nothing on main can be used.
- **What the hub offers:** Hugging Face's own conversion bot, `SFconvertbot`, has opened a pull request on each repository adding a `model.safetensors` made from those weights. None has been merged.
- **What was checked on 2026-12-11:** at each pinned commit the only file that differs from main is `model.safetensors` (and `.gitattributes`). Every other file has the same git hash as main.

**Decision.**

1. **A model may be pinned at a pull-request commit** when all of these hold:
   - the pull request was opened by Hugging Face's conversion bot (`SFconvertbot`);
   - at that commit, every file Stratal lists other than the weights is identical to the repository's main branch;
   - the weights are safetensors.

   The catalog entry names the pull request (`refs/pr/<n>`) in its `purpose`, and pins the commit hash as `revision`, as any other entry. The hashes of every listed file are checked after download, as always.
2. **The pickle files are never listed,** so they can never be fetched. Stratal never converts pickle itself, because converting means loading it.
3. **The latest such pull request is chosen** when there are several, because they contain the same conversion.
4. **Pinned under this rule (2026-12-11):**

   | Model | Pull request | Commit |
   |---|---|---|
   | `opus-mt-en-hi` | `refs/pr/3` | `43211ff5` |
   | `opus-mt-hi-en` | `refs/pr/2` | `338f1e12` |
   | `opus-mt-en-dra` | `refs/pr/3` | `fc575dca` |
   | `opus-mt-dra-en` | `refs/pr/3` | `46e64747` |

**Why this is safe enough.**
- Safetensors holds tensors and a JSON header; it cannot carry code.
- What changes is who vouches for the numbers: the hub's conversion service, not the model's authors. A wrong conversion would translate badly, not run code. S-17 checked the outcome: en→hi scored BLEU 10.84 on 500 IITB test pairs, a normal figure for this model.

**Alternatives.**

| Option | Why not |
|---|---|
| Convert the pickle here, in an isolated container | It runs the pickle, which NFR-8 exists to prevent |
| A third party's re-upload in safetensors | Nothing ties it to the original weights, and the uploader is unknown |
| NLLB-200 (also pickle on main, with the same bot's pull requests) | K2: 2.35 GB and CC BY-NC; it would need this same rule anyway |
