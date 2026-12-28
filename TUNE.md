# Tuning a Flashbang installation

For an AI agent (or a script) that sets up, diagnoses or tunes a running Flashbang over its HTTP API. The app serves this
text at `GET /tune`, so it matches the version that runs. The agent may be the model that Flashbang itself serves: its
requests wait while the engine starts again, and go on afterwards.

Everything is under the server's address, `http://127.0.0.1:11434` unless the user changed the port. Bodies and answers are
JSON. **Never edit `flashbang.yaml` or restart the app yourself**: a trial changes settings, and undoes the ones that fail.

## The way to work

1. `GET /tune/status`: the machine, the packages installed, what runs and what the automatic settings came to.
2. `GET /tune/observe?seconds=60` while the user's real work runs, or right after: where the time goes. Start with `notes`.
3. Form one hypothesis. `GET /tune/settings` explains each setting you may change. If nothing is wrong, say so and stop: the
   automatic settings are good for most machines, and "no change" is a fine result.
4. `POST /tune/measure`: the speed before.
5. `POST /tune/plan {"set":{...}}`: would it fit, and what would it displace? Takes seconds, changes nothing.
6. `POST /tune/trial {"set":{...},"why":"..."}`: the engine starts again with the new settings.
7. `POST /tune/measure` again, and compare with step 4.
8. `POST /tune/keep {}` if it is better, else `POST /tune/revert {}`. **An open trial is not saved**: without `keep` it goes
   back by itself when its lease ends.
9. Tell the user what you changed, what you measured and how to undo it (the dashboard has an Undo button).

Change one thing at a time, or you will not know which one helped.

## Ask the user first

- Before a setting whose `changes_output` is true (`kv_format`, `state_format`, `residual_format`, `tail_skip`): it changes
  what the model writes. The request then needs `"allow_output_changes":true`.
- Before turning off something they may use (`vision`), lowering `context` much, or changing to another model or quant.
- Before a trial while others use the server: every reply waits or is held up while the engine starts (seconds to minutes).

## What the numbers mean

`/tune/observe` sums up the last `seconds` (5 to 300):

- `speed`: tokens a second and `step_ms`, averaged over the time that steps ran. `worked_s` is how long that was; with only
  a second or two the rest means little.
- `gpus[]`: `compute.busy` is the percent of that time the GPU's lane had work, `by` the kinds of work. Two GPUs that take
  turns are each about half busy with one stream; that is normal. `vram_mib.engine` is what the engine's VRAM holds.
  `windows_budget_mib`: past its budget Windows pages VRAM out, which is very slow.
- `experts` (mixture-of-experts models): `hit_percent` of the routings found their expert in VRAM; the rest run on the CPU.
  `layers` has a row a layer: how many experts are in VRAM, in RAM, and the misses a step. The rows are the dashboard's
  heatmap. `read_from_disk` above zero during steady work means RAM is too small for the experts, or not yet warm.
- `gpus[].share_of_misses`: with a good split the GPUs' misses per layer are alike.
- `ngrams` (models with n-gram tables): rows found in RAM or read from the disk.
- `ram_mib`: each cache's use and its cap. A cache far below its cap is cold, not small: a bigger one changes nothing.
- `requests`: the last ones and the active ones, with their lengths. They tell you which context the user really needs.
- `history`: a row a second (or every few) for the busy ones.

`GET /tune/timeline` records one second of the timeline as text, a character every 5 ms; `?test=true` runs a query meanwhile.
Gaps in a GPU's lane while a `cpu` lane works are waits for CPU experts.

`/tune/measure` writes stories with one stream (`single`), then with as many as there are slots (`loaded`), and takes up to 90
seconds. Two runs of the same settings differ by a few percent, more on a GPU that also drives a display: repeat a
result under 5% before you believe it. `loaded` numbers compare only at equal `slots`. It measures neither long prompts nor
code: for those, time requests of your own.

## Which setting for which problem

| You see | Look at |
|---|---|
| The engine does not start, "does not fit" | `context` (the KV cache is often the largest part), `slots`, `vision`, a smaller quant |
| A mixture-of-experts model with a low `hit_percent` | VRAM for experts: smaller `context`, fewer `slots`, `vision` 0, or `vision_q8` where the model has it; then a smaller quant |
| One GPU has most of the misses | `split`: the first layer of each later GPU. Move one or two layers off that GPU and plan again |
| `read_from_disk` stays up, RAM is free, the cache is full | `expert_dram_mib` larger (-1 is auto) |
| Many n-gram rows from disk, RAM is free, the cache is full | `ngram_dram_mib` larger |
| Long conversations are read again from the start | `kv_dram_mib` larger, or more `kv_pages` |
| Requests are `queued` while the GPUs have time | more `slots` |
| A long prompt is refused | more `context`; its KV cache takes VRAM from experts and slots |
| Past Windows' VRAM budget, or a stuttering desktop | larger `reserve_mib` for that GPU |
| VRAM is `left` over in the plan | more `context` or `slots`, or a larger quant |
| Images are too coarse to read | `vision_max_tokens` larger |

Lists such as `reserve_mib` and `vram_limit_mib` go by GPU number, `split` by the order of the stages. A value of the setting's
`default` (often 0 or -1) means automatic. Settings with `per_model` true are saved for the model that runs, the others
(`kv_dram_mib`) for all of them.

## Trials

`POST /tune/trial` takes:

- `set`: settings by key. `model`, `image`: another package's `key` from the status, null for none.
- `why`: a line for the user, shown on the dashboard.
- `wait`: seconds to wait for the outcome (100). If it is still `starting` then, `GET /tune/trial?wait=100` waits further.
- `lease`: seconds until it goes back by itself (600; 60 to 3600). Every call to `/tune/...` but this guide and the history renews it.
- `replace`: the id of the open trial, to put this one in its place. `set` is then again over the settings from before both.
- `interrupt`: cut off replies on the way instead of waiting up to a minute for them.
- `short_context`: allow less context than recent conversations took, maybe your own.

The answer's `state`:

- `draining`, `starting`: not decided yet.
- `open`: it runs and wrote a test reply. Measure, then keep or revert.
- `kept`: saved. `POST /tune/revert` still undoes it.
- `reverted`: it is gone and `restored` runs. `failure` has the reason and the end of the engine's log. Read it before you try
  something else.
- `refused`: nothing was changed. `superseded`: the user changed something by hand; look at the status again.

`next` says what to do. If what ran before does not start either, the engine goes back to the last settings that worked
(`known-good`), then to careful ones (`safe`); `unsaved` is then true, and `POST /tune/keep` saves those.

An engine that crashes outside a trial is started again: as it was, after a second crash within ten minutes with the last
settings that worked, and after a third it stays stopped. `GET /tune/history` lists these with the trials: look there before
you try what failed already.

## If you are the model that runs here

A trial stops you, starts you again and hands you its answer. You lose nothing but the time to read the conversation again. Do not
try a `context` smaller than this conversation. Changing `model` hands the conversation to that model, which then
has to keep or revert.
